"""Closed-loop benchmark on 20 previously frozen, expert-feasible held-out scenes."""
import argparse
import io
import json
import os
from urllib.request import Request, urlopen

os.environ.setdefault("MUJOCO_GL","egl")
import av
import mujoco
import numpy as np
from collect import ROOT,TASK,HEIGHT,WIDTH,write_json
from expert import RobotIO,ObjectChecks,advance_frame
from scene import CAMERAS,FPS,build_scene
from observer import camera

HORIZON=660
REPLAN=20
GROUP=4

def request(url, path, body=None):
    with urlopen(Request(url+path,data=body),timeout=180) as r:
        return r.read()


class Trial:
    def __init__(self,slot,output,split):
        info=json.loads((ROOT/split/f"{slot:02d}"/"manifest.json").read_text())
        self.layout=info["layout"]
        assert info.get("expert_feasibility",info.get("result"))["success"]
        self.model,self.data=build_scene(layout=self.layout)
        self.io=RobotIO(self.model)
        self.home=self.io.state(self.data)
        self.check=ObjectChecks(self.model,self.data)
        self.inputs=mujoco.Renderer(self.model,HEIGHT,WIDTH)
        self.viewer=mujoco.Renderer(self.model,360,480)
        self.camera=camera(self.model,self.data)
        self.camera.lookat[:]=(.22,-.09,.53)
        self.camera.distance=1.38
        self.video=av.open(str(output/f"{slot:02d}.mp4"),"w",options={"movflags":"+faststart"})
        self.stream=self.video.add_stream("libx264",rate=15)
        self.stream.width,self.stream.height=480,360
        self.stream.pix_fmt="yuv420p"
        self.stream.options={"crf":"18","threads":"1","preset":"veryfast"}
        self.peak_home_streak=self.home_streak=self.max_stable=0
        self.closest=10.
        self.rows=[]

    def observation(self):
        images={}
        for cam in CAMERAS:
            self.inputs.update_scene(self.data,camera=cam)
            images[cam]=self.inputs.render().copy()
        return dict(state=self.io.state(self.data).astype("f4"),**images)

    def step(self,frame,action):
        state=self.io.state(self.data)
        self.rows.append(np.r_[state,action])
        self.data.ctrl[:]=self.io.controls(action)
        advance_frame(self.model,self.data,frame)
        self.check.observe(self.model,self.data,"release")
        err=abs(self.io.state(self.data)-self.home)
        joints=float(np.max(np.delete(err,[7,15])))
        grip=float(np.max(err[[7,15]]))
        self.joints,self.grip=joints,grip
        self.closest=min(self.closest,float(np.linalg.norm(self.data.site("right_tcp").xpos-
                                                           self.data.geom("cube").xpos)))
        self.max_stable=max(self.max_stable,self.check.stable_frames)
        self.home_streak=(self.home_streak+1 if self.check.stable_frames>=15 and joints<=.05 and grip<=.003 else 0)
        self.peak_home_streak=max(self.peak_home_streak,self.home_streak)
        if frame%2==0:
            self.viewer.update_scene(self.data,camera=self.camera)
            image=av.VideoFrame.from_ndarray(self.viewer.render(),format="rgb24")
            for packet in self.stream.encode(image):
                self.video.mux(packet)

    def finish(self,output,slot):
        for packet in self.stream.encode():
            self.video.mux(packet)
        self.video.close()
        self.inputs.close()
        self.viewer.close()
        result=self.check.result(self.data)
        result.update(placed_at_end=result["success"],ever_stably_placed=self.max_stable>=15,
                      full_task_success=result["success"] and self.home_streak>=15,
                      final_joint_error_rad=self.joints,final_grip_error_m=self.grip,
                      home_stable_frames=self.home_streak,min_tcp_object_distance_m=self.closest,
                      slot=slot,seed=self.layout["seed"],object=self.layout["object"],
                      physics_frames=HORIZON)
        np.save(output/f"{slot:02d}-state-action.npy",np.asarray(self.rows,dtype="f4"))
        write_json(output/f"{slot:02d}.json",result)
        return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("variant",choices=["base","tuned"])
    ap.add_argument("--port",type=int,required=True)
    ap.add_argument("--training-scenes",action="store_true")
    args=ap.parse_args()
    url=f"http://127.0.0.1:{args.port}"
    split="train" if args.training_scenes else "test"
    n=10 if args.training_scenes else 20
    output=ROOT/(f"diagnostic_{args.variant}_train10" if args.training_scenes else f"evaluation_{args.variant}")
    output.mkdir(exist_ok=True)
    health=json.loads(request(url,"/health"))
    assert health["task_specific_training"]==(args.variant=="tuned")
    result=[]
    for first in range(0,n,GROUP):
        request(url,"/reset",b"")
        trials=[Trial(i,output,split) for i in range(first,min(n,first+GROUP))]
        for t in range(0,HORIZON,REPLAN):
            obs=[trial.observation() for trial in trials]
            buffer=io.BytesIO()
            np.savez(buffer,task=np.asarray(TASK),**{key:np.stack([o[key] for o in obs]) for key in obs[0]})
            pred=np.load(io.BytesIO(request(url,"/infer",buffer.getvalue())))
            if pred.shape!=(len(trials),50,16) or not np.isfinite(pred).all():
                raise ValueError("Invalid actions")
            for k in range(REPLAN):
                for j,trial in enumerate(trials):
                    trial.step(t+k,pred[j,k])
        for j,trial in enumerate(trials):
            r=trial.finish(output,first+j)
            result.append(r)
            print(r["slot"],r["object"],r["contact_lift_m"],r["placed_at_end"],r["full_task_success"],flush=True)
    write_json(output/"summary.json",dict(policy=health,split=split,horizon_s=HORIZON/FPS,replan_frames=REPLAN,
               n=len(result),lifted=sum(r["contact_lift_m"]>=.04 for r in result),
               placed=sum(r["placed_at_end"] for r in result),complete=sum(r["full_task_success"] for r in result),
               results=result))

if __name__=="__main__":
    main()
