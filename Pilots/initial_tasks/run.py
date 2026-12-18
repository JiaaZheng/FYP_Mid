"""Run matched scripted and zero-shot closed-loop conditions, recording every trial."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import av
from PIL import Image
import numpy as np
import mujoco as mj
from expert import advance_frame
from tasks import CAMERAS,SEEDS,PROMPTS,FRAMES,FPS,commands,build,layout,Score
from policy import VERSION,Policy,WEIGHT_SHA

ROOT=Path(__file__).resolve().parent.parent
REPLAN=30

def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def manifest():
    return [layout(t,d,s) for t in PROMPTS for s in SEEDS for d in ("nominal","ood")]

class Clip:
    def __init__(self,m,path):
        self.renderer=mj.Renderer(m,height=312,width=416)
        self.out=av.open(str(path),"w",options={"movflags":"+faststart"})
        self.stream=self.out.add_stream("libx264",rate=15)
        self.stream.width=416;self.stream.height=312;self.stream.pix_fmt="yuv420p"
        self.stream.options={"crf":"18","preset":"fast","threads":"1"}
    def add(self,d):
        self.renderer.update_scene(d,camera="detail")
        img=Image.fromarray(self.renderer.render().copy())
        self.renderer.update_scene(d,camera="overview")
        overview=Image.fromarray(self.renderer.render().copy()).resize((132,99),Image.Resampling.LANCZOS)
        img.paste(overview,(282,2))
        for packet in self.stream.encode(av.VideoFrame.from_image(img)): self.out.mux(packet)
    def close(self):
        for packet in self.stream.encode(): self.out.mux(packet)
        self.out.close(); self.renderer.close()

def trial(spec,actor,policy,root):
    task=spec["task"]; domain=spec["domain"]; seed=spec["seed"]
    stem=f"{task}_{domain}_{seed}_{actor}"
    dest=root/"raw";dest.mkdir(exist_ok=True,parents=True)
    if (dest/f"{stem}.json").exists(): return
    m,d,io=build(spec); score=Score(spec,m,d)
    states=[]; actions=[]; metrics=[]; query_hashes=[]; chunk_seeds=[]
    script=commands(spec,m,d,io) if actor=="expert" else None
    render=mj.Renderer(m,height=168,width=224) if actor=="model" else None
    if seed==SEEDS[0]:
        clips=root/"clips";clips.mkdir(exist_ok=True)
        video=Clip(m,clips/f"{stem}.mp4")
    else: video=None
    start=time.monotonic()
    try:
        for frame in range(FRAMES):
            state=io.state(d).astype("f4")
            if actor=="model" and frame%REPLAN==0:
                rgbs={}
                for camera in CAMERAS:
                    render.update_scene(d,camera=camera);rgbs[camera]=render.render().copy()
                h=hashlib.sha256()
                for camera in CAMERAS: h.update(rgbs[camera].tobytes())
                h.update(state.tobytes());h.update(PROMPTS[task].encode());query_hashes.append(h.hexdigest())
                noise_seed=seed*100+frame//REPLAN
                chunk=policy.observe(rgbs,state,PROMPTS[task],noise_seed)
                assert chunk.shape==(50,16) and np.isfinite(chunk).all()
                chunk_seeds.append(noise_seed)
            a=script[frame] if actor=="expert" else chunk[frame%REPLAN]
            states.append(state);actions.append(a)
            d.ctrl[:]=io.controls(a);advance_frame(m,d,frame)
            metrics.append(score.observe(m,d))
            if video is not None and frame%2==0: video.add(d)
    finally:
        if video is not None: video.close()
        if render is not None: render.close()
    np.savez_compressed(dest/f"{stem}.npz",state=states,action=actions,metrics=metrics)
    row=dict(**spec,actor=actor,prompt=PROMPTS[task],success=bool(score.passed()),fps=FPS,frames=FRAMES,
             policy=VERSION if actor=="model" else "scripted L1 IK + MuJoCo contacts v1",
             weight_sha256=WEIGHT_SHA if actor=="model" else None,
             end_streak_frames=score.streak,max_contact_joint_value=score.peak,max_height_gain_m=score.peak_z,
             any_pad_contact=score.contact,any_bilateral_contact=score.both,
             final_metrics=metrics[-1].tolist(),metric_columns=["mechanism_q_m_or_rad","dx_m","dy_m","dz_m","pad_contact","bilateral","end_streak_frames"],
             observation_sha256=query_hashes,query_noise_seeds=chunk_seeds,
             elapsed_s=time.monotonic()-start,trace=f"{stem}.npz")
    write(dest/f"{stem}.json",row)
    print(stem,row["success"],round(row["elapsed_s"],1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("actor",choices=["expert","model","manifest"])
    p.add_argument("--weights",type=Path)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--task",choices=list(PROMPTS))
    p.add_argument("--seed",type=int)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    specs=manifest()
    if args.actor=="manifest":
        write(args.output/"design.json",dict(seeds=SEEDS,policy=VERSION,checkpoint_sha256=WEIGHT_SHA,
              fps=FPS,frames=FRAMES,replan=REPLAN,scripted_and_model_conditions=specs,prompts=PROMPTS))
    else:
        model=Policy(args.weights) if args.actor=="model" else None
        # Generate the preselected presentation seed for every task first.
        for spec in sorted(specs, key=lambda entry: entry["seed"]):
            if (args.task is None or args.task==spec["task"]) and (args.seed is None or args.seed==spec["seed"]):
                trial(spec,args.actor,model,args.output)
