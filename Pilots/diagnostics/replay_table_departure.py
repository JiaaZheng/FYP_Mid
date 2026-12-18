"""Headless CPU audit of off-table free-body motion, plus matched home-hold controls."""
import argparse
import csv
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "simulation"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SIM / "reproduce"))
from expert import advance_frame, object_half_extent
from tasks import FRAMES, FPS, Score, build

CAMERA_SEED = 91201


class Events:
    def __init__(self, model, data):
        self.model = model
        self.target = model.geom("target").id
        self.table = model.geom("table").id
        ground = model.geom("ground")
        self.ground_collision_disabled = not (int(ground.contype[0]) or int(ground.conaffinity[0]))
        self.origin = data.geom_xpos[self.target].copy()
        self.table_center = data.geom_xpos[self.table].copy()
        self.table_size = model.geom_size[self.table].copy()
        self.right_pads = {model.geom(f"right_pad{i}").id for i in (1,2)}
        self.ground = ground.id
        self.first = {}
        self.last_contact = None
        self.max_xy = self.max_abs_z = 0.0
        self.contacts_with_floor = 0
        self.first_partner = ""

    def observe(self, data, time):
        p = data.geom_xpos[self.target]
        delta = p - self.origin
        dist_xy = np.linalg.norm(delta[:2])
        self.max_xy = max(self.max_xy, dist_xy)
        self.max_abs_z = max(self.max_abs_z, abs(delta[2]))
        partners=set()
        for c in data.contact:
            if self.target in (c.geom1, c.geom2) and c.efc_address>=0 and c.dist<=.0001:
                partners.add(c.geom2 if c.geom1==self.target else c.geom1)
        if partners:
            self.last_contact=time
        if self.ground in partners:
            self.contacts_with_floor+=1
        if partners & self.right_pads:
            self.first.setdefault("right_pad_contact", time)
        if (partners & self.right_pads) and not self.first_partner:
            self.first_partner="|".join(sorted(self.model.geom(i).name for i in partners & self.right_pads))
        if dist_xy>=.001:
            self.first.setdefault("horizontal_motion_1mm",time)
        rel = abs(p[:2] - self.table_center[:2])
        if np.any(rel>self.table_size[:2]):
            self.first.setdefault("center_outside_table",time)
        extent=object_half_extent(self.model,data,self.target)
        if np.any(rel>self.table_size[:2]+extent[:2]):
            self.first.setdefault("footprint_clear_of_table",time)
        if p[2]+extent[2]<self.table_center[2]-self.table_size[2]:
            self.first.setdefault("entire_object_below_table_bottom", time)
        if p[2]<0:
            self.first.setdefault("center_below_visual_ground",time)


def inspect(spec, actor):
    model,data,robot=build(spec)
    observer=Events(model,data)
    observer.observe(data,0.0)
    home=robot.state(data).astype("f4")
    raw=None
    judge=Score(spec,model,data)
    actions=np.broadcast_to(home,(FRAMES,16))
    if actor=="model_replay":
        stem=f"{spec['task']}_{spec['domain']}_{spec['seed']}_model"
        raw=np.load(SIM/"raw"/f"{stem}.npz")
        actions=raw["action"]
    detailed = spec["seed"]==CAMERA_SEED and spec["task"] in ("push","lift")
    # Evaluate intermediate contacts without extra calls on the live integrator state.
    query = mj.MjData(model) if detailed else None
    positions=[]; largest_state_error=largest_metric_error=0.
    ratio=1.0/(FPS*model.opt.timestep)
    if abs(ratio-round(ratio))>1e-10:
        raise ValueError("Unexpected physics-to-control frequency ratio")
    steps_per_control=round(ratio)
    for frame,action in enumerate(actions):
        if raw is not None:
            error=abs(robot.state(data).astype("f4")-raw["state"][frame]).max()
            largest_state_error=max(error,largest_state_error)
        data.ctrl[:]=robot.controls(action)
        if query is None:
            advance_frame(model,data,frame)
            observer.observe(data,(frame+1)/FPS)
        else:
            for substep in range(steps_per_control):
                mj.mj_step(model,data)
                query.qpos[:]=data.qpos
                mj.mj_fwdPosition(model,query)
                t=(frame*steps_per_control+substep+1)*model.opt.timestep
                observer.observe(query,t)
            mj.mj_forward(model,data)
        metric=judge.observe(model,data)
        if raw is not None:
            error=abs(metric-raw["metrics"][frame]).max()
            largest_metric_error=max(error,largest_metric_error)
        positions.append(data.geom_xpos[observer.target].copy())
    if raw is not None:
        raw.close()
        if max(largest_state_error,largest_metric_error)>1e-7:
            raise AssertionError(f"Saved trace mismatch: {largest_state_error}, {largest_metric_error}")
    xyz=np.array(positions)
    origin=observer.origin
    end=xyz[-1]-origin
    # Exactly the 30 Hz physical frame used for the montage image labelled 4.9 s.
    at_poster=xyz[148]-origin
    acc=(xyz[2:]-2*xyz[1:-1]+xyz[:-2])*FPS**2
    # Last second, well after any geometry contact in departing runs.
    acceleration=acc[-30:].mean(axis=0)
    keys=("right_pad_contact","horizontal_motion_1mm","center_outside_table","footprint_clear_of_table",
          "entire_object_below_table_bottom","center_below_visual_ground")
    return dict(task=spec["task"],domain=spec["domain"],seed=spec["seed"],actor=actor,
        physics_sample_hz=300 if detailed else 30,
        first_action_max_joint_delta_rad=np.delete(abs(actions[0]-home),[7,15]).max(),
        **{f"first_{key}_s":observer.first.get(key,"") for key in keys},
        first_right_pad_name=observer.first_partner,last_target_contact_s=observer.last_contact,
        max_horizontal_disp_m=observer.max_xy,max_abs_vertical_disp_m=observer.max_abs_z,
        poster_dx_m=at_poster[0],poster_dy_m=at_poster[1],poster_dz_m=at_poster[2],
        final_dx_m=end[0],final_dy_m=end[1],final_dz_m=end[2],
        last_second_ax_m_s2=acceleration[0],last_second_ay_m_s2=acceleration[1],last_second_az_m_s2=acceleration[2],
        gravity_z_m_s2=model.opt.gravity[2],visual_floor_collision_disabled=observer.ground_collision_disabled,
        ground_contact_samples=observer.contacts_with_floor,
        max_saved_state_error=largest_state_error if raw is not None else "",
        max_saved_metric_error=largest_metric_error if raw is not None else "")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE/"table_departure_episodes.csv")
    args=p.parse_args()
    design=json.loads((SIM/"design.json").read_text())["scripted_and_model_conditions"]
    rows=[inspect(s,"home_hold") for s in design]
    for spec in design:
        if spec["task"] in ("push","lift") and spec["seed"]==CAMERA_SEED:
            rows.append(inspect(spec,"model_replay"))
    with args.output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(f"{len(rows)} trials saved to {args.output}")


if __name__=="__main__":
    main()
