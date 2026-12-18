"""Compare the supplied bimanual MJCF with each simulated L1 task at identical joint coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from tasks import PROMPTS, build, layout
from scene import HOME

SIDES = ("left","right")
SEED = 20261213
POSES = 20
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angle(u,v):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v)),u@v)))


def millimeters(x,y):
    return float(1000*np.linalg.norm(x-y))


def arm_names(side):
    return [f"xarm_{side}_joint{i}" for i in range(1,8)]


def joints(model,side,vendor):
    fingers = [f"xarm_{side}_finger_joint{i}" if vendor else f"{side}_finger_q{i}" for i in (1,2)]
    return [model.joint(name).id for name in arm_names(side)+fingers]


def joint_details(a,b,ia,ib):
    return dict(source=a.joint(ia).name,test=b.joint(ib).name,
                same_type=bool(a.jnt_type[ia]==b.jnt_type[ib]),
                source_limited=bool(a.jnt_limited[ia]),test_limited=bool(b.jnt_limited[ib]),
                source_axis=a.jnt_axis[ia].tolist(),test_axis=b.jnt_axis[ib].tolist(),
                local_axis_error_deg=angle(a.jnt_axis[ia],b.jnt_axis[ib]),
                source_range=a.jnt_range[ia].tolist(),test_range=b.jnt_range[ib].tolist(),
                max_range_difference=float(np.max(np.abs(a.jnt_range[ia]-b.jnt_range[ib]))))


def poses(source, test):
    rng = np.random.default_rng(SEED)
    result = {}
    for side in SIDES:
        a, b = joints(source,side,True), joints(test,side,False)
        limits = test.jnt_range[b].copy()
        for i, j in enumerate(a):
            if source.jnt_limited[j]:
                limits[i,0]=max(limits[i,0],source.jnt_range[j,0])
                limits[i,1]=min(limits[i,1],source.jnt_range[j,1])
        lo,hi=limits.T
        if np.any(hi<=lo):
            raise ValueError(f"No common domain for {side} arm")
        q=np.empty((POSES,9))
        q[0]=np.r_[HOME[side],.032,.032]
        q[1:,:7]=lo[:7]+rng.uniform(.1,.9,(POSES-1,7))*(hi[:7]-lo[:7])
        q[1:,7:]=rng.uniform(max(lo[7:]),min(hi[7:]),(POSES-1,1))
        if np.any(q<lo-1e-8) or np.any(q>hi+1e-8):
            raise ValueError(f"Check the mirrored home pose for {side}")
        result[side]=q
    return result


def max_values(rows):
    return {key:max(row[key] for row in rows) for key in rows[0]}


def compare(source, test, sim, configurations):
    ref=mj.MjData(source)
    mapping={side:(joints(source,side,True),joints(test,side,False)) for side in SIDES}
    rows={s:[] for s in SIDES}
    for i in range(POSES):
        for side,(a,b) in mapping.items():
            ref.qpos[source.jnt_qposadr[a]]=configurations[side][i]
            sim.qpos[test.jnt_qposadr[b]]=configurations[side][i]
        # Compute transforms only; no integration or contact response contributes to FK.
        for model, data in [(source,ref),(test,sim)]:
            mj.mj_kinematics(model,data)
            mj.mj_camlight(model,data)
        for side,(a,b) in mapping.items():
            hand=ref.body(f"xarm_{side}_hand")
            actual=sim.body(f"{side}_hand")
            left=hand.xmat.reshape(3,3)
            right=actual.xmat.reshape(3,3)
            orientation=Rotation.from_matrix(left.T@right).magnitude()
            rows[side].append(dict(
                hand_position_mm=millimeters(hand.xpos,actual.xpos),
                hand_orientation_deg=float(np.degrees(orientation)),
                world_joint_axis_deg=max(angle(ref.xaxis[j],sim.xaxis[k]) for j,k in zip(a[:7],b[:7])),
                world_joint_anchor_mm=max(millimeters(ref.xanchor[j],sim.xanchor[k]) for j,k in zip(a[:7],b[:7])),
                finger_body_origin_mm=max(millimeters(ref.xpos[source.jnt_bodyid[j]],sim.xpos[test.jnt_bodyid[k]])
                                          for j,k in zip(a[7:],b[7:])),
                finger_slide_axis_deg=max(angle(ref.xaxis[j],sim.xaxis[k]) for j,k in zip(a[7:],b[7:]))))
    return {s:dict(maximum=max_values(records),errors=records) for s,records in rows.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("vendor_xml",nargs="?",type=Path,default=Path("/path/to/L1-sim/assets/xarm/xarm_bimanual.xml"))
    ap.add_argument("--out",type=Path,default=Path("arm_comparison.json"))
    args=ap.parse_args()
    vendor=args.vendor_xml.resolve()
    source=mj.MjModel.from_xml_path(str(vendor))
    tests={t:build(layout(t,"nominal",91201))[:2] for t in PROMPTS}
    reduced=tests["button"][0]
    configurations=poses(source,reduced)
    comparison={}
    parameters={}
    for task,(model, data) in tests.items():
        comparison[task]=compare(source,model,data,configurations)
        parameters[task]=[joint_details(source,model,a,b) for side in SIDES
                          for a,b in zip(joints(source,side,True),joints(model,side,False))]
    if any(p!=parameters["button"] for p in parameters.values()):
        raise ValueError("Kinematic parameters are inconsistent across task instances")
    joint_rows=parameters["button"]
    arms=[p for p in joint_rows if "finger" not in p["test"]]
    fingers=[p for p in joint_rows if "finger" in p["test"]]
    metrics=max_values([comparison[t][s]["maximum"] for t in PROMPTS for s in SIDES])
    metrics.update(max_local_arm_axis_deg=max(j["local_axis_error_deg"] for j in arms),
                   max_arm_range_error_rad=max(j["max_range_difference"] for j in arms),
                   max_finger_range_error_m=max(j["max_range_difference"] for j in fingers),
                   all_joint_types_match=all(j["same_type"] for j in joint_rows),
                   all_limit_flags_match=all(j["source_limited"]==j["test_limited"] for j in joint_rows))
    report=dict(vendor_xml=vendor.name,vendor_xml_sha256=sha(vendor),
                reduced_xml_sha256=sha(HERE/"l1_kinematic.xml"),tasks_sha256=sha(HERE/"tasks.py"),
                seed=SEED,poses_per_model=POSES,task_instances=len(tests),distinct_bimanual_poses=POSES,
                procedure="Mirrored ready pose plus 19 deterministic poses inside the shared arm ranges. World-frame FK at identical hinge and paired finger coordinates.",
                limitations="Tests model kinematics only. No robot measurements, collision validation, motor dynamics, inertia, contact, controller gains or policy performance are inferred.",
                versions=dict(mujoco=mj.__version__,numpy=np.__version__),
                joint_coordinates={s:q.tolist() for s,q in configurations.items()},
                joint_parameters=joint_rows,summary=metrics,per_task=comparison)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temp=args.out.with_suffix(".partial")
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    temp.replace(args.out)
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
