"""Exercise head-relative control and fail/hold decisions with simulated PICO inputs."""
import ast
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from l1_sim import ROOT,C,Session,relative_poses,synthetic

s=Session()
rows=[]
checks={}
stage='启停与校准'
def check(name,ok):
    checks[name]=bool(ok)
    assert ok,name
def step(frame,n=1,stamp=None):
    for _ in range(n):
        t=len(rows)/50
        s.step(frame,t,t if stamp is None else stamp)
        rows.append(dict(stage=stage,**s.snapshot(t)))
def equal(q): return np.allclose(q,s.data.qpos,rtol=0,atol=1e-9)
def wrist_poses():
    return [(s.data.xanchor[s.model.joint(f'xarm_{side}_joint7').id].copy(),pose[1])
            for side,pose in zip(('left','right'),s.actual())]
def delta(k,initial):
    p,r=wrist_poses()[k]
    p0,r0=initial[k]
    return 1000*(p-p0),np.degrees(R.from_matrix(r@r0.T).magnitude())
# Extract the pure coordinate function from the pinned reference without importing the real robot stack.
source=ROOT.parent/'cus_gr00t_wbc/gr00t_wbc/control/teleop/streamers/pico_streamer.py'
fn=next(n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_process_xr_pose')
env={'np':np,'R':R,'R_HEADSET_TO_WORLD':C}
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),env)
rng=np.random.default_rng(42)
err=0.
for _ in range(100):
    f=synthetic()
    for k in ('head','left','right'):
        f[k]=[*rng.normal(size=3),*R.random(random_state=rng).as_quat()]
    for k,(p,r) in zip(('left','right'),relative_poses(f)):
        ref=env['_process_xr_pose'](None,f[k],f['head'])
        err=max(err,np.max(abs(p-ref[:3,3])),np.max(abs(r-ref[:3,:3])))
check('G1_reference_200_relative_poses',err<1e-10)
neutral=synthetic()
toggle=synthetic(menu=True,right_grip=1.)
cal=synthetic(menu=True,left_trigger=1.,left_grip=1.)
def upper_arm_tilts():
    return [np.degrees(np.arccos(np.clip(-s.data.xaxis[s.model.joint(f'xarm_{side}_joint3').id,2],-1,1)))
            for side in ('left','right')]
q0=s.data.qpos.copy()
check('vertical_upper_arms_at_start',max(upper_arm_tilts())<.01)
step(neutral,10);step(synthetic(left=(.12,0,0),left_trigger=1.),5)
check('disabled_ignores_hands_and_grippers',equal(q0))
step(synthetic(menu=True,right_grip=.98))
check('strict_button_threshold',not s.active)
step(cal,8)
check('calibration_holds',not s.active and equal(q0))
step(neutral);step(toggle,15)
check('held_button_single_toggle',s.active and equal(q0))
step(neutral)
origin=wrist_poses()
stage='左手抬升与转腕'
for u in np.linspace(0,1,60): step(synthetic(left=(0,0,.05*u),left_rot=(0,0,12*u)))
lp,la=delta(0,origin)
check('left_50mm_12deg_no_right_motion',s.active and np.linalg.norm(lp-[0,0,50])<.5 and abs(la-12)<.3 and np.allclose(s.data.qpos[9:16],q0[9:16]))
stage='双臂与夹爪'
for u in np.linspace(0,1,75):
    spec=dict(left=(0,.015*u,.05),left_rot=(0,0,12),right=(.04*u,0,0),right_rot=(0,-10*u,0),left_trigger=u,right_trigger=1-u)
    step(synthetic(**spec))
rp,ra=delta(1,origin)
check('both_arms_and_grippers',s.active and np.linalg.norm(rp-[40,0,0])<.5 and abs(ra-10)<.3 and abs(delta(0,origin)[0][1]-15)<.5 and s.data.qpos[7]==0 and abs(s.data.qpos[16]-.044)<1e-8)
stage='一起平移、转身'
before=wrist_poses()
for u in np.linspace(0,1,65):step(synthetic(**spec,head=(.2*u,.1*u,0),yaw=60*u))
drift=max(np.linalg.norm(delta(k,before)[0]) for k in (0,1))
check('head_and_hands_common_translation_yaw',drift<.2)
stage='重新校准'
arm_indices=np.concatenate(s.indices)
finger_indices=[7,8,16,17]
before_cal=s.data.qpos.copy()
check('both_arms_moved_before_home',all(np.linalg.norm(before_cal[idx]-q0[idx])>.01 for idx in s.indices))
step(cal); saved=s.data.qpos.copy()
check('recalibration_restores_14_home_joints',np.array_equal(saved[arm_indices],q0[arm_indices]))
check('recalibration_preserves_grippers',np.array_equal(saved[finger_indices],before_cal[finger_indices]))
check('vertical_upper_arms_after_calibration',max(upper_arm_tilts())<.01)
check('active_recalibration_disables',not s.active)
step(neutral);step(toggle);step(neutral,5)
check('reengage_no_jump',s.active and equal(saved))
stage='只移动头显'
before=wrist_poses()
for u in np.linspace(0,1,50):
    f=synthetic()
    f['head']=synthetic(head=(.02*u,0,0))['head']
    step(f)
check('head_only_changes_both_targets',s.active and all(np.linalg.norm(delta(k,before)[0]-[-20,0,0])<.5 for k in (0,1)))
stage='右臂独立跟随'
step(toggle);step(neutral);step(toggle);step(neutral)
before=wrist_poses()
for u in np.linspace(0,1,45):step(synthetic(right=(0,0,.025*u)))
check('right_only',s.active and np.linalg.norm(delta(0,before)[0])<.1 and abs(delta(1,before)[0][2]-25)<.5)
stage='暂停与失联'
saved=s.data.qpos.copy()
step(toggle);step(synthetic(right=(.2,0,0)),5)
check('explicit_stop_holds',not s.active and equal(saved))
step(toggle);step(neutral)
step(neutral,20,stamp=s.last_stamp)
check('stale_input_disables',not s.active and equal(saved))
step(neutral);step(toggle);step(neutral)
step(synthetic(right=(2,0,0)))
check('tracking_jump_atomic_hold',not s.active and equal(saved) and s.last_reject==['right'])
step(neutral);step(toggle);step(neutral);step(dict(neutral,head=[0]*7))
check('invalid_tracking_disables',not s.active and equal(saved))
check('all_joints_within_limits',all(f['valid'] for f in rows))
summary=dict(checks=checks,frames=len(rows),left_mm=lp.tolist(),right_mm=rp.tolist(),left_deg=la,right_deg=ra,common_motion_drift_mm=drift,g1_max_coordinate_difference=err)
(ROOT/'results').mkdir(exist_ok=True)
(ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2))
with (ROOT/'viewer/replay.jsonl').open('w') as out:
    for row in rows: print(json.dumps(row,separators=(',',':'),ensure_ascii=False),file=out)
print(json.dumps(summary,indent=2))
