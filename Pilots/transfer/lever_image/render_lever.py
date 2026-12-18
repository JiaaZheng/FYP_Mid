"""Replay the first OOD lever failure after arm clipping. Render two matched final views."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import mujoco as mj
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'expert'))
from replay_expert import JOINTS, CHANNELS, build,commands,layout,advance_frame,Score,low,high
from scene import _camera_axes

with (HERE.parent/'expert'/'expert_episodes.csv').open() as f:
    rec=next(r for r in csv.DictReader(f) if r['task']=='lever' and r['domain']=='ood' and
        r['original_success']=='1' and r['arm_only_success']=='0' and 'R_J4' in r['changed_channels'].split('|'))
spec=layout('lever','ood',int(rec['seed']))
targets=commands(spec,*build(spec))
assert hashlib.sha256(targets.tobytes()).hexdigest()==rec['action_sha256']
arm_only=targets.copy()
arm_only[:,JOINTS]=np.clip(targets,low,high)[:,JOINTS]
which=[CHANNELS[i] for i in np.flatnonzero(np.any(targets!=arm_only,axis=0))]
assert which==['R_J4']
x,y=spec['origin_xy']
target=[x+.006,y+.012,.403]
views=[('front',[x+.006,y-.355,.73],16)]
result={'seed':spec['seed'],'task':'lever','domain':'ood','action_sha256':rec['action_sha256'],
        'arm_only_changed_channels':which,'arm_only_changed_steps':int(np.any(targets!=arm_only,axis=1).sum()),
        'max_arm_change_rad':float(np.abs(targets-arm_only).max()),'goal_deg':48,'renders':[]}
for name,actions in [('original',targets),('arm_only',arm_only)]:
    m,d,io=build(spec)
    judge=Score(spec,m,d)
    for i,a in enumerate(actions):
        d.ctrl[:]=io.controls(a)
        advance_frame(m,d,i)
        last=judge.observe(m,d)
    angle=float(d.joint('mechanism').qpos[0])
    expected=float(rec[name+'_final_mechanism'])
    assert abs(angle-expected)<1e-10
    assert int(judge.passed())==int(rec[name+'_success'])
    assert not last[4] and not any(d.warning.number)
    assert abs(d.time-10)<1e-8
    m.vis.global_.offwidth=1440
    m.vis.global_.offheight=1080
    with mj.Renderer(m,height=1080,width=1440) as renderer:
        for view,eye,fovy in views:
            c=m.camera('detail')
            c.pos[:]=eye
            c.fovy[:]=fovy
            xaxis,yaxis=np.fromstring(_camera_axes(eye,target,[0,0,1]),sep=' ').reshape(2,3)
            mj.mju_mat2Quat(c.quat,np.column_stack((xaxis,yaxis,np.cross(xaxis,yaxis))).flatten())
            mj.mj_forward(m,d)
            renderer.update_scene(d,camera='detail')
            image=Image.fromarray(renderer.render().copy())
            out=HERE/f'{name}-{view}.png'
            image.save(out)
            result['renders'].append(dict(file=out.name,eye=eye,target=target,fovy=fovy,condition=name,
                time_s=round(d.time,6),recorded_rad=expected,replayed_rad=angle,angle_deg=float(np.rad2deg(angle)),
                success=bool(judge.passed()),final_pad_contact=bool(last[4]),streak=int(judge.streak),
                sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    print(name,angle,np.rad2deg(angle),expected,judge.passed(),last[4])
(HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
