"""Render the actual initial scene with a pre-existing close-up and two fixed spectator views."""
from pathlib import Path
import argparse,sys,json
import numpy as np
import mujoco as mj
from PIL import Image

parser=argparse.ArgumentParser()
parser.add_argument('simulation',type=Path)
parser.add_argument('raw',type=Path)
parser.add_argument('out',type=Path)
arg=parser.parse_args()
sys.path.insert(0,str(arg.simulation/'reproduce'))
from tasks import layout,build,SEEDS
from scene import _camera_axes
arg.out.mkdir(parents=True,exist_ok=True)
details=[]
for domain in ('nominal','ood'):
    row=json.loads((arg.raw / f'button_{domain}_91201_tuned.json').read_text())
    spec=layout('button',domain,SEEDS[0])
    assert all(row[k]==v for k,v in spec.items())
    m,d,robot=build(spec)
    tr=np.load(arg.raw/row['trace'])
    assert np.allclose(tr['state'][0],robot.state(d),atol=1e-7)
    summary={'seed':SEEDS[0],'domain':domain,'target_xyz':list(d.geom('target').xpos),
             'pad_xyz':[list(d.geom(f'right_pad{k}').xpos) for k in [1,2]],'contacts':[]}
    for c in d.contact:
        summary['contacts'].append([m.geom(c.geom1).name,m.geom(c.geom2).name,float(c.dist)])
    print(summary)
    m.vis.global_.offwidth=1440
    m.vis.global_.offheight=1080
    with mj.Renderer(m,height=1080,width=1440) as renderer:
        for view,eye,center,fovy in [('detail',None,None,None),('close',[.64,-.36,.59],[.315,-.265,.424],27),('raised',[.61,-.39,.86],[.312,-.263,.427],20)]:
            if eye is not None:
                cam=m.camera('detail')
                cam.pos[:]=eye
                cam.fovy[:]=fovy
                x,y=np.fromstring(_camera_axes(eye,center,[0,0,1]),sep=' ').reshape(2,3)
                mj.mju_mat2Quat(cam.quat,np.column_stack((x,y,np.cross(x,y))).flatten())
                mj.mj_forward(m,d)
            renderer.update_scene(d,camera='detail')
            im=Image.fromarray(renderer.render().copy())
            im.save(arg.out/f'button-{domain}-{view}.png')
            details.append(dict(**summary,frame='before first action',view=view,
                    eye=list(m.camera('detail').pos),camera_quaternion=list(m.camera('detail').quat),fovy=float(m.camera('detail').fovy[0])))
(arg.out/'scene_metadata.json').write_text(json.dumps(details,indent=2)+'\n')
