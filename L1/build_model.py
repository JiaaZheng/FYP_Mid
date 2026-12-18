"""Reconstruct the delivered model's kinematics using a saved reference and URDF axes."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent
SIDES = ('left','right')
START = [[.1413366903181501,-.44400701915007197,.0534905012588702,1.5,-.012397955291065799,.12722209506370596,-.0061951628900591],
         [-.1413366903181501,.44400701915007197,-.0534905012588702,1.5,.012397955291065799,.12722209506370596,.0061951628900591]]

def transform(x):
    T = np.eye(4)
    T[:3,:3] = R.from_quat(x[3:],scalar_first=True).as_matrix()
    T[:3,3] = x[:3]
    return T

def vec(v):
    return ' '.join(format(x,'.12g') for x in v)

def build():
    refs = [json.loads(line) for line in (ROOT/'models/vendor_reference.jsonl').open()]
    ref = refs[0]
    urdf = ET.parse(ROOT/'models/v10_follower.urdf')
    root = ET.Element('mujoco',model='L1 kinematic replay model')
    ET.SubElement(root,'compiler',angle='radian')
    world = ET.SubElement(root,'worldbody')
    elements = [world]
    base = [transform(b) for b in ref['bodies']]
    joints = []
    def body(i,parent,name):
        local = np.linalg.inv(base[parent]) @ base[i]
        node = ET.SubElement(elements[parent],'body',name=name,pos=vec(local[:3,3]),
                             quat=vec(R.from_matrix(local[:3,:3]).as_quat(scalar_first=True)))
        ET.SubElement(node,'inertial',pos='0 0 0',mass='0.1',diaginertia='.001 .001 .001')
        assert len(elements)==i
        elements.append(node)
        return node
    body(1,0,'torso')
    for k,side in enumerate(SIDES):
        offset=2+13*k
        body(offset,1,side+'_base')
        for j in range(1,8):
            name=f'xarm_{side}_joint{j}'
            desc=urdf.find(f"joint[@name='{name}']")
            axis=desc.find('axis').get('xyz')
            limits=desc.find('limit')
            node=body(offset+j,offset+j-1,f'{side}_link{j}')
            ET.SubElement(node,'joint',name=name,axis=axis,range=limits.get('lower')+' '+limits.get('upper'),ref=str(START[k][j-1]))
            joints.append((offset+j,offset+j-1,np.fromstring(axis,sep=' '),START[k][j-1]))
        body(offset+8,offset+7,side+'_link8')
        body(offset+9,offset+8,side+'_hand')
        body(offset+10,offset+9,side+'_tcp')
        moved=max(refs,key=lambda f:f['sides'][k]['finger_m'])
        for j in range(2):
            i=offset+11+j
            node=body(i,offset+9,f'{side}_finger{j+1}')
            pose=np.linalg.inv(transform(moved['bodies'][offset+9])) @ transform(moved['bodies'][i])
            orig=np.linalg.inv(base[offset+9]) @ base[i]
            axis=orig[:3,:3].T @ (pose[:3,3]-orig[:3,3])
            axis/=np.linalg.norm(axis)
            ET.SubElement(node,'joint',name=f'{side}_finger_q{j+1}',type='slide',axis=vec(axis),range='0 .044')
    ET.indent(root)
    path=ROOT/'models/l1_kinematic.xml'
    ET.ElementTree(root).write(path,encoding='utf-8')
    model=mj.MjModel.from_xml_path(str(path))
    data=mj.MjData(model)
    max_mm=max_deg=max_finger_mm=0.
    for frame in refs:
        poses=[transform(b) for b in frame['bodies'][:28]]
        for n,(i,parent,axis,q0) in enumerate(joints):
            initial_rel=base[parent][:3,:3].T @ base[i][:3,:3]
            observed_rel=poses[parent][:3,:3].T @ poses[i][:3,:3]
            data.qpos[n if n<7 else n+2]=q0+axis @ R.from_matrix(initial_rel.T @ observed_rel).as_rotvec()
        for k in range(2):
            data.qpos[k*9+7:k*9+9]=frame['sides'][k]['finger_m']
        mj.mj_forward(model,data)
        for i in range(1,28):
            diff=1000*np.linalg.norm(data.xpos[i]-poses[i][:3,3])
            if i in (13,14,26,27): max_finger_mm=max(max_finger_mm,diff)
            else: max_mm=max(max_mm,diff)
            max_deg=max(max_deg,np.degrees(R.from_matrix(data.xmat[i].reshape(3,3).T @ poses[i][:3,:3]).magnitude()))
    result=dict(frames=len(refs),max_link_origin_error_mm=max_mm,max_finger_origin_error_mm=max_finger_mm,max_link_orientation_error_deg=max_deg)
    print(json.dumps(result,indent=2))
    assert max_mm < .1 and max_finger_mm < .1 and max_deg < .05
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/model_check.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__': build()
