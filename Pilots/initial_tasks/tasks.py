"""Five contact-based L1 tasks with paired nominal/OOD scene seeds."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from expert import ArmIK, RobotIO
from scene import HOME, TABLE_Z, _camera_axes

SEEDS = [91201, 91202, 91203, 91204, 91205]
FRAMES = 300
FPS = 30
CAMERAS = ("head", "left_wrist", "right_wrist")
PROMPTS = {
    "button":"Press the yellow spring button down with the right gripper, then release it.",
    "drawer":"Grasp the drawer handle with the right gripper and pull the drawer open toward the robot.",
    "lever":"Turn the blue lever counterclockwise with the right gripper.",
    "push":"Push the puck across the green line along the lane without lifting it.",
    "lift":"Lift the red block vertically with the right gripper and hold it above its starting point.",
}
def vec(x):
    return " ".join(str(float(a)) for a in x)

def node(parent,tag,**fields):
    return ET.SubElement(parent,tag,{k:(vec(v) if isinstance(v,(list,tuple,np.ndarray)) else str(v)) for k,v in fields.items()})

def geom(parent,name,kind,size,color,**kw):
    return node(parent,"geom",name=name,type=kind,size=size,rgba=color,**kw)

def decoration(parent,name,kind,size,color,**kw):
    return geom(parent,name,kind,size,color,contype=0,conaffinity=0,group=1,**kw)

def layout(task,domain,seed):
    rng=np.random.default_rng(seed)
    offset=rng.uniform(-.006,.006,2)
    xy=np.array((.326,-.28))+offset
    if domain=="ood":
        xy+=np.array((.026,.022))
    return dict(task=task,domain=domain,seed=seed,origin_xy=xy.tolist(),
                illumination=([.54,.63,.85] if domain=="ood" else [.87,.85,.80]),
                stiffness=(180 if domain=="ood" else 90),drawer_damping=(4.5 if domain=="ood" else 2.0),
                lever_damping=(.022 if domain=="ood" else .009),puck_friction=(.85 if domain=="ood" else .38),
                block_mass=(.070 if domain=="ood" else .035))

def build(spec):
    root=ET.parse(Path(__file__).with_name("l1_kinematic.xml")).getroot()
    world=root.find("worldbody")
    node(root,"option",timestep=1/300,integrator="implicitfast",cone="elliptic",iterations=50)
    vis=node(root,"visual")
    node(vis,"map",znear=".005")
    node(vis,"global",offwidth=720,offheight=540)
    node(vis,"headlight",ambient=".24 .24 .24",diffuse=".35 .35 .35",specular=".08 .08 .08")
    node(world,"light",directional="true",pos=".30 -.4 1.8",dir="-.2 .35 -1",diffuse=spec["illumination"])
    node(world,"light",pos=".9 .3 1.2",dir="-.4 -.15 -1",diffuse=".30 .31 .34",castshadow="false")
    arm=".81 .84 .85 1"; dark=".17 .22 .25 1"; rubber=".085 .11 .12 1"
    torso=world.find("body")
    decoration(torso,"column","capsule",[.045],dark,fromto="0 0 .055 0 0 .67")
    decoration(torso,"base","cylinder",[.11,.025],dark,pos="0 0 .045")
    actuator=node(root,"actuator")
    for side in ["left","right"]:
        for j in range(1,8):
            b=torso.find(f".//body[@name='{side}_link{j}']")
            end=np.fromstring(b.find("body").get("pos"),sep=" ")
            if np.linalg.norm(end)>.025:
                decoration(b,f"{side}_shell{j}","capsule",[.021 if j<6 else .015],arm,
                           fromto=np.r_[end*.12,end*.88])
            decoration(b,f"{side}_motor{j}","sphere",[.023 if j<5 else .018],dark)
            joint=b.find("joint")
            joint.set("damping",".8"); joint.set("armature",".025")
            node(actuator,"position",name=f"{side}_joint{j}_ctrl",joint=joint.get("name"),
                 kp=[550,550,320,380,180,160,160][j-1],kv=[30,30,16,16,8,7,7][j-1])
        link=torso.find(f".//body[@name='{side}_link8']")
        decoration(link,f"{side}_wrist_shell","capsule",[.018],arm,fromto="0 0 0 0 -.025 .091")
        hand=torso.find(f".//body[@name='{side}_hand']")
        decoration(hand,f"{side}_palm","box",[.025,.038,.013],dark)
        node(hand,"site",name=f"{side}_tcp",pos="0 .006 .08",size=".002",rgba="0 0 0 0")
        eye=np.array([.062,.006,.004])
        node(hand,"camera",name=f"{side}_wrist",fovy=80,pos=eye,xyaxes=_camera_axes(eye,[0,.006,.115],[0,1,0]))
        for k in [1,2]:
            finger=hand.find(f"body[@name='{side}_finger{k}']")
            decoration(finger,f"{side}_rail{k}","box",[.009,.003,.027],dark,pos="0 0 .036")
            geom(finger,f"{side}_pad{k}","box",[.011,.003,.010],rubber,pos=[0,(1 if k==1 else -1)*.003,.065],
                 friction="1.5 .005 .0001",condim=4,priority=2,solref=".008 1")
            joint=finger.find("joint")
            node(actuator,"position",name=f"{side}_finger{k}_ctrl",joint=joint.get("name"),kp=450,kv=3,
                 forcerange="-8 8")
    for b in torso.iter("body"): b.set("gravcomp","1")
    node(world,"camera",name="head",pos=".08 0 1.02",xyaxes=_camera_axes([.08,0,1.02],[.525,0,.38],[0,0,1]),fovy=68)
    node(world,"camera",name="overview",pos=".91 -.78 .85",xyaxes=_camera_axes([.91,-.78,.85],[.205,-.115,.49],[0,0,1]),fovy=46)
    node(world,"camera",name="detail",pos=".60 -.51 .70",xyaxes=_camera_axes([.60,-.51,.70],[.335,-.25,.415],[0,0,1]),fovy=39)
    geom(world,"table","box",[.30,.45,.016],".50 .405 .307 1",pos=".525 0 .364",friction=".7 .005 .0001")
    decoration(world,"ground","plane",[3,3,.02],".28 .33 .36 1")
    for i,(x,y) in enumerate([(.26,-.41),(.79,-.41),(.26,.41),(.79,.41)]):
        decoration(world,f"leg{i}","box",[.02,.02,.17],dark,pos=[x,y,.174])
    task=spec["task"]; x,y=spec["origin_xy"]; z=TABLE_Z
    gold=".97 .64 .08 1"; blue=".09 .49 .80 1"; green=".14 .76 .46 1"; red=".87 .22 .13 1"
    if task=="button":
        geom(world,"housing","cylinder",[.034,.012],dark,pos=[x,y,z+.012])
        b=node(world,"body",name="moving",pos=[x,y,z+.029],gravcomp=1)
        node(b,"joint",name="mechanism",type="slide",axis="0 0 -1",range="0 .018",stiffness=spec["stiffness"],damping=1)
        geom(b,"target","cylinder",[.023,.010],gold,mass=".025",contype=2,conaffinity=1)
        # The button shaft passes through the decorative housing.
        world.find("geom[@name='housing']").set("contype","0"); world.find("geom[@name='housing']").set("conaffinity","0")
    elif task=="drawer":
        for sign in [-1,1]:
            decoration(world,"track"+str(sign),"box",[.061,.003,.008],dark,pos=[x-.012,y+sign*.034,z+.009])
        b=node(world,"body",name="moving",pos=[x,y,z+.016],gravcomp=1)
        node(b,"joint",name="mechanism",type="slide",axis="-1 0 0",range="0 .070",damping=spec["drawer_damping"],frictionloss=".08")
        decoration(b,"drawer_floor","box",[.039,.030,.005],blue)
        for sign in [-1,1]:
            decoration(b,"wall"+str(sign),"box",[.039,.003,.012],blue,pos=[0,sign*.029,.009])
        decoration(b,"face","box",[.003,.032,.015],dark,pos=[-.039,0,.007])
        geom(b,"target","box",[.010,.012,.016],gold,pos=[-.023,0,.031],mass=".07")
    elif task=="lever":
        decoration(world,"pivot_base","cylinder",[.047,.006],dark,pos=[x,y,z+.006])
        b=node(world,"body",name="moving",pos=[x,y,z+.014],gravcomp=1)
        node(b,"joint",name="mechanism",type="hinge",axis="0 0 1",range="-.08 1.55",damping=spec["lever_damping"],frictionloss=".001")
        geom(b,"bar","box",[.027,.006,.004],blue,pos=".025 0 0",mass=".02")
        geom(b,"target","cylinder",[.009,.014],gold,pos=".050 0 .015",mass=".02")
        decoration(world,"lever_goal","sphere",[.005],green,pos=[x+.025,y+.043,z+.014])
    else:
        b=node(world,"body",name="moving",pos=[x,y,z+(.016 if task=="lift" else .012)+.0001])
        node(b,"freejoint",name="object_free")
        if task=="lift":
            geom(b,"target","box",[.015,.015,.016],red,mass=spec["block_mass"],friction="1.2 .005 .0001",condim=4)
            decoration(world,"start_area","cylinder",[.035,.0005],dark,pos=[x,y,z+.0003])
        else:
            geom(b,"target","cylinder",[.019,.012],gold,mass=".05",priority=1,friction=[spec["puck_friction"],.005,.0001],condim=4)
            for sign in [-1,1]:
                decoration(world,"lane"+str(sign),"box",[.001,.066,.0006],dark,pos=[x+sign*.038,y+.031,z+.0003])
            decoration(world,"goal_line","box",[.038,.002,.0008],green,pos=[x,y+.050,z+.0005])
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode")); d=mj.MjData(m)
    if task=="push": m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_MULTICCD)
    robot=RobotIO(m)
    home=np.r_[HOME["left"],.032,HOME["right"],.032]
    for ids,values in zip(robot.joint_addresses,home.reshape(2,8)): d.qpos[ids]=values[:7]
    for ids in robot.finger_addresses: d.qpos[ids]=.032
    d.ctrl[:]=robot.controls(home); mj.mj_forward(m,d)
    hand=d.body("left_hand"); rot=hand.xmat.reshape(3,3); cam=m.camera("left_wrist")
    axes=np.fromstring(_camera_axes(cam.pos,rot.T@(np.array([.35,-.22,.41])-hand.xpos),rot.T@np.array([0.,0.,1.])),sep=" ")
    mat=np.column_stack([axes[:3],axes[3:],np.cross(axes[:3],axes[3:])])
    mj.mju_mat2Quat(cam.quat,mat.flatten()); mj.mj_forward(m,d)
    return m,d,robot

def commands(spec,m,d,robot):
    home=robot.state(d); target=d.geom("target").xpos.copy(); xyz=target.copy()
    ik=ArmIK(m,d,robot)
    # TCP has local +Z pointing down and jaw closure along world Y.
    rotation=np.diag([1.,-1.,-1.]); prior=home[8:15].copy()
    phases=[]
    def waypoint(pos,grip,frames):
        nonlocal prior
        q,err=ik.solve(pos,rotation,prior)
        if err>.014: raise ValueError(f"IK residual {err:.4f} for {pos}")
        phases.append((q,grip,frames)); prior=q
    task=spec["task"]
    if task=="push": xyz[1]-=.041
    start=xyz+[0,0,.072]
    waypoint(start,.004 if task in ("button","push") else .038,58)
    if task=="button":
        waypoint(xyz+[0,0,.016],.004,32); waypoint(xyz+[0,0,-.014],.004,38)
        waypoint(xyz+[0,0,-.014],.004,25); waypoint(start,.020,48)
    elif task=="push":
        waypoint(xyz+[0,0,.002],.003,42); waypoint(xyz+[0,.088,.002],.003,66)
        waypoint(xyz+[0,.075,.064],.025,45)
    else:
        waypoint(xyz,.038,39); waypoint(xyz,.0015,28)
        if task=="lift":
            waypoint(xyz+[0,0,.080],.0015,45)
        elif task=="drawer":
            shifted=xyz+[-.060,0,0]
            waypoint(shifted,.0015,66); waypoint(shifted,.038,25); waypoint(shifted+[0,0,.063],.038,32)
        else:
            center=d.body("moving").xpos.copy()
            for a in np.linspace(.12,1.20,9):
                shifted=xyz+np.r_[.050*(np.array([np.cos(a),np.sin(a)])-[1,0]),0]
                waypoint(shifted,.0015,8)
            waypoint(shifted,.038,22); waypoint(shifted+[0,0,.069],.038,28)
    out=[]; prev=home.copy()
    for q,grip,n in phases:
        goal=np.r_[home[:8],q,grip]
        t=np.arange(1,n+1)[:,None]/n; mix=t**3*(10+t*(-15+6*t))
        out.extend(prev+(goal-prev)*mix); prev=goal
    out.extend([prev]*(FRAMES-len(out)))
    return np.asarray(out,dtype=np.float32)

class Score:
    def __init__(self,spec,m,d):
        self.spec=spec; self.origin=d.geom("target").xpos.copy()
        self.pads={m.geom(f"right_pad{k}").id for k in (1,2)}
        self.target=m.geom("target").id
        self.peak=0.; self.peak_z=0.; self.contact=False; self.both=False; self.streak=0
    def observe(self,m,d):
        partners=set()
        for c in d.contact:
            if c.efc_address>=0 and c.dist<=.0001 and self.target in (c.geom1,c.geom2):
                partners.add(c.geom2 if c.geom1==self.target else c.geom1)
        contact=bool(partners & self.pads); both=self.pads<=partners
        self.contact|=contact; self.both|=both
        delta=d.geom("target").xpos-self.origin
        self.peak_z=max(self.peak_z,float(delta[2])); task=self.spec["task"]
        q=float(d.joint("mechanism").qpos[0]) if task in ("button","drawer","lever") else 0.
        if contact: self.peak=max(self.peak,q)
        if task=="button": ok=self.peak>=.008 and not contact and abs(q)<.002
        elif task=="drawer": ok=self.both and q>=.045 and not contact
        elif task=="lever": ok=self.contact and q>=np.deg2rad(48) and not contact
        elif task=="push": ok=self.contact and delta[1]>=.050 and abs(delta[0])<=.025 and self.peak_z<.01 and not contact and np.linalg.norm(d.joint("object_free").qvel[:3])<.01 and abs(delta[2])<.004
        else: ok=both and delta[2]>=.050 and np.linalg.norm(delta[:2])<=.035
        self.streak=self.streak+1 if ok else 0
        return np.r_[q,delta,float(contact),float(both),self.streak]
    def passed(self):
        return self.streak>=(30 if self.spec["task"]=="lift" else 15)
