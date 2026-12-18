"""Kinematics-only G1 ALOHA comparison using the checked-out GR00T WBC solver."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent / 'cus_gr00t_wbc'
sys.path.insert(0, str(REPO))
from gr00t_wbc.control.robot_model.instantiation import instantiate_g1_aloha_robot_model
from gr00t_wbc.control.robot_model.robot_model import ReducedRobotModel
from gr00t_wbc.control.teleop.pre_processor.wrists.wrists import WristsPreProcessor
from gr00t_wbc.control.teleop.solver.body.body_ik_solver import BodyIKSolver, BodyIKSolverSettings

URDF = REPO / 'gr00t_wbc/control/robot_model/model_data/g1/g1_29dof_aloha_reduced.urdf'
SIDES = ('left','right')
FLOOR = np.array([0,0,.79])

def wrists(hands):
    out={}
    for side,(p,r) in zip(SIDES,hands,strict=True):
        pose=np.eye(4)
        pose[:3,:3]=r
        pose[:3,3]=p
        out[side+'_wrist']=pose
    return out

class G1:
    def __init__(self):
        self.full=instantiate_g1_aloha_robot_model()
        self.body=ReducedRobotModel.from_active_groups(self.full,['upper_body'])
        self.solver=BodyIKSolver(BodyIKSolverSettings())
        self.solver.register_robot(self.body)
        self.names=list(self.full.supplemental_info.hand_frame_names[s] for s in SIDES)
        self.links=[e.get('name') for e in ET.parse(URDF).findall('link') if e.find('visual') is not None]
        self.reset()

    def reset(self):
        self.solver.initialize()
        self.q=self.solver.configuration.q.copy()
        self.body.cache_forward_kinematics(self.q)
        self.goals={n:self.full.frame_placement(n).np.copy() for n in self.names}
        self.engaged=False

    def anchor(self,hands):
        pre=WristsPreProcessor(self.full.supplemental_info.teleop_upper_body_motion_scale)
        pre.register(self.body)
        current={n:self.full.frame_placement(n).np.copy() for n in self.names}
        pre.calibrate(wrists(hands),'pico')
        if self.engaged:
            pre.robot_world_T_init_ee=current
        self.pre=pre
        self.goals=pre(wrists(hands))
        for _ in range(1 if self.engaged else 50):
            self.q=self.solver(self.goals)
        self.engaged=True

    def step(self,hands,triggers):
        self.goals=self.pre(wrists(hands))
        self.q=self.solver(self.goals)
        for side,trigger in zip(SIDES,triggers,strict=True):
            j=self.body.joint_to_dof_index[side+'_gripper_joint']
            self.q[j]=self.body.upper_joint_limits[j]*trigger
        self.body.cache_forward_kinematics(self.q)

    def roll(self):
        return float(np.rad2deg(self.q[self.body.joint_to_dof_index['right_shoulder_roll_joint']]))

    def snapshot(self):
        bodies=[]
        for link in self.links:
            pose=self.full.frame_placement(link)
            bodies.append([*(pose.translation+FLOOR),*Rotation.from_matrix(pose.rotation).as_quat(scalar_first=True)])
        sides=[]
        for name in self.names:
            p=self.full.frame_placement(name).translation
            goal=self.goals[name][:3,3]
            sides.append(dict(pos=(p+FLOOR).tolist(),target=(goal+FLOOR).tolist(),err_mm=float(1000*np.linalg.norm(p-goal))))
        return dict(bodies=np.round(bodies,7).tolist(),sides=sides)
