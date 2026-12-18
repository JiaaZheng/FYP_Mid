"""PICO head-relative targets and two bounded 7-DoF IK solves, simulation only."""
from pathlib import Path
import math
import numpy as np
import mujoco as mj
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent
C = np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]])
WRIST_TURN_PENALTIES = np.array([6., 6., 12., 2., 1., 1., 1.])
SIDES = ('left','right')

def relative_poses(frame):
    def pose(key):
        raw = np.asarray(frame[key], dtype=float)
        if raw.shape != (7,) or not np.isfinite(raw).all() or not .95 < np.linalg.norm(raw[3:]) < 1.05:
            raise ValueError(key)
        return C @ raw[:3], C @ R.from_quat(raw[3:]).as_matrix() @ C.T
    hp, hr = pose('head')
    yaw = math.atan2(hr[1,0],hr[0,0])
    heading = R.from_euler('z',-yaw).as_matrix()
    result=[]
    for side in SIDES:
        p,r=pose(side)
        result.append((heading @ (p-hp), heading @ r))
    return result

def synthetic(head=(0,0,0), yaw=0., left=(0,0,0),right=(0,0,0),left_rot=(0,0,0),right_rot=(0,0,0),**buttons):
    """Displacements in robot heading coordinates. Output in PICO raw xyzw format."""
    def raw(p,r):
        return [*(C.T @ p),*R.from_matrix(C.T @ r @ C).as_quat()]
    hr=R.from_euler('z',yaw,degrees=True).as_matrix()
    hp=np.array(head)+[0,0,1.55]
    f=dict(head=raw(hp,hr),menu=False,left_grip=0.,right_grip=0.,left_trigger=0.,right_trigger=0.,tracked=True)
    for k,(side,dp,rot) in enumerate(zip(SIDES,[left,right],[left_rot,right_rot])):
        p=np.array([.27,.19*(-1)**k,-.29])+dp
        f[side]=raw(hp+hr @ p,hr @ R.from_rotvec(rot,degrees=True).as_matrix())
    return dict(f,**buttons)

class Session:
    def __init__(self, rotation_pivot="wrist"):
        if rotation_pivot not in ("wrist","tcp"):
            raise ValueError("rotation_pivot must be wrist or tcp")
        self.rotation_pivot=rotation_pivot
        self.model=mj.MjModel.from_xml_path(str(ROOT/'models/l1_kinematic.xml'))
        self.data=mj.MjData(self.model)
        self.fingers=[np.array([self.model.joint(f'{side}_finger_q{j}').qposadr[0] for j in (1,2)]) for side in SIDES]
        for idx in self.fingers:
            self.data.qpos[idx]=self.model.jnt_range[idx,1]
        self.tcp=[self.model.body(s+'_tcp').id for s in SIDES]
        self.indices=[np.array([self.model.joint(f'xarm_{s}_joint{j}').qposadr[0] for j in range(1,8)]) for s in SIDES]
        # Each column corresponds to J1..J7. Zero shoulder pitch/roll aligns the upper-arm shaft with gravity.
        self.arm_home=self.model.qpos0.copy()
        for idx in self.indices:
            self.arm_home[idx[:2]]=(0.,0.)
        self.restore_arm_home()
        self.active=False
        self.armed=False
        self.last_stamp=None
        self.last_fresh=None
        self.targets=self.actual()
        self.event='等待校准或启用'
        self.last_reject=[]
    def restore_arm_home(self):
        for idx in self.indices:
            self.data.qpos[idx]=self.arm_home[idx]
        mj.mj_forward(self.model,self.data)

    def actual(self):
        return [(self.data.xpos[i].copy(),self.data.xmat[i].reshape(3,3).copy()) for i in self.tcp]
    def hold(self, reason):
        self.active=False
        self.armed=False
        self.targets=self.actual()
        self.event=reason
    def trigger_for_current_opening(self,k):
        idx=self.fingers[k][0]
        closed,opened=self.model.jnt_range[idx]
        return (opened-self.data.qpos[idx])/(opened-closed)

    def calibrate(self,hands):
        self.previous_hands=hands
        self.reference=hands
        self.gripper_ready=[False,False]
        self.previous_trigger=[None,None]
        self.origin=self.actual()
        self.reference_q=[self.data.qpos[idx].copy() for idx in self.indices]
        # Offset from the last wrist hinge to the grasp point, in the calibrated base frame.
        self.wrist_offsets=[]
        for k,side in enumerate(SIDES):
            joint=self.model.joint(f'xarm_{side}_joint7').id
            offset=self.origin[k][0]-self.data.xanchor[joint]
            self.wrist_offsets.append(offset if self.rotation_pivot=="wrist" else np.zeros(3))
        self.targets=self.actual()
    def solve(self,k,p,r,dt,turn_fraction):
        m,d=self.model,self.data
        idx=self.indices[k]
        start=d.qpos[idx].copy()
        lo,hi=m.jnt_range[idx].T
        # Bound the total change over this input frame, including all IK iterations.
        lo=np.maximum(lo,start-1.6*dt)
        hi=np.minimum(hi,start+1.6*dt)
        jp=np.zeros((3,m.nv)); jr=np.zeros_like(jp)
        body=self.tcp[k]
        # Position in metres; wrist angle is a soft objective near full extension.
        damping=.006*np.diag(1.+turn_fraction*(WRIST_TURN_PENALTIES-1.))
        wrist_weight=.065
        # Apply the same swivel preference throughout a reach, including while
        # the wrist is still rotated. The Cartesian task retains priority.
        posture_weight=0.04
        ref_q=self.reference_q[k]
        def residual():
            ep=p-d.xpos[body]
            er=R.from_matrix(r @ d.xmat[body].reshape(3,3).T).as_rotvec()
            return np.r_[ep,wrist_weight*er]
        for _ in range(8):
            error=residual()
            q=d.qpos[idx].copy()
            pose_close=np.linalg.norm(error[:3])<.00008 and np.linalg.norm(error[3:])<wrist_weight*.0005
            if pose_close and np.linalg.norm(ref_q-q)<1e-5:
                break
            mj.mj_jacBody(m,d,jp,jr,body)
            task=np.vstack((jp[:,idx],wrist_weight*jr[:,idx]))
            # At a redundant solution, minimize the weighted joint deviation along
            # task-null directions. Retain distal-joint preference for small wrist turns.
            _,singular,vt=np.linalg.svd(task,full_matrices=True)
            basis=vt[np.count_nonzero(singular>1e-7):]
            weighted=basis*(WRIST_TURN_PENALTIES**2)
            null=posture_weight*weighted/np.linalg.norm(weighted,axis=1,keepdims=True)
            posture=null@(ref_q-q)
            if pose_close and np.linalg.norm(posture)<1e-6:
                break
            jac=np.vstack((task,null,damping))
            delta=lsq_linear(jac,np.r_[error,posture,np.zeros(len(idx))],
                             bounds=(lo-q,hi-q),method='bvls').x
            if not np.isfinite(delta).all():
                return False
            if np.max(abs(delta))<1e-7:
                break
            old_cost=error@error+posture@posture
            for scale in (1.,.5,.25,.125):
                d.qpos[idx]=np.clip(q+scale*delta,lo,hi)
                mj.mj_forward(m,d)
                trial=residual()
                remaining=null@(ref_q-d.qpos[idx])
                if trial@trial+remaining@remaining < old_cost:
                    break
            else:
                d.qpos[idx]=q
                mj.mj_forward(m,d)
                break
        return True
    def step(self,f,now,stamp):
        self.last_reject=[]
        if self.last_fresh is not None and now-self.last_fresh>.25:
            self.hold('输入超时，等待重新启用')
        if not np.isfinite(stamp) or (self.last_stamp is not None and stamp<=self.last_stamp):
            if self.last_stamp is not None and stamp<self.last_stamp:
                self.hold('输入时间倒退')
                self.last_stamp=None
            return
        dt=min(.05,max(.001,now-self.last_fresh)) if self.last_fresh is not None else .02
        self.last_fresh,self.last_stamp=now,stamp
        try:
            hands=relative_poses(f)
            if not f['tracked'] or not all(np.isfinite(f[key]) and 0<=f[key]<=1 for key in ('left_trigger','right_trigger','left_grip','right_grip')):
                raise ValueError('tracking')
        except (ValueError,KeyError):
            self.hold('追踪失效，等待重新启用')
            return
        calibrate=f['menu'] and f['left_grip']>.98 and f['left_trigger']>.98
        toggle=f['menu'] and f['right_grip']>.98
        if not calibrate and not toggle:
            self.armed=True
        elif self.armed:
            self.armed=False
            if calibrate:
                # Restore arm joints only in the kinematic model. Grippers retain their opening.
                self.restore_arm_home()
                self.hold('已重新校准，双臂已回到模型初始姿态，跟随关闭')
                self.calibrate(hands)
            elif self.active:
                self.hold('控制关闭，保持姿态')
            else:
                self.calibrate(hands)
                for k,side in enumerate(SIDES):
                    value=f[side+'_trigger']
                    self.previous_trigger[k]=value
                    self.gripper_ready[k]=abs(value-self.trigger_for_current_opening(k))<.015
                self.active=True
                self.event='跟随已开启'
            return
        if not self.active or f['menu']:
            return
        # A tracking discontinuity is distinct from an accumulated, unreachable target.
        for side,(pos,rot),(prev_pos,prev_rot) in zip(SIDES,hands,self.previous_hands):
            if np.linalg.norm(pos-prev_pos)>.20 or R.from_matrix(rot@prev_rot.T).magnitude()>np.deg2rad(90):
                self.last_reject.append(side)
        if self.last_reject:
            self.hold('手柄相对位姿发生跳变，跟随关闭')
            return
        self.previous_hands=hands
        lag=[]

        prior=self.data.qpos.copy()
        for k,side in enumerate(SIDES):
            pos,rot=hands[k]
            p0,r0=self.reference[k]
            bp,br=self.origin[k]
            rotation=rot @ r0.T
            offset=self.wrist_offsets[k]
            goal=(bp+pos-p0+rotation@offset-offset,rotation@br)
            # Prefer distal joints for a pivoting wrist, relax that bias for translation.
            current_p,current_r=self.actual()[k]
            current_offset=current_r @ br.T @ offset
            wrist_error=np.linalg.norm((bp-offset+pos-p0)-(current_p-current_offset))
            angle=R.from_matrix(goal[1]@current_r.T).magnitude()
            arc=np.linalg.norm(offset)*angle
            turn_fraction=arc/(arc+4.*wrist_error+1e-8)
            self.targets[k]=goal
            if not self.solve(k,*goal,dt,turn_fraction):
                self.last_reject.append(side)
            else:
                body=self.tcp[k]
                err_mm=1000*np.linalg.norm(goal[0]-self.data.xpos[body])
                err_deg=np.degrees(R.from_matrix(goal[1]@self.data.xmat[body].reshape(3,3).T).magnitude())
                if err_mm>12 or err_deg>5:
                    arm=('左','右')[k]
                    lag.append(f'{arm}臂目标偏差 {err_mm:.0f} mm / {err_deg:.0f}°')
        self.event='跟随中 · '+'，'.join(lag) if lag else '跟随已开启'
        if self.last_reject:
            self.data.qpos[:]=prior
            mj.mj_forward(self.model,self.data)
            self.hold('解算数值异常，跟随关闭')
            return
        for k,side in enumerate(SIDES):
            value=f[side+'_trigger']
            idx=self.fingers[k]
            closed,opened=self.model.jnt_range[idx].T
            held=self.trigger_for_current_opening(k)
            old=self.previous_trigger[k]
            if abs(value-held)<.015 or (old is not None and (value-held)*(old-held)<=0):
                self.gripper_ready[k]=True
            self.previous_trigger[k]=value
            if self.gripper_ready[k]:
                self.data.qpos[idx]=opened+(closed-opened)*value
        mj.mj_forward(self.model,self.data)
    def snapshot(self,t):
        actual=self.actual()
        sides=[]
        for k,((p,r),(goal,gr)) in enumerate(zip(actual,self.targets)):
            sides.append(dict(pos=p.tolist(),target=goal.tolist(),finger_m=float(self.data.qpos[k*9+7]),
                              err_mm=1000*np.linalg.norm(p-goal),err_deg=np.degrees(R.from_matrix(gr@r.T).magnitude())))
        valid=np.isfinite(self.data.qpos).all() and np.all(self.data.qpos>=self.model.jnt_range[:,0]-1e-10) and np.all(self.data.qpos<=self.model.jnt_range[:,1]+1e-10)
        return dict(t=t,active=[self.active]*2,event=self.event,valid=bool(valid),sides=sides,
                    joints=[self.data.qpos[idx].tolist() for idx in self.indices],
                    bodies=np.round(np.column_stack((self.data.xpos,self.data.xquat)),7).tolist())
