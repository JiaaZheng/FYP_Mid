"""Seven-axis CAN driver. Construction/probe never enables any motor."""
import ctypes as C
from pathlib import Path
import platform
import socket
import struct
import time

KP=[240.,240.,240.,240.,24.,31.,25.]
KD=[3.,3.,3.,3.,.2,.2,.2]
EFFORT=[40.,40.,27.,27.,7.,7.,7.]
CAN={'left':'can0','right':'can1'}


class Mit(C.Structure):
    _fields_=[(k,C.c_float) for k in ('pos','vel','kp','kd','torque')]


class Joint(C.Structure):
    _fields_=[(k,C.c_float) for k in ('pos','vel','torque')]


class CanArm:
    def __init__(self,side,root):
        self.side=side
        self.handle=C.c_void_p()
        self.frames=None
        self.last_rx={}
        self.enabled=False
        lib=Path(root)/'publish/xarm_can/package/lib'/platform.machine()/'libxarm_can_sdk.so'
        if not lib.is_file(): raise RuntimeError(f'未找到匹配架构 SDK：{lib}')
        self.sdk=C.CDLL(str(lib))
        signatures={
            'create':[C.c_char_p,C.c_int,C.POINTER(C.c_void_p)],
            'init_arm_motors':[C.c_void_p,C.POINTER(C.c_int),C.POINTER(C.c_uint32),C.POINTER(C.c_uint32),C.c_int],
            'get_arm_joint_states':[C.c_void_p,C.POINTER(Joint),C.c_int],
            'arm_mit_control':[C.c_void_p,C.POINTER(Mit),C.c_int],
            'recv_all':[C.c_void_p,C.c_int],
            'get_last_error':[C.c_char_p,C.c_int],
        }
        for name in ('destroy','enable_all','disable_all','refresh_all','set_callback_mode_state_all'):
            signatures[name]=[C.c_void_p]
        for name,args in signatures.items():
            fn=getattr(self.sdk,'xarm_sdk_'+name)
            fn.argtypes,fn.restype=args,C.c_int
        try:
            self.frames=socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
            self.frames.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FD_FRAMES,1)
            self.frames.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,
                b''.join(struct.pack('=II',i,0xC00007FF) for i in range(0x11,0x18)))
            self.frames.bind((CAN[side],))
            self.frames.setblocking(False)
            self.call('create',CAN[side].encode(),1,C.byref(self.handle))
            self.call('init_arm_motors',self.handle,(C.c_int*7)(4,4,1,1,0,0,0),
                      (C.c_uint32*7)(*range(1,8)),(C.c_uint32*7)(*range(0x11,0x18)),7)
            self.call('set_callback_mode_state_all',self.handle)
        except BaseException:
            self.close()
            raise

    def call(self,name,*args):
        rc=getattr(self.sdk,'xarm_sdk_'+name)(*args)
        if rc:
            buf=C.create_string_buffer(512)
            self.sdk.xarm_sdk_get_last_error(buf,len(buf))
            raise RuntimeError(f'{name} ({rc}): {buf.value.decode(errors="replace")}')

    def read(self):
        self.call('refresh_all',self.handle)
        self.call('recv_all',self.handle,1000)
        while True:
            try: packet=self.frames.recv(72)
            except BlockingIOError: break
            canid=struct.unpack_from('=I',packet)[0]
            if 0x11<=canid<=0x17: self.last_rx[canid]=time.monotonic()
        states=(Joint*7)()
        self.call('get_arm_joint_states',self.handle,states,7)
        fresh=len(self.last_rx)==7 and max(time.monotonic()-v for v in self.last_rx.values())<.25
        return {'q':[float(s.pos) for s in states], 'velocity':[float(s.vel) for s in states],
                'torque':[float(s.torque) for s in states], 'fresh':fresh}

    def send(self,q,scale=1.):
        params=(Mit*7)()
        for i in range(7):
            params[i]=Mit(q[i],0.,KP[i]*scale,KD[i],0.)
        self.call('arm_mit_control',self.handle,params,7)

    def enable(self,q):
        self.send(q)
        self.call('enable_all',self.handle)
        self.enabled=True
        self.send(q)

    def disable(self):
        self.call('disable_all',self.handle)
        self.enabled=False

    def close(self):
        # No implicit motor-disable: that would drop an unsupported arm.
        if self.handle:
            self.call('destroy',self.handle)
            self.handle=C.c_void_p()
        if self.frames is not None:
            self.frames.close()
            self.frames=None


class SimArm:
    def __init__(self,side,root=None):
        self.side=side
        self.q=[0.,-.03 if side=='left' else .03,0.,.03,0.,0.,0.]
        self.command=self.q[:]
        self.enabled=False
        self.last=time.monotonic()
        self.v=[0.]*7

    def read(self):
        now=time.monotonic()
        dt=min(.05,max(.001,now-self.last))
        self.last=now
        for i in range(7):
            delta=max(-.1*dt,min(.1*dt,self.command[i]-self.q[i])) if self.enabled else 0.
            self.q[i]+=delta
            self.v[i]=delta/dt
        return {'q':self.q[:],'velocity':self.v[:],'torque':[0.]*7,'fresh':True}

    def send(self,q,scale=1.): self.command=q[:]
    def enable(self,q): self.command=q[:]; self.enabled=True
    def disable(self): self.enabled=False
    def close(self): pass
