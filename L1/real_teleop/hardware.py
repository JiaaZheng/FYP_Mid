"""L1 SDK adapter. Finger positions in datasets are single-finger travel in metres."""
import ctypes as C
import math
import socket
import struct
import time

from driver import CAN, EFFORT, Joint, Mit, SimArm
from paired_can import VerifiedArm

TRAVEL = .044
MOTOR_OPEN = -1.0472


class SimHand(SimArm):
    def __init__(self, side, root):
        super().__init__(side, root)
        self.finger = self.finger_target = TRAVEL / 2

    def read(self):
        sample = super().read()
        sample.update(finger=self.finger, grip_status=int(self.enabled),
                      motor_status=[int(self.enabled)] * 7, read_ns=time.monotonic_ns())
        return sample

    def send(self, q, scale=1.):
        super().send(q, scale)
        self.finger = self.finger_target


class RealHand(VerifiedArm):
    def __init__(self, side, root):
        super().__init__(side, root)
        self.grip_socket = None
        self.finger_target = None
        self.last_packet = None
        self.sample = None
        self.last_sent = None
        self.last_finger = None
        try:
            for name, args in {
                'init_gripper_motor': [C.c_int, C.c_uint32, C.c_uint32],
                'get_gripper_state': [C.POINTER(Joint)],
                'gripper_mit_control': [C.POINTER(Mit)],
            }.items():
                fn = getattr(self.sdk, 'xarm_sdk_' + name)
                fn.argtypes, fn.restype = [C.c_void_p, *args], C.c_int
            self.grip_socket = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            self.grip_socket.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            self.grip_socket.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack('=II', 0x18, 0xC00007FF))
            self.grip_socket.bind((CAN[side],))
            self.grip_socket.setblocking(False)
            self.call('init_gripper_motor', self.handle, 0, 8, 0x18)
            self.call('set_callback_mode_state_all', self.handle)
        except BaseException:
            self.close()
            raise

    def read(self):
        self.sample = None
        sample = super().read()
        while True:
            try:
                packet = self.grip_socket.recv(72)
            except BlockingIOError:
                break
            if len(packet) == 72 and packet[4] == 8 and packet[8] & 15 == 8:
                self.last_packet = (time.monotonic(), packet[8] >> 4,
                                    int.from_bytes(packet[9:11], 'big') * 25 / 65535 - 12.5)
        grip = Joint()
        self.call('get_gripper_state', self.handle, C.byref(grip))
        measured = grip.pos * TRAVEL / MOTOR_OPEN
        # Permit encoder quantization at either physical endpoint.
        valid = (self.last_packet and time.monotonic() - self.last_packet[0] < .25
                 and abs(grip.pos - self.last_packet[2]) < .025 and -.0002 <= measured <= TRAVEL + .0002
                 and math.isfinite(grip.vel) and math.isfinite(grip.torque))
        sample.update(finger=measured, grip_status=self.last_packet[1] if self.last_packet else None,
                      fresh=bool(sample['fresh'] and valid), read_ns=time.monotonic_ns())
        self.sample = sample
        return sample

    def enable(self, q):
        self.finger_target = self.sample['finger']
        self.last_sent, self.last_finger = list(q), self.finger_target
        super().enable(q)

    def send(self, q, scale=1.):
        s = self.sample or {}
        moving = self.last_sent is not None and (q != self.last_sent or self.finger_target != self.last_finger)
        if moving and not (s.get('fresh') and s['motor_status'] == [1]*7 and s['grip_status'] == 1
                           and max(map(abs, s['velocity'])) <= .35
                           and all(abs(t) <= .9*lim for t, lim in zip(s['torque'], EFFORT))
                           and max(abs(a-b) for a,b in zip(q,s['q'])) <= .15):
            # The inherited controller may retry send() on a latched fault.
            super().send(self.last_sent)
            raise RuntimeError('反馈异常，保留最后已下发目标')
        super().send(q, scale)
        self.last_sent = list(q)
        rad = min(TRAVEL,max(0.,self.finger_target)) * MOTOR_OPEN / TRAVEL
        self.call('gripper_mit_control', self.handle, C.byref(Mit(rad, 0., 5.*scale, .1, 0.)))
        self.last_finger = self.finger_target

    def close(self):
        if getattr(self, 'grip_socket', None) is not None:
            self.grip_socket.close()
        super().close()
