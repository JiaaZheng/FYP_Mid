"""Read the factory's existing MIT targets and replies. Linux SocketCAN, receive only."""
import socket
import struct
import time

from hardware import TRAVEL

# SO_TIMESTAMPNS (Linux x86_64) supplies the kernel arrival time of each frame.
TIMESTAMPNS = 35


class BusFeedback:
    def __init__(self, name, scales, gripper_open, gripper_close):
        self.scales = scales
        self.open, self.closed = gripper_open, gripper_close
        self.targets, self.measured = {}, {}
        self.grip_seen = False
        self.bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            self.bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            self.bus.setsockopt(socket.SOL_SOCKET, TIMESTAMPNS, 1)
            ids = (*range(1,9), *range(0x11,0x19))
            self.bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                                b''.join(struct.pack('=II', i, 0xC00007FF) for i in ids))
            self.bus.bind((name,))
            self.bus.setblocking(False)
            self.drained_ns = time.monotonic_ns()
        except BaseException:
            self.bus.close()
            raise

    def ingest(self, packet, stamp):
        arb_id, size = struct.unpack_from('=IB',packet)
        if size != 8:
            return
        data = packet[8:16]
        if 1 <= arb_id <= 8:
            if data[:7] == b'\xff'*7:
                self.targets.pop(arb_id, None)
                return
            position = int.from_bytes(data[:2],'big') * 25 / 65535 - 12.5
            self.targets[arb_id] = (position, stamp)
            if arb_id == 8:
                self.grip_seen = True
        elif 0x11 <= arb_id <= 0x18 and data[0]&15 == arb_id-0x10:
            motor = arb_id-0x10
            vmax, tmax = self.scales[motor-1]
            q = int.from_bytes(data[1:3], 'big')*25/65535 - 12.5
            v = ((data[3]<<4 | data[4]>>4)*2/4095-1)*vmax
            torque = (((data[4]&15)<<8 | data[5])*2/4095-1)*tmax
            self.measured[motor] = (q, v, torque, data[0]>>4, stamp)

    def sample(self):
        offset = time.time_ns() - time.monotonic_ns()
        batch_start = time.monotonic_ns()
        for _ in range(2048):
            try:
                packet, ancillary, _, _ = self.bus.recvmsg(72, socket.CMSG_SPACE(16))
            except BlockingIOError:
                self.drained_ns = batch_start
                break
            # Locally echoed transmit frames on some adapters lack SCM_TIMESTAMPNS.
            # The previous drain is a lower bound on arrival, including after a stall.
            stamp = self.drained_ns
            for level, kind, value in ancillary:
                if level == socket.SOL_SOCKET and kind == TIMESTAMPNS:
                    sec, nsec = struct.unpack('@ll',value)
                    kernel_stamp = sec*1_000_000_000+nsec-offset
                    if kernel_stamp > 0:
                        stamp = kernel_stamp
                    break
            self.ingest(packet, stamp)
        else:
            raise RuntimeError('厂商 CAN 反馈积压')
        required = range(1, 9 if self.grip_seen else 8)
        if len(self.measured) != 8 or any(i not in self.targets for i in required):
            raise ValueError(f'{self.bus.getsockname()[0]} 等待厂商反馈 {len(self.measured)}/8、目标 {len(self.targets)}/8')
        now = time.monotonic_ns()
        states = [self.measured[i] for i in range(1,9)]
        goals = [self.targets[i] for i in required]
        if any(not 0 <= now-row[-1] <= 250_000_000 for row in (*states,*goals)):
            raise ValueError('厂商保持目标或反馈超时')
        def opening(rad):
            return (rad-self.closed)*TRAVEL/(self.open-self.closed)
        return dict(q=[r[0] for r in states[:7]], velocity=[r[1] for r in states[:7]],
                    torque=[r[2] for r in states[:7]], motor_status=[r[3] for r in states[:7]],
                    finger=opening(states[7][0]), grip_status=states[7][3], grip_velocity=states[7][1],
                    applied=[r[0] for r in goals[:7]],
                    applied_finger=opening(goals[7][0]) if self.grip_seen else None,
                    q_sample_ns=[r[-1] for r in states[:7]], applied_sample_ns=[r[-1] for r in goals[:7]],
                    fresh=True, read_ns=max(r[-1] for r in states), command_ns=max(r[-1] for r in goals))
