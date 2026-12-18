"""Poll only the vendor's read-state opcode. No command socket or web input."""
import json
import os
from pathlib import Path
import signal
import socket
import struct
import time
from contextlib import ExitStack

import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
SIDES = (("left", "can0"), ("right", "can1"))
# Identical to xarm_sdk_refresh_all with seven joints and one gripper registered.
QUERY = tuple(struct.pack("=IBB2x64s", 0x7FF, 8, 5, bytes((motor, 0, 0xCC)))
              for motor in range(1, 9))
FRAME = struct.Struct("=IBB2x64s")


def sample(bus):
    # A late reply from the preceding cycle cannot fill a missing sample.
    bus.setblocking(False)
    while True:
        try:
            bus.recv(72)
        except BlockingIOError:
            break
    result = []
    for motor, query in enumerate(QUERY, start=1):
        bus.send(query)
        deadline = time.monotonic() + 0.030
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"电机 {motor} 反馈超时")
            bus.settimeout(left)
            frame = bus.recv(72)
            if len(frame) != FRAME.size:
                continue
            arb_id, size, _, payload = FRAME.unpack(frame)
            if arb_id != 0x10 + motor or size != 8 or payload[0] & 15 != motor:
                continue
            status = payload[0] >> 4
            if status:
                raise RuntimeError(f"电机 {motor} 状态码 {status}，结束只读会话")
            result.append(int.from_bytes(payload[1:3], "big") * 25 / 65535 - 12.5)
            break
    return result


class Pose:
    def __init__(self):
        self.model = mj.MjModel.from_xml_path(str(ROOT / "models/l1_kinematic.xml"))
        self.data = mj.MjData(self.model)

    def reconstruct(self, readings):
        result = {}
        for side, angles in readings.items():
            ids = [self.model.joint(f"xarm_{side}_joint{i}").id for i in range(1, 8)]
            limits = []
            for joint, angle in zip(ids, angles[:7], strict=True):
                self.data.qpos[self.model.jnt_qposadr[joint]] = angle
                low, high = self.model.jnt_range[joint]
                limits.append(bool(low <= angle <= high))
            opening = angles[7] * .044 / -1.0472
            for finger in (1, 2):
                joint = self.model.joint(f"{side}_finger_q{finger}")
                self.data.qpos[joint.qposadr[0]] = opening
            result[side] = dict(q=angles[:7], within_model=limits, gripper_rad=angles[7],
                                finger_mm=opening*1000, fingers_within_model=0 <= opening <= .044)
        mj.mj_forward(self.model, self.data)
        for side, row in result.items():
            row["points"] = [self.data.xanchor[self.model.joint(f"xarm_{side}_joint{i}").id].tolist()
                             for i in range(1, 8)]
            row["points"].append(self.data.body(f"{side}_tcp").xpos.tolist())
        return result


def publish(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def main():
    path = ROOT / "viewer/feedback.json"
    state = {"status": "starting", "wall": time.time(), "seq": 0}
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    publish(path, state)
    try:
        pose = Pose()
        with ExitStack() as stack:
            buses = {}
            for side, name in SIDES:
                bus = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
                bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
                filters = b"".join(struct.pack("=II", i, 0xC00007FF) for i in range(0x11, 0x19))
                bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
                bus.bind((name,))
                buses[side] = bus
            while not stopping:
                start = time.monotonic()
                readings = {}
                for side, bus in buses.items():
                    try:
                        readings[side] = sample(bus)
                    except (RuntimeError, OSError) as exc:
                        raise RuntimeError(f"{side}: {exc}") from exc
                state = dict(status="live", wall=time.time(), seq=state["seq"]+1,
                             sweep_ms=round((time.monotonic()-start)*1000, 2),
                             sides=pose.reconstruct(readings))
                publish(path, state)
                time.sleep(max(0, .125 - (time.monotonic()-start)))
    except Exception as exc:
        state.update(status="error", message=str(exc))
        raise
    finally:
        if state["status"] != "error":
            state["status"] = "stopped"
        publish(path, state)


if __name__ == "__main__":
    main()
