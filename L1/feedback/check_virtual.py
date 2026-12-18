"""Run only inside an isolated network namespace containing two vcan devices."""
import socket
import threading
import json
import subprocess

from readback import FRAME, QUERY, Pose, sample

for name in ("can0", "can1"):
    info = subprocess.check_output(["ip", "-details", "-json", "link", "show", "dev", name])
    assert json.loads(info)[0]["linkinfo"]["info_kind"] == "vcan"
assert set(dict(socket.if_nameindex()).values()) == {"lo", "can0", "can1"}


def run(channel, start, fault=None):
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as device, \
         socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as reader:
        for sock in (device, reader):
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            sock.bind((channel,))
        device.settimeout(1)
        seen = []
        def reply():
            for motor in range(1, 9):
                received = device.recv(72)
                arb, size, flags, data = FRAME.unpack(received)
                assert (arb, size, data[:8]) == (0x7ff, 8, bytes([motor,0,0xcc,0,0,0,0,0]))
                assert flags & 1 and received == QUERY[motor-1]
                seen.append(motor)
                if fault == "missing" and motor == 3:
                    return
                code = 1 if fault == "enabled" and motor == 4 else 0
                payload = bytes([code*16+motor]) + (start+motor*50).to_bytes(2,"big") + bytes.fromhex("8007ff1b1a")
                device.send(FRAME.pack(0x10+motor,8,1,payload))
                if code:
                    return
        peer = threading.Thread(target=reply)
        peer.start()
        try:
            try:
                values = sample(reader)
                assert fault is None
                return values
            except TimeoutError:
                assert fault == "missing"
            except RuntimeError:
                assert fault == "enabled"
        finally:
            peer.join()
            assert seen == list(range(1, {"missing":4,"enabled":5,None:9}[fault]))


values = {"left": run("can0", 32600), "right": run("can1", 33300)}
mapped = Pose().reconstruct(values)
for side in values:
    assert mapped[side]["q"] == values[side][:7]
    assert len(mapped[side]["points"]) == 8
assert mapped["left"]["q"] != mapped["right"]["q"]
run("can1", 32700, "missing")
run("can0", 32700, "enabled")
print("PASS dual readback, fixed query frames, decoded FK, dropped reply, enabled reply")
