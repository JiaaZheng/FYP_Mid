"""Route real PICO samples only to the L1 MuJoCo session on m11."""
import json, os, select, socket, sys, time
import numpy as np
from l1_sim import ROOT, Session, relative_poses
from recording.flow import Flow
sim=Session()
rec=Flow()
key_socket=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
key_path=rec.work/"keys.sock"
key_path.unlink(missing_ok=True)
key_socket.bind(str(key_path))
os.chmod(key_path,0o600)
key_socket.setblocking(False)
dest=ROOT/'viewer/pico-state.json'
tmp=dest.with_suffix('.tmp')
# Carry the last successful save/delete through an operator-requested idle reload.
if '--resume-idle' in sys.argv and dest.exists():
    previous=json.loads(dest.read_text()).get('collection',{})
    if previous.get('episode')==rec.index and rec.index>0:
        rec.can_delete=previous.get('message','').startswith(('已删除末轮','已保存第'))

counts={'fresh':0,'calibrate':0,'enabled':0,'disabled':0}
inputs={}
last_stamp=None
last_rx=0.
last_write=0.
stamp_published=None
last_event=''
max_move=[0.,0.]
max_single=[0.,0.]
origin=None
# Best effort mirror for the separate G1 simulator. It cannot delay L1.
mirror=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
mirror.setblocking(False)
consumer=str(ROOT/'g1_compare/input.sock')
run_id=time.time_ns()
def pack(poses):
    return [(p.tolist(),r.tolist()) for p,r in poses]
def mirror_frame(frame):
    hands=pack(relative_poses(frame)) if sim.active else []
    sample=dict(run=run_id,stamp=frame['stamp'],inputs=inputs,counts=counts,active=sim.active,
                hands=hands,anchor=pack(sim.reference) if sim.active else [])
    try:
        mirror.sendto(json.dumps(sample).encode(),consumer)
    except (FileNotFoundError,ConnectionRefusedError,BlockingIOError):
        pass

def publish(now,status):
    state=sim.snapshot(now)
    state.update(status=status,wall=time.time(),counts=counts,inputs=inputs,excursion_mm=max_single,latest_action=last_event)
    state["stamp"]=last_stamp
    state["input_health"]=health
    state["collection"]=rec.status()
    anchor=sim.reference_q[1][1] if hasattr(sim,"reference_q") else sim.arm_home[sim.indices[1][1]]
    state["shoulder_roll_delta"]=float(np.rad2deg(sim.data.qpos[sim.indices[1][1]]-anchor))
    tmp.write_text(json.dumps(state,ensure_ascii=False))
    os.replace(tmp,dest)
# Device timestamps drive IK and episode data. Arrival time only monitors transport.
arrival_timeout=.75
sample_timeout=.25
interrupted=False
health={'source_gaps':0,'arrival_timeouts':0,'max_source_ms':0.,'max_arrival_ms':0.}
def interrupt(reason):
    global interrupted,last_event
    if interrupted: return
    if reason.startswith("输入超时"): health["arrival_timeouts"]+=1
    if sim.active: counts['disabled']+=1
    rec.lost()
    sim.hold(reason)
    sim.last_stamp=None
    sim.last_fresh=None
    interrupted=True
    last_event=reason

buf=b''
try:
    while True:
        ready,_,_=select.select([sys.stdin,key_socket],[],[],.06)
        now=time.monotonic()
        if key_socket in ready:
            key=key_socket.recv(8).decode()
            if now-last_rx<=sample_timeout or rec.file or key=="d": rec.key(key)
        if sys.stdin in ready:
            packet=os.read(0,65536)
            if not packet: break
            buf+=packet
            lines=buf.split(b'\n');buf=lines.pop()
            frames=[json.loads(line[11:]) for line in lines if line.startswith(b'PICO_FRAME ')]
            received=now
            if last_rx and received-last_rx>arrival_timeout and frames:
                interrupt('输入超时，等待重新启用')
                # A delayed batch may contain an old gesture. Re-arm on live input.
                frames=frames[-1:]
            for f in frames:
                # Preserve discrete press/release events even when SSH batches reads.
                stamp=f['stamp']
                inputs={k:f[k] for k in ('menu','right_grip','left_grip','left_trigger','right_trigger')}
                if stamp>0 and stamp!=last_stamp:
                    if last_rx:
                        health['max_arrival_ms']=max(health['max_arrival_ms'],round(1000*(received-last_rx),1))
                        health['max_source_ms']=max(health['max_source_ms'],round((stamp-last_stamp)/1e6,1))
                    if last_stamp is not None and not 0<stamp-last_stamp<=sample_timeout*1e9:
                        health['source_gaps']+=1
                        interrupt('PICO 采样中断，等待重新启用')
                    interrupted=False
                    last_rx=received
                    sample_time=stamp/1e9
                    counts['fresh']+=1
                    last_stamp=stamp
                    f['tracked']=True  # Session also checks every pose/quaternion; SDK has no per-controller tracking flag here.
                    old_active=sim.active
                    can_edge=sim.armed
                    before=rec.observation(sim)
                    rec.prepare(sim,f,sample_time)
                    sim.step(f,sample_time,stamp)
                    rec.updated(sim,old_active,sample_time,stamp,before)
                    if can_edge and f['menu'] and min(f['left_grip'],f['left_trigger'])>.98 and sim.event.startswith('已重新校准'):
                        counts['calibrate']+=1
                        last_event=sim.event
                    if sim.active!=old_active:
                        key='enabled' if sim.active else 'disabled'
                        counts[key]+=1
                        last_event=sim.event
                        if sim.active: origin=[p.copy() for p,_ in sim.actual()]
                    if sim.active and origin is not None:
                        for k,(p,_) in enumerate(sim.actual()):
                            max_single[k]=max(max_single[k],round(1000*float(np.linalg.norm(p-origin[k])),1))
                    mirror_frame(f)
            now=received
        age=now-last_rx
        fresh=age<=sample_timeout
        if last_rx and age>arrival_timeout:
            interrupt('输入超时，等待重新启用')
        if (fresh and stamp_published!=last_stamp) or now-last_write>=.25:
            status='接收中' if fresh else ('等待 PICO 发送' if not last_rx or interrupted else '等待下一帧')
            publish(now,status)
            last_write=now
            stamp_published=last_stamp
finally:
    rec.close()
    sim.hold('本轮输入已结束')
    publish(time.monotonic(),'本轮输入已结束')
