"""Exercise delivery jitter, a true outage, re-arming, and aligned segment export."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from l1_sim import ROOT,synthetic

def run():
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)/'L1'
        (root/'viewer').mkdir(parents=True)
        (root/'recording').mkdir()
        for name in ('models','.venv','viewer/model.json','recording/.venv'):
            (root/name).symlink_to(ROOT/name)
        for name in ('live_pico.py','l1_sim.py','recording/flow.py','recording/export.py','recording/camera.py','recording/verify.py'):
            shutil.copy(ROOT/name,root/name)
        (root.parent/'cus_gr00t_wbc').symlink_to(ROOT.parent/'cus_gr00t_wbc')
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
        bridge=subprocess.Popen([root/'.venv/bin/python','-u','live_pico.py'],cwd=root,stdin=subprocess.PIPE,env=env)
        stamp=1_000_000_000
        def send(n=1,delay=.04,**buttons):
            nonlocal stamp
            for _ in range(n):
                stamp+=40_000_000
                frame=synthetic(stamp=stamp,**buttons)
                bridge.stdin.write(('PICO_FRAME '+json.dumps(frame)+'\n').encode())
                bridge.stdin.flush()
                time.sleep(delay)
        def state():return json.loads((root/'viewer/pico-state.json').read_text())
        def key(k):
            with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
                sock.sendto(k.encode(),str(root/'datasets/.capture/keys.sock'))
        try:
            send(14)
            send(menu=True,right_grip=1.);send(2)
            key('c');send(5)
            assert state()['active'][0] and state()['collection']['recording']
            time.sleep(.38)
            send(10,delay=0);send(3)
            assert state()['active'][0] and state()['collection']['recording']
            time.sleep(1.12)
            d=state()
            assert d['collection']['paused'] and not d['active'][0] and d['collection']['episode']==0,d
            before=d['collection']['samples']
            stamp+=1_000_000_000
            send(8)
            assert state()['collection']['samples']==before
            send(menu=True,right_grip=1.);send(4)
            assert state()['collection']['recording'] and state()['collection']['episode']==0
            # Headset timestamp rollback, with no network timeout.
            stamp=120_000_000
            send(4)
            assert state()['collection']['paused'] and not state()['active'][0]
            send(menu=True,right_grip=1.);send(5)
            key('c')
            until=time.monotonic()+60
            while state()['collection']['episode']==0 and time.monotonic()<until:
                send(2)
                assert '失败' not in state()['collection']['message'],state()
            dest=root/'datasets/l1_sim'
            info=json.loads((dest/'meta/info.json').read_text())
            breaks=info['l1_resume_frames']['0']
            assert info['total_episodes']==1 and info['discarded_episode_indices']==[]
            assert 0<breaks[0]<breaks[1]<info['total_frames']<50
            subprocess.run([root/'recording/.venv/bin/python','recording/verify.py',dest],cwd=root,env=env,check=True)
            print('resume frames',breaks,'total',info['total_frames'],'health',state()['input_health'])
        finally:
            bridge.stdin.close()
            bridge.wait(timeout=10)

if __name__=='__main__': run()
