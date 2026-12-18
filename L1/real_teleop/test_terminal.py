"""Exercise the deployed terminal entrypoint with an isolated tmux server and simulated supervisor."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from paths import HERE
from terminal import SESSION, TMUX, client, request

fixture = """from paths import HERE
from paired_can import serve
from headset import Headset
from ready_pose import sim_home
from pathlib import Path
import sys
root=Path(sys.argv[1])
serve(True,lambda m,sim:Headset(m,sim,root/'data',{s:sim_home(s) for s in ('left','right')},reader=False),root/'robot')
"""
with tempfile.TemporaryDirectory() as tmp:
    env=dict(os.environ,TMUX_TMPDIR=tmp,XDG_RUNTIME_DIR=tmp)
    env.pop('TMUX',None)
    endpoint=Path(tmp)/'robot.sim'
    proc=subprocess.Popen([sys.executable,'-c',fixture,tmp],cwd=HERE,env=env)
    try:
        for _ in range(150):
            if endpoint.exists(): break
            if proc.poll() is not None: raise RuntimeError('fixture exited')
            time.sleep(.04)
        for _ in range(2):
            subprocess.run([str(HERE/'start'),'--data_collection','--socket',str(endpoint)],
                           check=True,env=env,stdin=subprocess.DEVNULL)
        time.sleep(1.2)
        panes=subprocess.check_output([TMUX,'list-panes','-t',SESSION,'-F','#{pane_id}'],env=env,text=True).splitlines()
        assert len(panes)==3
        for pane,heading in zip(panes,['CONTROL','DATA','TELEOP']):
            output=subprocess.check_output([TMUX,'capture-pane','-p','-t',pane],env=env,text=True)
            assert heading in output and '等待控制服务' not in output,output
        with client() as sock:
            state=request(sock,endpoint)
            assert state['session_open'] and not state['follow'] and not state['recording']
        print('PASS launcher, three live panes, reattach and single supervisor')
    finally:
        subprocess.run([TMUX,'kill-server'],env=env,capture_output=True)
        proc.terminate()
        proc.wait(timeout=5)
