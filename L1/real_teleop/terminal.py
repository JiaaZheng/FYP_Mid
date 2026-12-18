"""Deploy/reattach the L1 tmux display without restarting the boot controller."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time

TMUX = str(Path(__file__).with_name('tmux-l1').resolve())
SESSION = 'l1_data_collection'
SOCKET = Path('/run/user')/str(os.getuid())/'l1-vendor-session/l1-pico-real.sock'
PHASE = {'idle':'未接管', 'connected':'反馈连接', 'acquired':'原位保持', 'holding':'初始位保持',
         'rising':'前往初始位', 'paused':'目标冻结', 'parking':'返回撤力位', 'parked':'撤力位保持', 'releasing':'撤力中'}


@contextmanager
def client():
    with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as s:
        s.bind(str(Path(tmp)/'client'))
        s.settimeout(1.)
        yield s


def request(sock, endpoint, action='status'):
    sock.sendto(action.encode(),str(endpoint))
    state = json.loads(sock.recv(16384))
    if 'error' in state:
        raise RuntimeError(state['error'])
    return state


def display(group, s):
    if group == 'control':
        axes = []
        for side,arm in s['arms'].items():
            q = arm['q']
            axes.append(f"{side} J4 {q[3]:.3f} rad" if q else f"{side} 等待反馈")
            if arm['fault']:
                axes.append(arm['fault'])
        if s['phase']=='connected' and all(a['fresh'] and a['motor_status']==[0]*7 and a['grip_status']==0
                                            for a in s['arms'].values()):
            axes.append('两侧驱动反馈均已失能')
        return PHASE.get(s['phase'],s['phase'])+' | '+'  '.join(axes)+' | '+s['note']
    if group == 'data':
        return f"{s['collection']} | 已保存 {s['episodes']} 轮 | {s['frames']} 帧"
    # The vendor supervisor samples hardware before it reads headset frames.
    # While that sample is blocked, its cached PICO flag can be stale in either direction.
    if s['phase'] == 'vendor_wait':
        return '硬件检查未通过 | '+s['note']+' | PICO 状态暂未核实 | 跟随关闭'
    return ' | '.join(('PICO 在线' if s['pico'] else '等待 PICO 输入',
                       '已校准' if s['calibrated'] else '未校准',
                       '跟随中' if s['follow'] else '跟随关闭'))


def monitor(group, endpoint):
    print({'control':'CONTROL · 双臂控制','data':'DATA · 右 A 提议开始/保存，再用跟随组合键确认',
           'teleop':'TELEOP · 腰间校准：左菜单＋左扳机＋左握把；跟随：左菜单＋右握把'}[group],flush=True)
    last = None
    with client() as sock:
        while True:
            try:
                line = display(group,request(sock,endpoint))
            except (OSError,ValueError,RuntimeError) as exc:
                line = '等待控制服务：'+str(exc)
            if line != last:
                print(time.strftime('%H:%M:%S'),line,flush=True)
                last = line
            time.sleep(1 if group=='data' else .5)


def launch(endpoint, check=False, mode='open-session'):
    if endpoint == SOCKET and not Path('/run/l1-vendor-boot/ready').is_file():
        raise RuntimeError('等待厂商开机初始化完成；首次安装后须在下一次正常开机使用')
    if endpoint == SOCKET and not check:
        subprocess.run(['systemctl','--user','start','l1-vendor-session.service'], check=True)
        deadline = time.monotonic()+12.
        while not endpoint.exists() and time.monotonic()<deadline:
            time.sleep(.1)
    with client() as sock:
        state = request(sock,endpoint)
        expected = ('vendor-headset',) if endpoint == SOCKET else ('vendor-headset', 'headset')
        if state.get('operator') not in expected:
            raise RuntimeError('此入口需要连接厂商保持姿态的数采服务')
        if check:
            for group in ('control','data','teleop'):
                print(display(group,state))
            return
        def tmux(*args, check=True):
            return subprocess.run([TMUX,*args],capture_output=True,text=True,check=check)
        runtime = Path(os.environ.get('XDG_RUNTIME_DIR','/run/user/'+str(os.getuid())))
        with (runtime/'l1-terminal.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if tmux('has-session','-t','='+SESSION,check=False).returncode:
                def pane(group):
                    return shlex.join([sys.executable,str(Path(__file__).resolve()),'--monitor',group,'--socket',str(endpoint)])
                first = tmux('new-session','-d','-P','-F','#{pane_id}','-x','120','-y','36',
                             '-s',SESSION,'-n','control_data_teleop',pane('control')).stdout.strip()
                try:
                    second = tmux('split-window','-d','-h','-P','-F','#{pane_id}','-t',first,pane('data')).stdout.strip()
                    tmux('split-window','-d','-v','-t',second,pane('teleop'))
                    tmux('select-pane','-t',first)
                except Exception:
                    tmux('kill-session','-t','='+SESSION,check=False)
                    raise
            request(sock,endpoint,mode if state['operator']=='vendor-headset' else 'open-session')
    if sys.stdin.isatty() and sys.stdout.isatty():
        os.execl(TMUX,TMUX,'switch-client' if os.getenv('TMUX') else 'attach-session','-t','='+SESSION)
    print('数采终端已准备；在交互终端重新执行启动命令即可接入。')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--data_collection',action='store_true')
    mode.add_argument('--arms-only',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--monitor',choices=['control','data','teleop'])
    ap.add_argument('--socket',type=Path,default=SOCKET)
    args=ap.parse_args()
    try:
        if args.monitor:
            monitor(args.monitor,args.socket)
        else:
            action = 'open-arms-only' if args.arms_only else 'open-collection' if args.data_collection else 'open-session'
            launch(args.socket,args.check,action)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit('数采终端未就绪，请核对本次开机服务：'+str(exc))
