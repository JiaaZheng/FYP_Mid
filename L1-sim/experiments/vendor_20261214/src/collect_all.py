from pathlib import Path
import os, subprocess, sys, concurrent.futures as cf
root=Path.cwd()
def worker(i):
    env=dict(os.environ,MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(2+(i%2)),CUDA_VISIBLE_DEVICES=str(2+(i%2)),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (root/'logs'/('collect_'+str(i)+'.log')).open('a') as h:
        code="""import sys,os
sys.path.insert(0,'src')
from capture import collect, TASKS
from pathlib import Path
for slot in range(int(sys.argv[1]),50,6):
    for t in TASKS:collect(Path('training'),t,slot,True)
"""
        subprocess.run([sys.executable,'-u','-c',code,str(i)],env=env,stdout=h,stderr=subprocess.STDOUT,check=True)
with cf.ThreadPoolExecutor(6) as pool:
    list(pool.map(worker,range(6)))
print('CAPTURE FINISHED',flush=True)
