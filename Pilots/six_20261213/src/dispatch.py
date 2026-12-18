"""Run the contiguous stages in a dedicated experiment root on m11. No external job control."""
import argparse,concurrent.futures as cf,os,shutil,subprocess,sys,fcntl,json,time
from pathlib import Path
from dataset import L1,ROOT,PROMPTS,write,read
HERE=Path(__file__).resolve().parent
LOG=ROOT/'logs'
STAGES=['capture','index','prefix','single','multi','primary','pick','factors','summarize']
TASKS=[*PROMPTS]
def invoke(label,args,dev=None):
    env=dict(os.environ,L1_ROOT=str(L1),SIX_ROOT=str(ROOT),HF_HUB_OFFLINE='1',MUJOCO_GL='egl',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    if dev is not None:
        env.update(CUDA_VISIBLE_DEVICES=str(dev),MUJOCO_EGL_DEVICE_ID=str(dev))
    with (LOG/(label+'.log')).open('a',buffering=1) as log:
        print('Starting',label,'gpu',dev,flush=True)
        print(time.time(),label,dev,args,file=log)
        subprocess.run([sys.executable,str(HERE/args[0]),*map(str,args[1:])],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Finished',label,flush=True)
def parallel(jobs,gpus):
    def worker(gpu,jobs):
        for label,args in jobs:invoke(label,args,gpu)
    with cf.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        fs=[pool.submit(worker,g,jobs[i::len(gpus)]) for i,g in enumerate(gpus)]
        for f in cf.as_completed(fs):f.result()
def balanced_eval(devs,extra=False):
    groups=['multi',*TASKS]
    if extra:groups+=['base','tuned']
    queues=[[] for _ in devs]
    cost=[0 for _ in devs]
    for t in groups:
        parts=2 if t in ('multi','base','tuned') and len(devs)>1 else 1
        for rank in range(parts):
            where=min(range(len(devs)),key=lambda x:cost[x])
            label=('factor_' if extra else 'main_')+t+'_'+str(rank)
            args=['rollouts.py',t,'--rank',rank,'--workers',parts]+(['--extra'] if extra else [])
            cost[where]+=(40/parts if t in ('base','tuned','multi') else 8)+2
            queues[where].append((label,args))
    def worker(gpu,jobs):
        for label,args in jobs:invoke(label,args,gpu)
    with cf.ThreadPoolExecutor(max_workers=len(devs)) as pool:
        futures=[pool.submit(worker,d,q) for d,q in zip(devs,queues)]
        for future in cf.as_completed(futures):future.result()
def train(group):
    return ('train_'+group,['finetune.py','fit','--name',group])
def go(opts):
    devs=opts.gpus
    baseline=opts.baseline.resolve()
    mainruns=[*TASKS,'multi']
    start=STAGES.index(opts.start)
    stop=STAGES.index(opts.through)
    if stop<start:raise ValueError('Stages out of order')
    if 'prefix' in STAGES[start:stop+1] and not (ROOT/'prefix').exists():
        est=int(245*8/int(os.environ.get('L1_STRIDE','8')))+36
        free=shutil.disk_usage(ROOT).free/2**30
        if free<est:raise OSError(f'Free space {free:.1f} GiB, expected {est} GiB including headroom. Choose larger volume or a larger cache stride.')
    for stage in STAGES[start:stop+1]:
        print('STAGE',stage,flush=True)
        if stage=='capture':
            jobs=[('capture_'+t,['capture.py','--task',t,'--root',ROOT/'training','--compress']) for t in TASKS]
            parallel(jobs,devs)
        elif stage=='index':
            invoke('audit_train',['verify_train.py','--root',ROOT/'training','--out',ROOT/'audit'])
            invoke('dataset',['dataset.py'])
        elif stage=='prefix':
            parallel([(f'prefix_{i}',['finetune.py','prefix','--rank',i,'--workers',len(devs)]) for i in range(len(devs))],devs)
        elif stage=='single':
            parallel([train(t) for t in TASKS],devs)
        elif stage=='multi':
            parallel([train('multi')],devs)
            invoke('verify_fits',['finetune.py','verify'])
        elif stage=='primary':
            balanced_eval(devs)
            invoke('comparison',['comparison.py','--baseline',baseline/'matched','--current',ROOT/'results','--out',ROOT/'comparison','--physics'])
        elif stage=='pick':
            parallel([('pick_'+t,['pnp_eval.py',t]) for t in ['base','multi']],devs)
        elif stage=='factors':
            balanced_eval(devs,extra=True)
        elif stage=='summarize':
            invoke('additional',['additional.py','--baseline',baseline])
        write(LOG/(stage+'.json'),dict(finished=time.time(),command=sys.argv))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpus',type=int,nargs='+',required=True)
    p.add_argument('--start',choices=STAGES,default='capture')
    p.add_argument('--through',choices=STAGES,default='summarize')
    p.add_argument('--baseline',type=Path,default=ROOT/'archived')
    opts=p.parse_args()
    if len(set(opts.gpus))!=len(opts.gpus) or min(opts.gpus)<0:raise ValueError('GPU list')
    if ROOT.resolve()==(L1/'experiments/pnp50_v1').resolve():raise ValueError('Select a separate root')
    LOG.mkdir(parents=True,exist_ok=True)
    with (LOG/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        go(opts)
