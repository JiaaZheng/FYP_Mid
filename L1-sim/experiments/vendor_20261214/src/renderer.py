#!/usr/bin/env python3
"""Render recorded L1 policy trials. No inference or new robot commands.

  python renderer.py src results/raw movies                       # 5 comparisons + shared-policy reel
  python renderer.py src results/raw movies --tasks drawer        # one comparison only
  python renderer.py src results/raw movies --reel-only           # shared-policy reel only
  python renderer.py src training movies --training               # five scripted demo videos
  python renderer.py src training movies --training --preview     # quick vendor camera inspection
  python renderer.py src results/raw movies --reel-only --tasks lift
On m11 use MUJOCO_GL=egl and MUJOCO_EGL_DEVICE_ID=<assigned device>.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')
import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DARK = '#102B34'
WHITE = '#F5F8F6'
MUTED = '#C2D7D8'
ACCENT = '#84E0D1'
PASS = '#94E5BC'
FAIL = '#FFB28D'
SIZE = (1280,720)
HZ = 15
VENDOR = '75ad9f5943691086ef92f5b70d07fe11899a8f9feec46e8d441dcd69b3934435'
# Camera placement is deterministic and fixed across actors, seeds and conditions.
# A common world origin retains target offsets in the paired videos.
DETAILS = {
    'button': ('Press the button', 'Depth', 'Press ≥ 8 mm and let the button reset.', 0, .341,-.270,.422,.270,153,-24),
    'drawer': ('Open the drawer', 'Opening', 'Grip with both fingers, pull ≥ 45 mm and let go.', 0, .305,-.271,.423,.380,138,-40),
    'lever': ('Turn the lever', 'Angle', 'Leave the lever at ≥ 48° after release.', 0, .355,-.254,.409,.300,132,-28),
    'push': ('Push the puck', 'Travel', 'Slide ≥ 50 mm and stop inside the lane.', 2, .340,-.243,.407,.322,199,-35),
    'lift': ('Lift the block', 'Lift', 'Lift ≥ 50 mm and hold for the final second.', 3, .340,-.267,.445,.332,158,-24),
}
# world view on left, contact view on right
WIDE = (.171,-.077,.505,1.26,147,-24)

def fail_unless(condition,message):
    if not condition:
        raise ValueError(message)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def get(path):
    return json.loads(Path(path).read_text())

def save(path,d):
    p=path.with_suffix('.partial')
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    p.replace(path)

@lru_cache(None)
def font(n,bold):
    names=['/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',
           '/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf']
    return ImageFont.truetype(next(q for q in names if Path(q).exists()),n)

def label(draw,x,y,t,n=21,color=WHITE,b=True,limit=620,right=False):
    for actual in range(n,15,-1):
        f=font(actual,b)
        if draw.textlength(t,font=f)<=limit:
            break
    else:
        raise ValueError(f'Text wider than {limit}: {t}')
    box=draw.textbbox((x,y),t,font=f,anchor='rt' if right else 'lt')
    fail_unless(box[0]>=0 and box[1]>=0 and box[2]<=SIZE[0] and box[3]<=SIZE[1],(t,box))
    draw.text((x,y),t,font=f,fill=color,anchor='rt' if right else 'lt')

def camera(params):
    c=mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.lookat[:]=params[:3]
    c.distance,c.azimuth,c.elevation=params[3:]
    return c

def meta_path(task,domain,seed,actor):
    return args.raw/f'{task}_{domain}_{seed}_{actor}.json'

def read(task,domain,seed,actor):
    if actor=='demo':
        folder=args.raw/task/f'{args.slot:02d}'
        source=folder/'manifest.json'
        m=get(source)
        fail_unless(m['split']=='train' and m['task']==suite.PROMPTS[task] and m['slot']==args.slot,source.name)
        if not args.fixture:fail_unless(m['vendor_sha256']==VENDOR,'Wrong robot in demonstration')
        seed=m['layout']['seed']
        rec=dict(**m['layout'],**m['result'],frames=m['frames'],fps=m['fps'],actor='demo',prompt=m['task'])
        npz=folder/'trajectory.npz'
    else:
        source=meta_path(task,domain,seed,actor)
        rec=get(source)
        if not args.fixture:fail_unless(rec['robot_xml_sha256']==VENDOR,'Wrong robot in rollout')
        npz=source.with_suffix('.npz')
        fail_unless(rec['trace']==npz.name and rec['actor']==actor,source.name)
        fail_unless(len(rec['weight_sha256'])==64 and rec.get('model_group',actor)==(task if actor=='single' else actor),source.name)
        fail_unless(rec['prompt']==suite.PROMPTS[task] and rec['replan']==20,source.name)
        fail_unless(len(rec['query_noise_seeds'])==15,source.name)
        fail_unless(len(rec['observation_sha256'])==15,source.name)
    spec=suite.layout(task,domain,int(seed))
    for k,v in spec.items():
        if isinstance(v,(list,int,float)):
            np.testing.assert_allclose(rec[k],v,rtol=0,atol=1e-12)
        else:
            fail_unless(rec[k]==v,(source.name,k))
    fail_unless(rec['fps']==suite.FPS==30 and rec['frames']==suite.FRAMES==300, 'Unexpected timing')
    with np.load(npz,allow_pickle=False) as f:
        a={k:f[k] for k in ['qpos','qvel','state','action','metrics']}
        if actor=='demo':
            # Demonstrations save pre-action state; policy trials save post-action qpos.
            for k in ('qpos','qvel'):
                a[k]=np.vstack((a[k][1:],f['terminal_'+k]))
    fail_unless(a['state'].shape==a['action'].shape==(300,16) and a['metrics'].shape==(300,7),source.name)
    fail_unless(all(np.isfinite(x).all() for x in a.values()),source.name)
    fail_unless(bool(a['metrics'][-1,6]>=(30 if task=='lift' else 15))==rec['success'],source.name)
    summary=dict(stem=f'{task}_{domain}_{seed}_{actor}',actor=actor,domain=domain,task=task,
                 seed=int(seed),policy=rec.get('policy','scripted demo'),weight_sha256=rec.get('weight_sha256'),
                 success=bool(rec['success']),solver_flagged=bool(rec.get('solver_flagged',False)),
                 json_sha256=sha(source),trace_sha256=sha(npz),prompt=rec['prompt'],
                 geometry='Post-action qpos and qvel, followed by mj_forward. No reintegration.')
    return rec,spec,a,summary

def choose(task):
    # Read all seeds before treating a missing success as evidence of zero.
    candidates=[]
    for seed in range(91201,91221):
        d=get(meta_path(task,'nominal',seed,'multi'))
        fail_unless((d['task'],d['domain'],d['seed'],d['actor'])==(task,'nominal',seed,'multi'),task)
        candidates.append(d)
    fail_unless(len({x['weight_sha256'] for x in candidates})==1,task)
    first=next((x for x in candidates if x['success']),candidates[0])
    item=read(task,'nominal',first['seed'],'multi')
    item[3].update(screened_seeds=[d['seed'] for d in candidates],successes=sum(d['success'] for d in candidates))
    return item

class Replay:
    def __init__(self,trial,stack,size):
        self.row,self.spec,self.arr,self.report=trial
        self.task=self.row['task']
        self.m,self.d,self.robot=suite.build(self.spec)
        if not args.fixture:
            fail_unless(self.m.nmesh>0 and self.m.body("xarm_right_hand").id>0,'Missing L1 hand or vendor meshes')
        fail_unless(self.arr['qpos'].shape==(300,self.m.nq) and self.arr['qvel'].shape==(300,self.m.nv),'Wrong model size')
        np.testing.assert_allclose(self.robot.state(self.d),self.arr['state'][0],rtol=1e-6,atol=2e-6)
        self.judge=suite.Score(self.spec,self.m,self.d)
        self.m.vis.global_.offwidth=max(size[0],self.m.vis.global_.offwidth)
        self.m.vis.global_.offheight=max(size[1],self.m.vis.global_.offheight)
        self.m.vis.global_.fovy=40
        self.close=camera(DETAILS[self.task][4:])
        self.wide=camera(WIDE)
        self.r=stack.enter_context(mj.Renderer(self.m,width=size[0],height=size[1]))
        self.report.update(nq=self.m.nq,nv=self.m.nv,nmesh=self.m.nmesh,substeps_hz=round(1/self.m.opt.timestep),
                           geometry_mismatches=0,contacts_different=0,goal_streak_different=0,off_table_frames=0)
        self.i=-1
    def seek(self,k):
        while self.i<k:
            self.i+=1
            j=self.i
            self.d.qpos[:]=self.arr['qpos'][j]
            self.d.qvel[:]=self.arr['qvel'][j]
            self.d.ctrl[:]=self.robot.controls(self.arr['action'][j])
            self.d.time=(j+1)/30
            mj.mj_forward(self.m,self.d)
            measured=np.asarray(self.judge.observe(self.m,self.d))
            self.metric=record=self.arr['metrics'][j]
            fail_unless(np.allclose(measured[:4],record[:4],atol=2e-6,rtol=1e-6),(self.report['stem'],j,'geometry'))
            self.report['contacts_different']+=int(not np.array_equal(measured[4:6],record[4:6]))
            self.report['goal_streak_different']+=int(measured[6]!=record[6])
            self.below=False
            if self.task in ['push','lift']:
                xyz=self.d.geom('target').xpos
                self.below=bool(xyz[2]<suite.TABLE_Z-.03 or xyz[0]<.195 or xyz[0]>.855 or abs(xyz[1])>.48)
                self.report['off_table_frames']+=int(self.below)
        fail_unless(self.i==k,k)
        if k==299:
            self.report['checked_steps']=300
            self.report['rescore_success']=bool(self.judge.passed())
            fail_unless(self.report['rescore_success']==self.report['success'],(self.report['stem'],'terminal judge'))
    def view(self,wide=False,resize=None):
        self.r.update_scene(self.d,camera=self.wide if wide else self.close)
        im=Image.fromarray(self.r.render().copy())
        return im.resize(resize,Image.Resampling.LANCZOS) if resize else im
    def reading(self):
        title=DETAILS[self.task][1]
        if self.below:return 'Off table'
        angle=self.task=='lever'
        x=self.metric[DETAILS[self.task][3]]
        x=np.degrees(x) if angle else 1000*x
        if abs(x)<.05:x=0.
        return f'{title}  {x:.1f}'+('°' if angle else ' mm')
    def outcome(self):
        suffix=' *' if self.report['solver_flagged'] else ''
        return ('Pass'+suffix,PASS) if self.report['success'] else ('Fail'+suffix,FAIL)

def poster_tick(record,step):
    # Determine a useful contact frame from recorded motion, independent of success.
    t=record[1]['task']
    m=record[2]['metrics']
    level=m[:,DETAILS[t][3]]
    if t=='button':target=np.argmax(level)
    elif t=='lift':
        target=np.argmax(np.where(m[:,5]>0,level,-np.inf)) if np.any(m[:,5]) else 165
    else:
        threshold={'drawer':.045,'lever':np.deg2rad(48),'push':.050}[t]
        j=np.flatnonzero((level>=min(threshold,max(.65*np.max(level),1e-4)))&(m[:,4]>0))
        if record[0]['success'] and np.any((level>=threshold)&(m[:,4]>0)):
            j=np.flatnonzero((level>=threshold)&(m[:,4]>0))
        target=int(j[0]) if len(j)>0 else 160
    return min(299,max(3,(int(target)//step+1)*step-1))

def heading(canvas):
    draw=ImageDraw.Draw(canvas)
    if args.fixture:
        label(draw,555,20,'LOCAL TEST ONLY',17,FAIL,True,215)
    return draw

def comparison_frame(replays,k):
    im=Image.new('RGB',SIZE,DARK)
    d=heading(im)
    task=replays[0].task
    top=DETAILS[task]
    label(d,18,14,top[0],32,limit=565)
    label(d,18,54,top[2],21,MUTED,False,835)
    label(d,1261,16,f'L1 simulation    /    Seed {args.seed}',23,ACCENT,True,530,True)
    label(d,1260,54,f'{(k+1)/30:.2f} s',21,WHITE,False,214,True)
    for i,r in enumerate(replays):
        x=12+632*(i%2)
        y=91+313*(i//2)
        im.paste(r.view(),(x,y))
        im.paste(r.view(wide=True,resize=(119,87)),(x+295,y))
        cx=x+426
        def note(off,t,n=22,c=WHITE,b=True):label(d,cx,y+off,t,n,c,b,190)
        note(11,'Single-task' if i<2 else 'Multi-task',27)
        note(53,'Nominal' if i%2==0 else 'Combined OOD',22,ACCENT)
        note(105,'Current state',19,MUTED,False)
        note(136,r.reading(),21,WHITE,True)
        count=int(r.metric[4])+int(r.metric[5])
        note(171,f'Finger contact   {count}/2',19,MUTED,False)
        if r.report['solver_flagged']:note(203,'* Solver warning',17,FAIL,False)
        note(241,'Final outcome',19,MUTED,False)
        val,col=r.outcome()
        note(269,val,26,col)
    return im

def reel_frame(replay,k,num,total,training=False):
    im=Image.new('RGB',SIZE,DARK)
    d=heading(im)
    r=replay
    title=DETAILS[r.task][0]
    if training:
        desc='Scripted training example'
    else:
        title=f'{num} / {total}    '+title
        desc='Six-task policy    /    2× playback'
    label(d,21,19,title,35,limit=700)
    label(d,1259,24,desc,25,ACCENT,True,530,True)
    im.paste(r.view(wide=True),(20,77))
    im.paste(r.view(resize=(488,366)),(772,77))
    label(d,775,472,'Current state',21,MUTED,False,180)
    label(d,1256,468,r.reading(),28,WHITE,True,292,True)
    label(d,775,523,DETAILS[r.task][2],20,MUTED,False,474)
    outcome,c=r.outcome()
    label(d,775,569,'Final outcome',21,MUTED,False,220)
    label(d,1256,567,outcome,25,c,True,230,True)
    if r.report['solver_flagged']:
        label(d,775,600,'* Solver warning',17,FAIL,False,230)
    label(d,21,645,f'L1 simulation    /    Nominal    /    Seed {r.report["seed"]}',23,ACCENT,True,770)
    label(d,1257,645,f'{(k+1)/30:.2f} s',22,WHITE,True,220,True)
    footer='A scripted controller generated this example. Policy tests use separate scenes.' if training else 'First nominal success per task, or trial 1 if all 20 trials failed.'
    label(d,21,682,footer,21,WHITE,False,1233)
    return im

def verify(path,report,frames):
    with av.open(str(path)) as movie:
        stream=movie.streams.video[0]
        fail_unless(stream.average_rate==HZ and stream.codec_context.name=='h264' and stream.pix_fmt=='yuv420p','encoding')
        fail_unless((stream.width,stream.height)==SIZE,'image size')
        fail_unless(abs(float(stream.duration*stream.time_base)-frames/HZ)<.002,'duration')
        decoded=0
        for i,frame in enumerate(movie.decode(video=0)):
            fail_unless(not frame.is_corrupt and abs(frame.time-i/HZ)<.002,(path,i))
            a=frame.to_ndarray(format='rgb24').astype('i2')
            # Check that the pass/fail color survived encoding, and each panel contains a scene.
            compare=report['kind']=='comparison'
            who=report['panels'] if compare else report['panels'][i//report['frames_per_panel']:i//report['frames_per_panel']+1]
            for j,p in enumerate(who):
                if compare:
                    x=12+632*(j%2)
                    y=91+313*(j//2)
                    test=a[y+269:y+299,x+425:x+577]
                    sample=a[y+55:y+295:5,x+10:x+379:5]
                else:
                    test=a[565:594,1110:1265]
                    sample=a[81:437:5,777:1253:5]
                fail_unless(sample.std()>1,(i,j,'blank camera'))
                red,green,blue=test.transpose(2,0,1)
                if p['success']:
                    color=(green-red>35)&(green>160)
                else:
                    color=(red-green>32)&(red>185)
                fail_unless(np.count_nonzero(color)>17,(path,i,j,'label color'))
            decoded+=1
        fail_unless(decoded==frames,(path,'frame count'))
        report['decoded_frames']=decoded
        report['verified_panel_frames']=len(report['panels'])*report['frames_per_panel']

class Export:
    def __init__(self,name,report):
        self.name=name
        self.report=report
    def __enter__(self):
        output=args.output
        self.video=output/'videos'/f'{self.name}.mp4'
        self.poster=output/'posters'/f'{self.name}.jpg'
        self.audit=output/'audit'/f'{self.name}.json'
        self.tmp=self.video.with_suffix('.partial.mp4')
        self.jpg=self.poster.with_suffix('.partial.jpg')
        self.written=0
        self.snap=False
        self.movie=av.open(str(self.tmp),'w',options={'movflags':'+faststart'})
        self.stream=self.movie.add_stream('libx264',rate=HZ)
        self.stream.width,self.stream.height=SIZE
        self.stream.pix_fmt='yuv420p'
        self.stream.options={'preset':'fast','crf':'17','threads':'3'}
        return self
    def add(self,img,poster=False):
        if poster:
            img.save(self.jpg,quality=95,subsampling=0)
            self.snap=True
            self.report['poster_index']=self.written
        for packet in self.stream.encode(av.VideoFrame.from_image(img)):
            self.movie.mux(packet)
        self.written+=1
    def __exit__(self,kind,value,tb):
        try:
            if not kind:
                for packet in self.stream.encode():
                    self.movie.mux(packet)
        finally:
            self.movie.close()
        if kind:return
        fail_unless(self.snap,'No poster was generated')
        n=self.report['frames_per_panel']
        if self.report['kind']=='reel':
            n*=len(self.report['panels'])
        fail_unless(self.written==n,'Frame count')
        verify(self.tmp,self.report,n)
        self.tmp.replace(self.video)
        self.jpg.replace(self.poster)
        self.report.update(file_sha256=sha(self.video),poster_sha256=sha(self.poster),duration_s=n/HZ)
        save(self.audit,self.report)
        print(self.name,self.report['duration_s'],'s',[(r['stem'],r['success']) for r in self.report['panels']],flush=True)

def common(kind,panels,n):
    return dict(kind=kind,panels=panels,frames_per_panel=n,local_fixture=args.fixture,
                format='H.264, 1280 x 720, yuv420p',fps=HZ,mujoco=mj.__version__,
                vendor_xml_sha256=None if args.fixture else VENDOR,task_source_sha256=sha(args.suite/'tasks.py'),
                renderer_sha256=sha(Path(__file__)),camera_parameters=dict(wide=WIDE,detail={k:v[4:] for k,v in DETAILS.items()}))

def compare(task):
    rows=[read(task,d,args.seed,a) for a in ('single','multi') for d in ('nominal','ood')]
    panels=[d[3] for d in rows]
    hashes=[p['weight_sha256'] for p in panels]
    fail_unless(hashes[0]==hashes[1] and hashes[2]==hashes[3] and hashes[0]!=hashes[2],'Incorrect policy pair')
    audit=common('comparison',panels,150)
    audit.update(seed=args.seed,task=task,initial_observations={})
    for i in (0,1):
        s,j=rows[i],rows[i+2]
        fail_unless(s[0]['query_noise_seeds']==j[0]['query_noise_seeds'] and s[0]['prompt']==j[0]['prompt'],'Unmatched query')
        np.testing.assert_array_equal(s[2]['state'][0],j[2]['state'][0])
        hs=[s[0]['observation_sha256'][0],j[0]['observation_sha256'][0]]
        audit['initial_observations'][s[0]['domain']]=dict(same_initial_state=True,same_observation_hash=hs[0]==hs[1],observation_hashes=hs)
    best=next((r for r in rows if r[0]['success']),rows[0])
    poster=poster_tick(best,2)
    audit['poster_sim_time_s']=(poster+1)/30
    with ExitStack() as stack:
        views=[Replay(r,stack,(414,300)) for r in rows]
        if args.preview:
            for r in views:r.seek(poster)
            comparison_frame(views,poster).save(args.output/'previews'/f'{task}_paired.jpg',quality=94)
            return
        with Export(task,audit) as out:
            for k in range(1,300,2):
                for r in views:r.seek(k)
                out.add(comparison_frame(views,k),poster=k==poster)

def one_reel(tasks,training=False):
    if training:
        items=[read(tasks[0],'nominal',None,'demo')]
        stem='train_'+tasks[0]
        step=2
    else:
        items=[choose(t) for t in tasks]
        stem='reel' if tuple(tasks)==tuple(DETAILS) else 'reel_'+'_'.join(tasks)
        step=4
        fail_unless(len({i[3]['weight_sha256'] for i in items})==1,'Shared policy changed across skills')
    audit=common('training' if training else 'reel',[r[3] for r in items],300//step)
    audit.update(playback_speed=step/2,order=tasks,selection=('scripted training slot '+str(args.slot)) if training else 'first nominal success in 91201..91220 or seed 91201 if none passed')
    # Prefer the moving lever in the reel poster, while retaining all five timed segments.
    showcase='lever' if 'lever' in tasks else tasks[0]
    with ExitStack() as outer:
        if not args.preview:
            out=outer.enter_context(Export(stem,audit))
        for i,it in enumerate(items):
            with ExitStack() as stack:
                r=Replay(it,stack,(736,552))
                poster=poster_tick(it,step)
                r.report['poster_sim_time_s']=(poster+1)/30
                if args.preview:
                    r.seek(poster)
                    reel_frame(r,poster,i+1,len(items),training).save(args.output/'previews'/f'{r.task}_{"train" if training else "reel"}.jpg',quality=94)
                    continue
                for k in range(step-1,300,step):
                    r.seek(k)
                    im=reel_frame(r,k,i+1,len(items),training)
                    out.add(im,poster=(r.task==showcase and k==poster))
                    if k==poster:(im.resize((640,360),Image.Resampling.LANCZOS)).save(args.output/'previews'/f'{r.task}_{"train" if training else "reel"}.jpg',quality=94)

def main():
    global args,suite
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('suite',type=Path)
    parser.add_argument('raw',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--tasks',nargs='+',choices=list(DETAILS))
    parser.add_argument('--seed',type=int,default=91201)
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument('--reel-only',action='store_true')
    flags.add_argument('--comparisons-only',action='store_true')
    flags.add_argument('--training',action='store_true')
    parser.add_argument('--slot',type=int,default=0)
    parser.add_argument('--preview',action='store_true',help='Only camera inspection images. No movies or final audits.')
    parser.add_argument('--fixture',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    sys.path.insert(0,str(args.suite.resolve()))
    import tasks as suite
    fail_unless(Path(suite.__file__).resolve()==(args.suite/'tasks.py').resolve(),'Wrong suite imported')
    fail_unless(91201<=args.seed<=91220,'Seed outside the held-out test set')
    if args.fixture:
        fail_unless(sys.platform=='darwin' and 'test' in args.output.name.lower(),'Only local fixture test folders are allowed')
    else:
        xml=Path(os.environ.get('L1_ROOT',str(Path(__file__).resolve().parents[3])))/'assets/xarm/xarm_bimanual.xml'
        fail_unless(sha(xml)==VENDOR,'Wrong vendor asset')
    for folder in ['previews'] if args.preview else ['audit','posters','videos','previews']:
        (args.output/folder).mkdir(exist_ok=True,parents=True)
    tasks_to_render=args.tasks or list(DETAILS)
    if args.training:
        for t in tasks_to_render:one_reel([t],True)
    else:
        if not args.reel_only:
            for t in tasks_to_render:compare(t)
        if args.reel_only or (not args.tasks and not args.comparisons_only):
            one_reel(tasks_to_render)

if __name__=='__main__':
    main()
