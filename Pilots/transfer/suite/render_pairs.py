"""Rebuild the four-panel movies from MuJoCo traces. Run with --help for paths."""
import argparse
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('simulation', type=Path, help='Original five-task simulation folder with reproduce/, raw/ and clips/')
parser.add_argument('new_raw', type=Path, help='Folder containing *_tuned.npz and corresponding JSON files')
parser.add_argument('output', type=Path, help='New destination for videos, posters and audit')
parser.add_argument('--tasks',nargs='+',default=['button','drawer','lever','push','lift'])
parser.add_argument('--test',action='store_true',help='Use and visibly label the old base model for local rendering tests')
args=parser.parse_args()
sys.path.insert(0,str(args.simulation.resolve()/'reproduce'))
from tasks import FPS,FRAMES,SEEDS,Score,build,layout
from expert import advance_frame
from summarize import NAMES,table_status,font
from run import Clip

SEED=SEEDS[0]
TUNED_SHA='c4634412267f25d927757d97d9ad94a1870e36e14b086b6690333231b10bda7d'
FONTS={(size,b):font(size,b) for size,b in ((18,False),(19,False),(22,True),(23,True),(28,True))}
LABELS={
    'button':('Button travel','Spring stiffness','90 N/m','180 N/m'),
    'drawer':('Drawer opening','Slide damping','2.0 N·s/m','4.5 N·s/m'),
    'lever':('Lever angle','Hinge damping','0.009 N·m·s/rad','0.022 N·m·s/rad'),
    'push':('Forward travel','Puck friction','0.38','0.85'),
    'lift':('Height gain','Block mass','35 g','70 g')
}
DARK='#0D232D'
PAPER='#F3F8F9'
MUTED='#B7CCD2'
TEAL='#81DDD0'
WARN='#FFB49E'
PASSED='#87DEAC'

def file_hash(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def record(task,domain,actor):
    root=args.simulation/'raw' if actor=='expert' else args.new_raw
    stem=f'{task}_{domain}_{SEED}_{actor}'
    meta=root/f'{stem}.json'
    row=json.loads(meta.read_text())
    spec=layout(task,domain,SEED)
    assert all(row[k]==v for k,v in spec.items()), f'Different layout in {meta}'
    assert row['actor']==actor and row['frames']==FRAMES and row['fps']==FPS, meta
    if actor=='tuned':
        assert row['weight_sha256']==TUNED_SHA and row['replan']==20
    trace=root/row['trace']
    with np.load(trace) as f:
        arrays={k:f[k] for k in f.files if k in ('state','action','metrics','qpos','qvel')}
    metrics=arrays['metrics']
    assert metrics.shape==(FRAMES,7) and np.isfinite(metrics).all()
    assert bool(metrics[-1,6]>=(30 if task=='lift' else 15))==row['success']
    if actor=='expert':
        source=args.simulation/'clips'/f'{stem}.mp4'
        assert source.is_file()
    else:
        source=args.output/'clips'/f'{stem}.mp4'
        render_clip(spec,arrays,source)
    return row,metrics,source,dict(stem=stem,trace_sha256=file_hash(trace),json_sha256=file_hash(meta),
        success=row['success'],policy=row['policy'],clip_sha256=file_hash(source),
        weight_sha256=row.get('weight_sha256'),solver_flagged=row.get('solver_flagged',False),
        geometry='qpos/qvel' if 'qpos' in arrays else 'recorded script clip' if actor=='expert' else 'replayed actions')

def render_clip(spec,arrays,path):
    m,d,robot=build(spec)
    score=Score(spec,m,d)
    if not args.test:
        assert arrays['qpos'].shape==(FRAMES,m.nq)
        assert arrays['qvel'].shape==(FRAMES,m.nv)
    temp=path.with_suffix('.inprogress.mp4')
    movie=Clip(m,temp)
    try:
        for k in range(FRAMES):
            d.ctrl[:]=robot.controls(arrays['action'][k])
            if 'qpos' in arrays:
                d.qpos[:]=arrays['qpos'][k]
                d.qvel[:]=arrays['qvel'][k]
                d.time=(k+1)/FPS
                mj.mj_forward(m,d)
            else:
                advance_frame(m,d,k)
            measured=score.observe(m,d)
            if not np.allclose(measured[:4],arrays['metrics'][k,:4],atol=2e-6,rtol=1e-6):
                raise ValueError(f'Trace geometry differs from metrics in {path.name} frame {k}')
            if k%2==0:
                movie.add(d)
    finally:
        movie.close()
    temp.replace(path)

def label(draw,x,y,caption,size=18,bold=False,color=PAPER,anchor='lt',width=None):
    face=FONTS[size,bold]
    if width and draw.textlength(caption,font=face)>width:
        raise ValueError(f'Caption exceeds {width} px: {caption}')
    draw.text((x,y),caption,font=face,fill=color,anchor=anchor)

def value_text(task,vector,condition):
    if condition:
        return condition
    if task=='lever':
        return f'{np.degrees(vector[0]):.1f}°'
    n=vector[{'lift':3,'push':2}.get(task,0)]*1000
    if abs(n)<.05: n=0
    return f'{n:.1f} mm'

def render_task(task):
    rows=[record(task,d,a) for a in ['expert','model' if args.test else 'tuned'] for d in ['nominal','ood']]
    dest=args.output/'videos'/f'{task}.mp4'
    tmp=dest.with_suffix('.inprogress.mp4')
    poster=args.output/'posters'/f'{task}.jpg'
    characteristic,property_name,nominal,ood=LABELS[task]
    statuses=[[table_status(task,row,k) for k in metrics[::2]] for row,metrics,clip,stat in rows]
    with ExitStack() as stack:
        sources=[stack.enter_context(av.open(str(clip))).decode(video=0) for _,_,clip,_ in rows]
        container=stack.enter_context(av.open(str(tmp),'w',options={'movflags':'+faststart'}))
        track=container.add_stream('libx264',rate=15)
        track.width=1280
        track.height=720
        track.pix_fmt='yuv420p'
        track.options={'preset':'fast','crf':'17','threads':'3'}
        for frame_index,frames in enumerate(zip(*sources,strict=True)):
            k=frame_index*2
            canvas=Image.new('RGB',(1280,720),DARK)
            draw=ImageDraw.Draw(canvas)
            label(draw,12,10,NAMES[task][0],28,True)
            subtitle=f'L1 MuJoCo   /   Seed {SEED}'
            if args.test: subtitle+='     Rendering test, original baseline'
            elif any(row.get('solver_flagged') for row,_,_,_ in rows):
                subtitle+='     * Solver warning in this trial'
            label(draw,12,43,subtitle,18,color=MUTED)
            label(draw,1266,15,f'{(k+1)/FPS:4.2f} s',23,True,anchor='rt')
            for j,frame in enumerate(frames):
                x=12+j%2*632
                y=70+j//2*322
                row,metrics,clip,stat=rows[j]
                vector=metrics[k]
                assert frame.width==416 and frame.height==312
                canvas.paste(frame.to_image(),(x,y))
                tx=x+428
                def note(offset,caption,size=18,bold=False,color=MUTED):
                    label(draw,tx,y+offset,caption,size,bold,color,width=198)
                note(5,'Nominal' if j%2==0 else 'OOD',23,True,TEAL)
                actor='Scripted expert' if j<2 else ('Base π0.5' if args.test else 'Fine-tuned π0.5')
                note(37,actor,22,True,PAPER)
                note(79,property_name)
                note(103,nominal if j%2==0 else ood,19,False,PAPER)
                status=statuses[j][frame_index]
                note(146,characteristic)
                note(172,value_text(task,vector,status),22,True,WARN if status else PAPER)
                touches=int(bool(vector[4]))+int(bool(vector[5]))
                note(211,f'Pads touching   {touches}/2',18,False,PAPER)
                note(253,'Final outcome *' if row.get('solver_flagged') else 'Final outcome')
                note(278,'Success' if row['success'] else 'Failure',23,True,PASSED if row['success'] else WARN)
            if frame_index==74:
                canvas.save(poster,quality=95)
            for packet in track.encode(av.VideoFrame.from_image(canvas)): container.mux(packet)
        for packet in track.encode(): container.mux(packet)
    audit=check_video(tmp,rows,statuses)
    tmp.replace(dest)
    result=dict(task=task,seed=SEED,format='H.264, yuv420p',fps=15,duration_s=10,
        panels=[{**r[3],'off_table_frames':sum(s is not None for s in status)} for r,status in zip(rows,statuses)],
        file_sha256=file_hash(dest),poster_sha256=file_hash(poster),**audit)
    (args.output/'audit'/f'{task}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(task,[(p['stem'],p['success'],p['off_table_frames']) for p in result['panels']],flush=True)

def check_video(path,rows,statuses):
    counts=0
    with av.open(str(path)) as movie:
        stream=movie.streams.video[0]
        assert stream.average_rate==15 and stream.codec_context.name=='h264'
        assert stream.width==1280 and stream.height==720 and stream.pix_fmt=='yuv420p'
        assert abs(float(stream.duration*stream.time_base)-10)<.001
        for i,frame in enumerate(movie.decode(video=0)):
            rgb=frame.to_ndarray(format='rgb24').astype('i2')
            for j,(row,*_) in enumerate(rows):
                tx=440+j%2*632
                y=70+j//2*322
                def warm(start):
                    red,green,blue=rgb[y+start:y+start+30,tx:tx+192].transpose(2,0,1)
                    return bool(np.sum((red>165)&(red-green>30)&(green>blue))>20)
                assert warm(172)==(statuses[j][i] is not None),(path,j,i,'table status')
                assert warm(278)==(not row['success']),(path,j,i,'final outcome')
                counts+=1
    assert counts==600
    return dict(verified_panel_frames=counts,decoded_frames=counts//4)

if __name__=='__main__':
    if args.output.resolve()==args.simulation.resolve():
        raise ValueError('Use a fresh destination')
    for sub in ('videos','posters','clips','audit'):
        (args.output/sub).mkdir(parents=True,exist_ok=True)
    for name in args.tasks:
        render_task(name)
