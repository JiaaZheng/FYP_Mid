"""Render a spectator replay beside the three original m11 RGB streams for each first training demonstration."""
from pathlib import Path
from contextlib import ExitStack
import argparse
import hashlib
import json
import sys

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('suite',type=Path,help='Folder with the original tasks.py and expert.py')
parser.add_argument('training',type=Path,help='Training data root containing per-task folders')
parser.add_argument('--tasks',nargs='+',default=['button','drawer','lever','push','lift'])
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
args = parser.parse_args()
sys.path.insert(0,str(args.suite.resolve()))
from tasks import CAMERAS, FRAMES, FPS, PROMPTS, Score, build, layout
from expert import advance_frame

TASKS = {
    'button': ('Press and release the button', 'Button travel', 104),
    'drawer': ('Slide the drawer open', 'Drawer opening', 181),
    'lever': ('Turn the lever counterclockwise', 'Lever angle', 184),
    'push': ('Push the puck across the line', 'Forward travel', 148),
    'lift': ('Lift the block and hold it', 'Height gain', 169),
}
CAMERA_LABELS = {'head':'Head camera','left_wrist':'Left wrist camera','right_wrist':'Right wrist camera'}
W,H = 1600,900
BG = '#0E252E'
WHITE = '#F4F8F9'
MUTED = '#B9CDD2'
ACCENT = '#79E2D2'


def face(size,bold=False):
    locations = [Path('/System/Library/Fonts/Supplemental')/('Arial Bold.ttf' if bold else 'Arial.ttf'),
                 Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    return ImageFont.truetype(str(next(p for p in locations if p.exists())),size)


LARGE = face(37,True)
SUBTITLE = face(21,True)
VALUE = face(29,True)
CAPTION = face(20)


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read_inputs(task):
    folder = args.training/task/'00'
    info = json.loads((folder/'manifest.json').read_text())
    seed = info['layout']['seed']
    assert info['layout']==layout(task,'nominal',seed)
    assert info['task']==PROMPTS[task] and info['split']=='train' and info['slot']==0
    assert info['result']['success'] and not info['result']['solver_flagged']
    assert info['alignment']=='RGB, state, qpos and qvel precede action. Metrics follow each action.'
    assert info['fps']==FPS==30 and info['frames']==FRAMES==300
    with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
        trace={k:data[k] for k in data.files}
    with np.load(folder/'rgb.npz',allow_pickle=False) as data:
        streams={k:data[k] for k in CAMERAS}
    for v in streams.values():
        assert v.shape==(FRAMES,168,224,3) and v.dtype==np.uint8
    assert all(np.isfinite(v).all() for v in trace.values())
    assert trace['action'].shape==trace['state'].shape==(300,16)
    assert trace['metrics'].shape==(300,7)
    return info,trace,streams,{k:digest(folder/k) for k in ('manifest.json','trajectory.npz','rgb.npz')}


def metric_text(task,measurement):
    if task=='lever':
        degrees=np.degrees(measurement[0])
        return f'{0 if abs(degrees)<.05 else degrees:.1f}°'
    mm=1000*measurement[{'push':2,'lift':3}.get(task,0)]
    return f'{0 if abs(mm)<.05 else mm:.1f} mm'


def compose(task,seed,step,view,streams,measurement):
    title, quantity, _ = TASKS[task]
    canvas=Image.new('RGB',(W,H),BG)
    draw=ImageDraw.Draw(canvas)
    draw.text((20,14),title,font=LARGE,fill=WHITE,anchor='lt')
    draw.text((20,62),f'Scripted training demonstration   /   L1 MuJoCo   /   m11   /   Seed {seed}',font=SUBTITLE,fill=ACCENT,anchor='lt')
    pads = int(measurement[4])+int(measurement[5])
    for x,caption,number in [(940,quantity,metric_text(task,measurement)),(1190,'Pads on target',f'{pads} / 2'),(1420,'Time',f'{step/FPS:.2f} s')]:
        draw.text((x,19),caption,font=CAPTION,fill=MUTED,anchor='lt')
        draw.text((x,50),number,font=VALUE,fill=WHITE,anchor='lt')
    draw.text((20,103),'External view from the recorded trajectory',font=CAPTION,fill=MUTED,anchor='lt')
    canvas.paste(view,(20,129))
    for j,cam in enumerate(CAMERAS):
        y=129+261*j
        draw.text((1272,y-26),CAMERA_LABELS[cam]+'   /   RGB',font=CAPTION,fill=MUTED,anchor='lt')
        recorded=Image.fromarray(streams[cam][step])
        canvas.paste(recorded.resize((308,231),Image.Resampling.LANCZOS),(1272,y))
    return canvas


def verify_video(file,streams):
    counts=0
    channel_errors={cam:[] for cam in CAMERAS}
    with av.open(str(file)) as media:
        v=media.streams.video[0]
        assert v.codec_context.name=='h264' and (v.width,v.height)==(W,H)
        assert v.average_rate==FPS and v.pix_fmt=='yuv420p'
        assert abs(float(v.duration*v.time_base)-10.)<.0001
        for i,frame in enumerate(media.decode(video=0)):
            assert abs(frame.time-i/FPS)<1e-5 and not frame.is_corrupt
            rgb=frame.to_ndarray(format='rgb24')
            for j,cam in enumerate(CAMERAS):
                y=129+261*j
                reference=Image.fromarray(streams[cam][i]).resize((308,231),Image.Resampling.LANCZOS)
                diff=rgb[y:y+231,1272:1580].astype('i2')-np.asarray(reference)
                channel_errors[cam].append(float(np.abs(diff).mean()))
            counts+=1
    assert counts==FRAMES
    maxima={cam:max(values) for cam,values in channel_errors.items()}
    assert max(maxima.values())<6.0, maxima
    return dict(decoded_frames=counts,stream_checks=counts*len(CAMERAS),max_rgb_mae=maxima)


def render(task):
    info,trace,streams,hashes=read_inputs(task)
    seed=info['layout']['seed']
    m,d,io=build(info['layout'])
    judge=Score(info['layout'],m,d)
    poster_idx=TASKS[task][2]
    dest=args.out/'videos'/f'{task}.mp4'
    movie_tmp=dest.with_suffix('.part.mp4')
    poster=args.out/'posters'/f'{task}.jpg'
    poster_tmp=poster.with_suffix('.part.jpg')
    checkpoints=sorted({0,75,poster_idx,225,299})
    max_state_error=0.
    max_step_qpos_error=0.
    max_step_qvel_error=0.
    stored_rgb_matches=[]
    with ExitStack() as stack:
        # A separate model keeps the wider external camera independent of the captured RGB views.
        original_rgb=stack.enter_context(mj.Renderer(m,height=168,width=224))
        vm,vd,_=build(info['layout'])
        vm.vis.global_.offwidth=1232
        vm.vis.global_.offheight=754
        vm.camera('detail').fovy[:]=32
        observer=stack.enter_context(mj.Renderer(vm,height=754,width=1232))
        movie=stack.enter_context(av.open(str(movie_tmp),'w',options={'movflags':'+faststart'}))
        track=movie.add_stream('libx264',rate=FPS)
        track.width,track.height=W,H
        track.pix_fmt='yuv420p'
        track.options={'crf':'17','preset':'fast','threads':'4'}
        for i,action in enumerate(trace['action']):
            # Reset at the measured state before each interval to avoid accumulating integration drift.
            d.qpos[:]=trace['qpos'][i]
            d.qvel[:]=trace['qvel'][i]
            d.time=i/FPS
            mj.mj_forward(m,d)
            pre_state=io.state(d).astype('f4')
            max_state_error=max(max_state_error,float(np.max(np.abs(pre_state-trace['state'][i]))))
            if i in checkpoints:
                for cam in CAMERAS:
                    original_rgb.update_scene(d,camera=cam)
                    new_rgb=original_rgb.render()
                    absolute_error=np.abs(new_rgb.astype('i2')-streams[cam][i])
                    # Compare rendering backends for alignment. Only the recorded EGL arrays go into the RGB panels.
                    assert absolute_error.mean()<5.0,(cam,i,absolute_error.mean())
                    stored_rgb_matches.append(dict(camera=cam,step=i,maxdiff=int(absolute_error.max()),
                                                   mae=float(absolute_error.mean())))
            vd.qpos[:]=trace['qpos'][i]
            vd.qvel[:]=trace['qvel'][i]
            vd.time=i/FPS
            mj.mj_forward(vm,vd)
            observer.update_scene(vd,camera='detail')
            view=Image.fromarray(observer.render().copy())
            # Post-action metrics belong to the next observed state.
            measurement=trace['metrics'][i-1] if i else np.zeros(7)
            frame=compose(task,seed,i,view,streams,measurement)
            if i==poster_idx:
                assert measurement[4],(task,poster_idx,measurement)
                frame.save(poster_tmp,quality=96,subsampling=0)
            for packet in track.encode(av.VideoFrame.from_image(frame)):
                movie.mux(packet)
            d.ctrl[:]=io.controls(action)
            advance_frame(m,d,i)
            qp=trace['qpos'][i+1] if i+1<FRAMES else trace['terminal_qpos']
            qv=trace['qvel'][i+1] if i+1<FRAMES else trace['terminal_qvel']
            max_step_qpos_error=max(max_step_qpos_error,float(np.max(np.abs(d.qpos-qp))))
            max_step_qvel_error=max(max_step_qvel_error,float(np.max(np.abs(d.qvel-qv))))
            d.qpos[:]=qp
            d.qvel[:]=qv
            mj.mj_forward(m,d)
            np.testing.assert_allclose(judge.observe(m,d),trace['metrics'][i],atol=1e-9,rtol=1e-7)
        for packet in track.encode():
            movie.mux(packet)
    assert max_state_error<1e-6 and max_step_qpos_error<1e-6 and max_step_qvel_error<1e-5
    assert judge.passed() and not any(d.warning.number)
    assert judge.streak==info['result']['end_streak_frames']
    quality=verify_video(movie_tmp,streams)
    movie_tmp.replace(dest)
    poster_tmp.replace(poster)
    result=dict(task=task,seed=seed,split='train',slot='00',policy='scripted demonstration',
                source_sha256=hashes,video_sha256=digest(dest),poster_sha256=digest(poster),
                dimensions=[W,H],fps=FPS,seconds=10,poster_index=poster_idx,poster_time_s=poster_idx/FPS,
                poster_pre_action_metrics=trace['metrics'][poster_idx-1].tolist(),
                alignment='The RGB, qpos, qvel and state at i precede action i. With i > 0 the meter reads metrics[i-1].',
                rgb_source='m11 NVIDIA EGL captured rgb.npz, resized for presentation',
                observer_source='Local spectator re-render from m11 pre-action qpos and qvel',
                pre_action_state_max_abs_error=max_state_error,one_step_qpos_max_abs_error=max_step_qpos_error,
                one_step_qvel_max_abs_error=max_step_qvel_error,
                rgb_replay_spot_checks=stored_rgb_matches,post_action_metrics_replayed=FRAMES,
                terminal_success=bool(judge.passed()),terminal_streak=int(judge.streak),**quality)
    (args.out/'audit'/f'{task}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(task,seed,poster_idx,result['terminal_streak'],quality,flush=True)


if __name__=='__main__':
    for label in ('videos','posters','audit'):
        (args.out/label).mkdir(parents=True,exist_ok=True)
    for name in args.tasks:
        render(name)
