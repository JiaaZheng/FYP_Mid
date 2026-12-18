"""Render paired L1 single-task and multi-task trajectories from saved MuJoCo endpoint states."""
import argparse
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('suite', type=Path, help='Simulation folder containing tasks.py and l1_kinematic.xml')
parser.add_argument('raw', type=Path, help='Paired trial JSON and NPZ files')
parser.add_argument('output', type=Path, help='Movie, poster and audit destination')
parser.add_argument('--tasks', nargs='+', default=['button', 'drawer', 'lever', 'push', 'lift'])
parser.add_argument('--archive-test', action='store_true', help='Labelled dry run with prior base and PnP50 data')
args = parser.parse_args()
sys.path.insert(0, str(args.suite.resolve()))
from tasks import FPS, FRAMES, TABLE_Z, Score, build, layout

SEED = 91201
POSTER_STEP = {'button':184, 'drawer':178, 'lever':192, 'push':156, 'lift':184}
ACTORS = ('base', 'tuned') if args.archive_test else ('single', 'multi')
ACTOR_NAMES = {'single': 'Single-task π0.5', 'multi': 'Multi-task π0.5', 'base': 'Base π0.5', 'tuned': 'PnP50 π0.5'}
DETAILS = {
    'button': ('Press and release', 'Button travel', 'Spring stiffness', 'stiffness', 'N/m'),
    'drawer': ('Open the drawer', 'Drawer opening', 'Slide damping', 'drawer_damping', 'N·s/m'),
    'lever': ('Turn the lever', 'Lever angle', 'Hinge damping', 'lever_damping', 'N·m·s/rad'),
    'push': ('Push across the line', 'Forward travel', 'Puck friction', 'puck_friction', ''),
    'lift': ('Lift and hold', 'Height gain', 'Block mass', 'block_mass', 'g'),
}
DARK, PAPER, MUTED = '#0D232D', '#F3F8F9', '#B7CCD2'
TEAL, WARN, PASSED = '#81DDD0', '#FFB49E', '#87DEAC'


def font(size, bold):
    face = 'Arial Bold.ttf' if bold else 'Arial.ttf'
    linux_face = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for path in (Path('/System/Library/Fonts/Supplemental')/face,
                 Path('/usr/share/fonts/truetype/dejavu')/linux_face):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError('Install Arial or DejaVu Sans for the π and degree symbols.')


FONTS = {(size, bold): font(size, bold) for size, bold in
         [(18,False), (19,False), (20,True), (22,True), (23,True), (28,True)]}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def table_status(task, row, metric):
    if task not in ('push','lift'):
        return None
    if task == 'push':
        h = .012
        radius = np.hypot(.019, h)
    else:
        h = .016
        radius = np.linalg.norm([.015,.015,h])
    x,y = np.array(row['origin_xy']) + metric[1:3]
    z = TABLE_Z + h + .0001 + metric[3]
    if x+radius<.225 or x-radius>.825 or y+radius<-.45 or y-radius>.45:
        return 'Off table'
    if z+radius < TABLE_Z:
        return 'Below tabletop'
    return None


def read_trial(task, domain, actor):
    stem = f'{task}_{domain}_{SEED}_{actor}'
    meta = args.raw/f'{stem}.json'
    row = json.loads(meta.read_text())
    spec = layout(task, domain, SEED)
    if not all(row[k] == value for k,value in spec.items()):
        raise ValueError(f'Layout mismatch in {meta.name}')
    assert row['actor'] == actor and row['frames'] == FRAMES == 300 and row['fps'] == FPS == 30
    assert row['trace'] == stem+'.npz'
    if not args.archive_test:
        assert row['model_group'] == (task if actor=='single' else 'multi')
        assert row['replan'] == 20 and row['sim_hz'] == 300
        assert len(row['weight_sha256']) == 64
    trace = args.raw/row['trace']
    with np.load(trace) as data:
        arrays = {k:data[k] for k in ('state','action','metrics','qpos','qvel')}
    assert arrays['metrics'].shape == (FRAMES,7)
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert bool(arrays['metrics'][-1,6] >= (30 if task=='lift' else 15)) == row['success']
    stat = dict(stem=stem, actor=actor, domain=domain, success=row['success'],
                model_group=row.get('model_group',actor),
                policy=row.get('policy',actor), weight_sha256=row.get('weight_sha256'),
                solver_flagged=row.get('solver_flagged',False), json_sha256=sha256(meta),
                trace_sha256=sha256(trace), geometry='recorded qpos and qvel, mj_forward')
    return row, spec, arrays, stat


class Replay:
    def __init__(self, trial, stack):
        self.row, spec, self.arrays, self.stat = trial
        self.model, self.data, self.robot = build(spec)
        self.judge = Score(spec, self.model, self.data)
        assert self.arrays['qpos'].shape == (FRAMES,self.model.nq)
        assert self.arrays['qvel'].shape == (FRAMES,self.model.nv)
        assert self.arrays['action'].shape == self.arrays['state'].shape == (FRAMES,16)
        np.testing.assert_allclose(self.robot.state(self.data), self.arrays['state'][0], atol=2e-6, rtol=1e-6)
        self.renderer = stack.enter_context(mj.Renderer(self.model,height=312,width=416))
        self.metrics = self.arrays['metrics']
        self.status = [table_status(spec['task'],self.row,m) for m in self.metrics[1::2]]
        self.stat['off_table_frames'] = sum(s is not None for s in self.status)

    def set_step(self,k):
        d = self.data
        d.ctrl[:] = self.robot.controls(self.arrays['action'][k])
        d.qpos[:] = self.arrays['qpos'][k]
        d.qvel[:] = self.arrays['qvel'][k]
        d.time = (k+1)/FPS
        mj.mj_forward(self.model,d)
        measured = self.judge.observe(self.model,d)
        if not np.allclose(measured[:4], self.metrics[k,:4], atol=2e-6, rtol=1e-6):
            raise ValueError(f"Replay geometry differs from {self.stat['stem']} at step {k+1}")

    def frame(self,k):
        # Show the second of each pair of 30 Hz samples, including the true terminal state.
        self.set_step(k-1)
        self.set_step(k)
        self.renderer.update_scene(self.data,camera='detail')
        close = Image.fromarray(self.renderer.render().copy())
        self.renderer.update_scene(self.data,camera='overview')
        context = Image.fromarray(self.renderer.render().copy()).resize((132,99), Image.Resampling.LANCZOS)
        close.paste(context,(282,2))
        return close


def label(draw,x,y,text,size=18,bold=False,color=PAPER,anchor='lt',width=None):
    face = FONTS[size,bold]
    if width and draw.textlength(text,font=face)>width:
        raise ValueError(f'Caption exceeds {width} pixels: {text}')
    draw.text((x,y),text,font=face,fill=color,anchor=anchor)


def live_value(task, metrics, status):
    if status:
        return status
    if task == 'lever':
        value = np.degrees(metrics[0])
        return f'{0 if abs(value)<.05 else value:.1f}°'
    value = metrics[{'lift':3,'push':2}.get(task,0)]*1000
    return f'{0 if abs(value)<.05 else value:.1f} mm'


def draw_panel(canvas,draw,j,trial,i):
    x = 12 + j%2*632
    y = 70 + j//2*322
    k = 2*i+1
    canvas.paste(trial.frame(k),(x,y))
    row = trial.row
    task = row['task']
    _, metric_name, physical_name, key, unit = DETAILS[task]
    param = row[key]*1000 if task == 'lift' else row[key]
    metric = trial.metrics[k]
    status = trial.status[i]
    def note(offset,text,size=18,bold=False,color=MUTED):
        label(draw,x+428,y+offset,text,size,bold,color,width=198)
    note(5,'Nominal' if row['domain']=='nominal' else 'OOD',23,True,TEAL)
    note(37,ACTOR_NAMES[row['actor']],20,True,PAPER)
    note(79,physical_name)
    note(103,f'{param:g} {unit}'.strip(),19,False,PAPER)
    note(146,metric_name)
    note(172,live_value(task,metric,status),22,True,WARN if status else PAPER)
    pads = int(bool(metric[4]))+int(bool(metric[5]))
    note(211,f'Pads touching   {pads}/2',18,False,PAPER)
    note(253,'Final outcome *' if row.get('solver_flagged') else 'Final outcome')
    note(278,'Success' if row['success'] else 'Failure',23,True,PASSED if row['success'] else WARN)


def render_task(task):
    data = [read_trial(task,domain,actor) for actor in ACTORS for domain in ('nominal','ood')]
    if not args.archive_test:
        hashes = [row[3]['weight_sha256'] for row in data]
        assert hashes[0]==hashes[1] and hashes[2]==hashes[3] and hashes[0]!=hashes[2]
        for i in (0,1):
            assert data[i][0]['query_noise_seeds'] == data[i+2][0]['query_noise_seeds']
            assert data[i][0]['prompt'] == data[i+2][0]['prompt']
            np.testing.assert_array_equal(data[i][2]['state'][0],data[i+2][2]['state'][0])
    initial_observations = {
        data[i][0]['domain']: dict(
            same_initial_state=bool(np.array_equal(data[i][2]['state'][0],data[i+2][2]['state'][0])),
            same_observation_hash=data[i][0]['observation_sha256'][0] == data[i+2][0]['observation_sha256'][0],
            observation_hashes=[data[j][0]['observation_sha256'][0] for j in (i,i+2)])
        for i in (0,1)
    }
    dest = args.output/'videos'/f'{task}.mp4'
    tmp = dest.with_suffix('.inprogress.mp4')
    poster = args.output/'posters'/f'{task}.jpg'
    tmp_poster = poster.with_suffix('.inprogress.jpg')
    subtitle = f'L1 MuJoCo   /   Seed {SEED}'
    if args.archive_test:
        subtitle += '     ARCHIVE TEST ONLY     /     Base and PnP50'
    if any(row[0].get('solver_flagged') for row in data):
        subtitle += '     * Solver warning in this trial'
    with ExitStack() as stack:
        panels = [Replay(row,stack) for row in data]
        movie = stack.enter_context(av.open(str(tmp),'w',options={'movflags':'+faststart'}))
        track = movie.add_stream('libx264',rate=15)
        track.width,track.height = 1280,720
        track.pix_fmt = 'yuv420p'
        track.options = {'preset':'fast','crf':'17','threads':'3'}
        for i in range(FRAMES//2):
            canvas = Image.new('RGB',(1280,720),DARK)
            draw = ImageDraw.Draw(canvas)
            label(draw,12,10,DETAILS[task][0],28,True)
            label(draw,12,43,subtitle,18,color=MUTED)
            label(draw,1266,15,f'{(i+1)/15:4.2f} s',23,True,anchor='rt')
            for j,trial in enumerate(panels):
                draw_panel(canvas,draw,j,trial,i)
            if 2*i+2 == POSTER_STEP[task]:
                canvas.save(tmp_poster,quality=95)
            for packet in track.encode(av.VideoFrame.from_image(canvas)):
                movie.mux(packet)
        for packet in track.encode():
            movie.mux(packet)
    audit = check_video(tmp,panels)
    tmp.replace(dest)
    tmp_poster.replace(poster)
    result = dict(task=task, seed=SEED, archive_test=args.archive_test, format='H.264, yuv420p', fps=15,
                  duration_s=10, poster_sim_time_s=POSTER_STEP[task]/FPS, panels=[p.stat for p in panels],
                  initial_observations=initial_observations,
                  file_sha256=sha256(dest), poster_sha256=sha256(poster), **audit)
    (args.output/'audit'/f'{task}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(task,[(p['stem'],p['success'],p['off_table_frames']) for p in result['panels']],flush=True)


def check_video(path,panels):
    count = 0
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        assert stream.average_rate==15 and stream.codec_context.name=='h264'
        assert stream.width==1280 and stream.height==720 and stream.pix_fmt=='yuv420p'
        assert abs(float(stream.duration*stream.time_base)-10)<.001
        for i,frame in enumerate(movie.decode(video=0)):
            assert not frame.is_corrupt and abs(frame.time-i/15)<.001
            rgb=frame.to_ndarray(format='rgb24').astype('i2')
            for j,panel in enumerate(panels):
                tx,y = 440+j%2*632,70+j//2*322
                def warm(top):
                    red,green,blue = rgb[y+top:y+top+30,tx:tx+192].transpose(2,0,1)
                    return bool(np.sum((red>165)&(red-green>30)&(green>blue))>20)
                assert warm(172)==(panel.status[i] is not None), (path,j,i,'table status')
                assert warm(278)==(not panel.row['success']), (path,j,i,'final outcome')
                count+=1
    assert count==600
    return dict(verified_panel_frames=count,decoded_frames=count//4,checked_geometry_steps=FRAMES*4)


if __name__=='__main__':
    if args.archive_test and 'test' not in args.output.name.lower():
        parser.error('Archive tests require a clearly marked test folder')
    for sub in ('videos','posters','audit'):
        (args.output/sub).mkdir(parents=True,exist_ok=True)
    for task in args.tasks:
        render_task(task)
