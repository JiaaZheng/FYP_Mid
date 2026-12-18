"""Post-hoc example: only layout where both trained policies placed in both lights."""
import os,sys,json,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import av, mujoco as mj
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(os.environ['SIX_ROOT'])
L1=Path(os.environ['L1_ROOT'])
sys.path.insert(0,str(L1))
from scene import build_scene
from expert import RobotIO, ObjectChecks, advance_frame
paths=[L1/'experiments/transfer_20261213/light',ROOT/'pick/multi']
out=ROOT/'retention'
out.mkdir(exist_ok=True)
def meta(p,d,i):return json.loads((p/f'{d}_{i:02d}.json').read_text())
valid=[i for i in range(20) if all(meta(p,d,i)['placed'] for d in ['nominal','dim'] for p in paths)]
assert valid==[16]
original=meta(paths[0],'nominal',16)
size=(1280,720)
@lru_cache(None)
def font(n,bold):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
def text(draw,x,y,t,n=22,b=True,fg='#F5F7F6'):
    draw.text((x,y),t,font=font(n,b),fill=fg)
class Case:
    def __init__(self,p,label):
        self.record=meta(p,'nominal',16)
        assert self.record['layout']==original['layout'] and self.record['obs_hash'][0]==original['obs_hash'][0]
        self.p=p/'nominal_16.npz'
        self.sa=np.load(self.p)['state_action']
        self.m,self.d=build_scene(layout=self.record['layout'])
        self.io=RobotIO(self.m)
        self.check=ObjectChecks(self.m,self.d)
        self.home=self.io.state(self.d)
        self.streak=0
        self.max_error=0
        self.label=label
        self.renderer=mj.Renderer(self.m,480,624)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:]=[.32,-.221,.46]
        self.cam.azimuth=154
        self.cam.elevation=-27
        self.cam.distance=.75
    def advance(self,f):
        e=float(np.max(abs(self.io.state(self.d).astype('f4')-self.sa[f,:16])))
        self.max_error=max(self.max_error,e)
        assert e<1e-5,(self.label,f,e)
        self.d.ctrl[:]=self.io.controls(self.sa[f,16:])
        advance_frame(self.m,self.d,f)
        assert not any(w.number for w in self.d.warning) and abs(self.d.time-(f+1)/30)<1e-6
        self.check.observe(self.m,self.d,'release')
        err=abs(self.io.state(self.d)-self.home)
        self.joints=float(np.max(np.delete(err,[7,15])))
        self.fingers=float(np.max(err[[7,15]]))
        self.placed=self.check.stable_frames>=15 and self.check.held_lift>=.04
        self.streak=self.streak+1 if self.check.stable_frames>=15 and self.joints<=.05 and self.fingers<=.003 else 0
    def draw(self,frame,d,x):
        self.renderer.update_scene(self.d,camera=self.cam)
        frame.paste(Image.fromarray(self.renderer.render()),(x,94))
        text(d,x+6,50,self.label,26)
        status='Placed and home' if self.placed and self.streak>=15 else ('Placed, outside home tolerance' if self.placed else 'In progress')
        text(d,x+6,588,status,25,True,'#80E6CC' if self.placed and self.streak>=15 else '#FFDB98')
        text(d,x+6,629,f'Arm error   {self.joints:.3f} rad     Gripper error   {self.fingers*1000:.1f} mm',20,False)
    def finish(self):
        self.renderer.close()
        r=self.check.result(self.d)
        assert r['success']==self.record['placed'] and self.streak==self.record['home_streak']
        assert self.record['completed']==bool(r['success'] and self.streak>=15)
        return dict(policy=self.label,weight=self.record.get('weight_sha256',json.loads((paths[0]/'protocol.json').read_text())['checkpoint']['checkpoint_sha256']),
            record_sha256=hashlib.sha256(self.p.read_bytes()).hexdigest(),max_replay_state_delta=self.max_error,
            home_streak=self.streak,final_joint_error_rad=self.joints,final_finger_error_mm=self.fingers*1000,
            stable_placement=r['success'],completed=self.record['completed'])
cases=[Case(p,name) for p,name in zip(paths,['Grasp only','Six tasks'])]
tmp=out/'candidate.mp4'
with av.open(str(tmp),'w') as mov:
    stream=mov.add_stream('libx264',rate=15)
    stream.width,stream.height=size
    stream.pix_fmt='yuv420p'
    stream.options={'crf':'18','preset':'fast','threads':'3'}
    for f in range(660):
        for c in cases:c.advance(f)
        if f%2==0:continue
        frame=Image.new('RGB',size,'#102B34')
        draw=ImageDraw.Draw(frame)
        text(draw,16,10,'L1   /   Original lighting   /   Layout 16   /   Brick',20,False,'#9BE1D6')
        text(draw,1128,10,f'{(f+1)/30:05.2f} s',20)
        for c,x in zip(cases,[10,646]):c.draw(frame,draw,x)
        text(draw,16,675,'Return requires stable placement and 0.5 s within 0.05 rad at every arm joint and 3 mm at each gripper.',19,False,'#C7DDDB')
        if f in [179,401,599,659]:frame.save(out/f'frame_{f}.jpg',quality=94)
        for pkt in stream.encode(av.VideoFrame.from_image(frame)):mov.mux(pkt)
    for pkt in stream.encode():mov.mux(pkt)
audit=dict(selection='illustrative post hoc, only slot where both adapted policies placed stably under both lighting conditions',
           slot=16,seed=original['layout']['seed'],light='nominal',Hz=30,frames_per_trial=660,video_fps=15,
           results=[c.finish() for c in cases])
with av.open(str(tmp)) as mov:assert sum(1 for _ in mov.decode(video=0))==330
tmp.replace(out/'pick_place.mp4')
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit)
