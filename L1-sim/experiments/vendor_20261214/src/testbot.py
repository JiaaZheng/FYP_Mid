from tasks import *
from scene import build_scene
from expert import advance_frame
from pathlib import Path
import json, time, hashlib
m0,d0=build_scene(asset_dir=ASSETS)
results=[]
for t in PROMPTS:
    for dom,seed in [('nominal',610000+list(PROMPTS).index(t)*10000),('ood',91201)]:
        start=time.time()
        spec=layout(t,dom,seed)
        m,d,io=build(spec)
        assert m.nmesh==m0.nmesh and m.nmesh>0
        assert m.nq==(25 if t in ['lift','push'] else 19)
        for j in range(18):
            a=m.joint(j)
            b=m0.joint(a.name)
            for key in ('axis','pos','range','type'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        for i in range(m0.nbody):
            b=m0.body(i)
            if b.name in ('tray','cube','world',''):continue
            a=m.body(b.name)
            assert m.body_gravcomp[a.id]==m0.body_gravcomp[b.id]
            for key in ('mass','inertia','pos','quat'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        for k in ('actuator_gainprm','actuator_biasprm','actuator_forcerange','actuator_ctrlrange'):
            np.testing.assert_array_equal(getattr(m0,k),getattr(m,k))
        for k in CAMERAS:
            np.testing.assert_allclose(d.cam(k).xpos,d0.cam(k).xpos,atol=1e-11)
            np.testing.assert_allclose(d.cam(k).xmat,d0.cam(k).xmat,atol=1e-11)
        score=Score(spec,m,d)
        path=commands(spec,m,d,io)
        for i,a in enumerate(path):
            d.ctrl[:]=io.controls(a);advance_frame(m,d,i);v=score.observe(m,d)
        obs=dict(task=t,domain=dom,nmesh=m.nmesh,success=bool(score.passed()),peak=score.peak,maxdz=score.peak_z,last=v.tolist(),warning=bool(any(d.warning.number)),seconds=time.time()-start)
        results.append(obs)
        print(t,dom,obs['success'],round(score.peak,4),round(score.peak_z,4),np.round(v,4),round(obs['seconds'],2),flush=True)
(Path(os.environ['SIX_ROOT'])/'identity.json').write_text(json.dumps(dict(vendor=VENDOR,scene_sha256=hashlib.sha256(Path(__file__).with_name('scene.py').read_bytes()).hexdigest(),checked="arm bodies, joint axes and limits, actuator gains and limits, camera poses, mesh count vs original build_scene",tests=results),indent=2))
