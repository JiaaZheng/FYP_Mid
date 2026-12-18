from pathlib import Path
s=Path('src/tasks.py').read_text()
ref=Path('src/scene.py').read_text()
pnp=ref[ref.index('    root = ET.parse(asset_dir'):ref.index('    if shape is not None:')]
s=s[:s.index('def build(spec)')]+'''from scene import _at,_mount_wrist,_workspace,SIDES,SUBSTEPS
import os,hashlib
ASSETS=Path(os.environ.get("L1_ROOT","/path/to/L1-sim"))/"assets"/"xarm"
VENDOR="75ad9f5943691086ef92f5b70d07fe11899a8f9feec46e8d441dcd69b3934435"
def build(spec):
    asset_dir = ASSETS
    assert hashlib.sha256((asset_dir/"xarm_bimanual.xml").read_bytes()).hexdigest()==VENDOR
    # Same robot, actuators, cameras, floor and table as scene._template in the original pick task.
'''+pnp+'''    for name in ("tray","cube"):
        world.remove(world.find(f"body[@name='{name}']"))
    world.findall("light")[-2].set("diffuse",vec(spec["illumination"]))
    visual.set("dummy","0") if False else None
    node(visual,"global",offwidth="960",offheight="720")
    dark=".17 .22 .25 1"
'''+s[s.index('    node(world,"camera",name="overview"'):s.index('    geom(world,"table"')]+s[s.index('    task=spec["task"]; x,y='):]
s=s.replace('    visual.set("dummy","0") if False else None\n','').replace('d.body("left_hand")','d.body("xarm_left_hand")')
s=s.replace('range="0 .018",stiffness','range="0 .018",solreflimit=".007 1",solimplimit=".985 .998 .001",stiffness').replace('xyz+[0,0,-.014]','xyz+[0,0,-.004]')
Path('src/tasks.py').write_text(s)
for f in ['capture','verify_train']:
 p=Path('src/'+f+'.py')
 s=p.read_text().replace('510000','610000')
 if f=='capture':s=s.replace('manifest = dict(layout=spec,','manifest = dict(robot="xarm_bimanual.xml",vendor_sha256=__import__("tasks").VENDOR,layout=spec,')
 p.write_text(s)
