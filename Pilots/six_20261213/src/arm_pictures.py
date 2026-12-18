"""Render the delivered and reduced L1 from one aligned virtual camera at a recorded training pose."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tasks import build

WIDTH, HEIGHT = 2400, 1800
PAPER = (247,246,241)


def apply_pose(vendor, reduced, data):
    ref=mj.MjData(vendor)
    for side in ("left","right"):
        for i in range(1,8):
            name=f"xarm_{side}_joint{i}"
            ref.joint(name).qpos[:]=data.joint(name).qpos
        for i in (1,2):
            ref.joint(f"xarm_{side}_finger_joint{i}").qpos[:]=data.joint(f"{side}_finger_q{i}").qpos
    mj.mj_forward(vendor,ref)
    mj.mj_forward(reduced,data)
    errors={}
    for side in ("left","right"):
        expected=ref.body(f"xarm_{side}_hand")
        actual=data.body(f"{side}_hand")
        rotation=expected.xmat.reshape(3,3).T @ actual.xmat.reshape(3,3)
        translation=float(1000*np.linalg.norm(expected.xpos-actual.xpos))
        degrees=float(np.degrees(Rotation.from_matrix(rotation).magnitude()))
        if not (translation < .1 and degrees < .05):
            raise ValueError(f"Invalid {side} hand alignment: {translation} mm, {degrees} degrees")
        errors[side]=dict(origin_error_mm=translation,orientation_error_deg=degrees,
                          vendor_world_m=expected.xpos.tolist(),reduced_world_m=actual.xpos.tolist())
    return ref,errors


def setup(model, vendor):
    root=model.body("xarm_body_link0" if vendor else "torso").id
    bodies={root}
    for i in range(1,model.nbody):
        if model.body_parentid[i] in bodies:
            bodies.add(i)
    keep=np.isin(model.geom_bodyid,list(bodies))
    if vendor:
        # Hide collision hulls only where a display mesh exists on the same link.
        visual=(model.geom_contype==0) & (model.geom_conaffinity==0) & (model.geom_rgba[:,3]>0)
        mesh_visual=visual & (model.geom_type==mj.mjtGeom.mjGEOM_MESH)
        keep &= visual | ~np.isin(model.geom_bodyid,model.geom_bodyid[mesh_visual])
    model.geom_group[:]=np.where(keep,0,5)
    model.light_active[:]=False
    light=model.vis.headlight
    light.active=1
    light.ambient[:]=(.34,.35,.36)
    light.diffuse[:]=(.54,.54,.54)
    light.specular[:]=(.09,.09,.09)
    model.vis.global_.offwidth=WIDTH
    model.vis.global_.offheight=HEIGHT
    model.vis.global_.fovy=36.
    model.vis.quality.offsamples=0
    options=mj.MjvOption()
    options.geomgroup[:]=0
    options.geomgroup[0]=1
    options.sitegroup[:]=0
    options.tendongroup[:]=0
    options.flags[mj.mjtVisFlag.mjVIS_STATIC]=1
    return options,keep


def render(model,data,cam,vendor):
    options,keep=setup(model,vendor)
    renderer=mj.Renderer(model,height=HEIGHT,width=WIDTH)
    try:
        renderer.update_scene(data,camera=cam,scene_option=options)
        scene=renderer.scene
        for f in ("SHADOW","REFLECTION","FOG","HAZE","SKYBOX"):
            scene.flags[getattr(mj.mjtRndFlag,"mjRND_"+f)]=0
        # Identical directional key and rim lights on both models.
        for i,(direction,intensity) in enumerate([((-.45,.28,-.85),.36),((.63,-.58,-.52),.22)],1):
            l=scene.lights[i]
            l.type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
            l.headlight=0
            l.castshadow=0
            l.dir[:]=direction/np.linalg.norm(direction)
            l.diffuse[:]=intensity
            l.specular[:]=.08
            l.ambient[:]=0
            l.attenuation[:]=(1,0,0)
            l.texid=-1
        scene.nlight=3
        rgb=renderer.render().copy()
        renderer.enable_segmentation_rendering()
        labels=renderer.render().copy()
        fore=(labels[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)) & (labels[:,:,0]>=0)
        active=set(np.unique(labels[:,:,0][fore]).tolist())
        if not active or not active.issubset(set(np.flatnonzero(keep))):
            raise RuntimeError("Unexpected non-robot geometry in the view")
        rgb[~fore]=PAPER
        y,x=np.nonzero(fore)
        edges=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        if x.min()<2 or y.min()<2 or x.max()>=WIDTH-2 or y.max()>=HEIGHT-2:
            raise RuntimeError("Robot silhouette touches the initial viewport. Increase camera distance.")
        return Image.fromarray(rgb),edges,len(active)
    finally:
        renderer.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("vendor_xml",type=Path)
    p.add_argument("episode",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--frame",type=int,default=170)
    args=p.parse_args()
    meta=json.loads((args.episode/"manifest.json").read_text())
    if meta["split"]!="train" or not meta["result"]["success"]:
        raise ValueError("Expected a verified training trajectory")
    vendor=mj.MjModel.from_xml_path(str(args.vendor_xml.resolve()))
    model,data,io=build(meta["layout"])
    with np.load(args.episode/"trajectory.npz",allow_pickle=False) as z:
        data.qpos[:]=z["qpos"][args.frame]
        if not np.allclose(io.state(data),z["state"][args.frame],atol=1e-7,rtol=0):
            raise ValueError("Episode joint coordinates do not reproduce the recorded state")
    ref,errors=apply_pose(vendor,model,data)
    cam=mj.MjvCamera()
    cam.type=mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:]=(.115,0,.40)
    cam.azimuth=156.
    cam.elevation=-13.
    cam.distance=2.1
    rendered={"delivered":render(vendor,ref,cam,True),"reduced":render(model,data,cam,False)}
    # Use one bounding window for both renders to retain their relative scale.
    boxes=np.array([entry[1] for entry in rendered.values()])
    x0,y0=boxes[:,:2].min(axis=0)
    x1,y1=boxes[:,2:].max(axis=0)
    scale=int(np.ceil(1.12*max((x1-x0)/4,(y1-y0)/3)))
    x=int((x0+x1-4*scale)//2)
    y=int((y0+y1-3*scale)//2)
    crop=(x,y,x+4*scale,y+3*scale)
    if x<0 or y<0 or crop[2]>WIDTH or crop[3]>HEIGHT:
        raise RuntimeError("The common crop exceeds the source image")
    args.output.mkdir(parents=True,exist_ok=True)
    records={}
    for name,(img,box,ngeoms) in rendered.items():
        target=args.output/(name+".png")
        img.crop(crop).resize((1280,960),Image.Resampling.LANCZOS).save(target)
        records[name]=dict(projected_bounds=box,visible_robot_geoms=ngeoms,
                           png_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    info=dict(task=meta["layout"]["task"],seed=meta["layout"]["seed"],frame=args.frame,
              state=io.state(data).tolist(),camera=dict(lookat=cam.lookat.tolist(),azimuth=cam.azimuth,
              elevation=cam.elevation,distance=cam.distance,fovy=36),crop=crop,background=PAPER,
              alignment=errors,images=records,vendor_xml_sha256=hashlib.sha256(args.vendor_xml.read_bytes()).hexdigest())
    (args.output/"alignment.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(json.dumps(errors))


if __name__=="__main__":
    main()
