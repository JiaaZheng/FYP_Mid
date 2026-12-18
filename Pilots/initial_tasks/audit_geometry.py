"""Verify that encoded push/lift panels switch from numeric values to off-table status."""
import json
from pathlib import Path
import av
import numpy as np
from tasks import SEEDS,TABLE_Z
from summarize import table_status
from run import ROOT

def audit(root):
    result=[]
    for task in ("push","lift"):
        panels=[]
        for actor in ["expert","model"]:
            for domain in ["nominal","ood"]:
                stem=f"{task}_{domain}_{SEEDS[0]}_{actor}"
                row=json.loads((root/"raw"/f"{stem}.json").read_text())
                raw=np.load(root/"raw"/f"{stem}.npz")["metrics"]
                states=[table_status(task,row,v) for v in raw]
                h=.012 if task=="push" else .016
                radius=np.hypot(.019,h) if task=="push" else np.linalg.norm([.015,.015,h])
                full_below=np.where(h+.0001+raw[:,3]+radius<0)[0]
                outside=[i for i,k in enumerate(states) if k=="Off table"]
                panels.append(states[::2])
                result.append(dict(task=task,actor=actor,domain=domain,seed=SEEDS[0],
                    first_off_table_seconds=(outside[0]+1)/30 if outside else None,
                    first_fully_below_tabletop_seconds=(int(full_below[0])+1)/30 if len(full_below) else None,
                    status_video_frames=sum(x is not None for x in states[::2]),panel_frames=150))
        with av.open(str(root/"videos"/f"{task}.mp4")) as video:
            count=0
            for i,frame in enumerate(video.decode(video=0)):
                rgb=frame.to_ndarray(format="rgb24").astype("i2")
                for j,status in enumerate(panels):
                    x=440+(j%2)*632;y=192+(j//2)*322
                    r,g,b=rgb[y:y+29,x:x+190].transpose(2,0,1)
                    warm=np.sum((r>165)&(r-g>30)&(g>b))
                    if bool(warm>20)!=(status[i] is not None):
                        raise ValueError(f"Unexpected encoded status for {task} panel {j} frame {i}")
                count+=1
            assert count==150
    (root/"presentation_geometry.json").write_text(json.dumps(dict(verified_panel_frames=1200,panels=result),indent=2)+"\n")

if __name__=="__main__":
    audit(ROOT)
