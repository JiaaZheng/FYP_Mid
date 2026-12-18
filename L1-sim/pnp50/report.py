"""Build the benchmark report and an overview of every held-out rollout."""
import json
import math
from contextlib import ExitStack
from pathlib import Path
import av
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from collect import ROOT,write_json

FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

def label(r):
    if r["full_task_success"]:
        return "placed + home"
    if r["placed_at_end"]:
        return "placed"
    if r["contact_lift_m"]>=.04:
        return "lift only"
    if r["bilateral_contact_frames"]:
        return "contact only"
    return "no grasp"

def video(input_paths,output,columns,cell,labels,header,rows):
    width,height=cell
    title=34
    dims=(width*columns,title+rows*(height+28))
    font=ImageFont.truetype(FONT,15)
    with ExitStack() as stack:
        files=[stack.enter_context(av.open(str(p))) for p in input_paths]
        sources=[f.decode(video=0) for f in files]
        dest=stack.enter_context(av.open(str(output),"w",options={"movflags":"+faststart"}))
        stream=dest.add_stream("libx264",rate=15)
        stream.width,stream.height=dims
        stream.pix_fmt="yuv420p"
        stream.options={"crf":"18","preset":"fast","threads":"4"}
        n=0
        for frames in zip(*sources,strict=True):
            canvas=Image.new("RGB",dims,"#111923")
            draw=ImageDraw.Draw(canvas)
            draw.text((10,7),header,fill="white",font=font)
            for i,frame in enumerate(frames):
                x=(i%columns)*width
                y=title+(i//columns)*(height+28)
                image=frame.to_image().resize(cell,Image.Resampling.LANCZOS)
                canvas.paste(image,(x,y))
                draw.text((x+6,y+height+4),labels[i],fill="white",font=font)
            for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                dest.mux(packet)
            n+=1
        for packet in stream.encode():
            dest.mux(packet)
        if n!=330:
            raise ValueError(n)


def wilson(k,n):
    z=1.95996398454
    mid=(k/n+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(k*(n-k)/n**3+z*z/(4*n*n))/(1+z*z/n)
    return [mid-half,mid+half]


def main():
    base=ROOT/"evaluation_base"
    tuned=ROOT/"evaluation_tuned"
    b=json.loads((base/"summary.json").read_text())
    t=json.loads((tuned/"summary.json").read_text())
    assert [r["seed"] for r in b["results"]]==[r["seed"] for r in t["results"]]
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    results=t["results"]
    # Fixed all-trial order; same-seed comparison selects the first example at the best observed stage.
    def rank(r):
        return (r["full_task_success"],r["placed_at_end"],r["contact_lift_m"]>=.04,r["bilateral_contact_frames"]>0)
    chosen=max(results,key=rank)["slot"]
    video([base/f"{chosen:02d}.mp4",tuned/f"{chosen:02d}.mp4"],out/"comparison.mp4",2,(480,360),
          [f"Base  |  {label(b['results'][chosen])}",f"Fine-tuned  |  {label(results[chosen])}"],
          f"L1  |  Same held-out scene  |  {results[chosen]['object']}  |  seed {results[chosen]['seed']}",1)
    video([tuned/f"{i:02d}.mp4" for i in range(20)],out/"all_20.mp4",5,(256,192),
          [f"{r['slot']+1:02d}  {r['object']} | {label(r)}" for r in results],
          "Fine-tuned pi0.5  |  All 20 independent scenes  |  Same 22 s horizon",4)
    with av.open(str(out/"all_20.mp4")) as src:
        for i,frame in enumerate(src.decode(video=0)):
            if i==190:
                frame.to_image().save(out/"all_20.jpg",quality=90)
                break
    verification=json.loads((ROOT/"dataset_verification.json").read_text())
    train=json.loads((ROOT/"policy/config.json").read_text())
    losses=[json.loads(x) for x in (ROOT/"policy/loss.jsonl").read_text().splitlines()]
    counts={}
    for obj in sorted(set(r["object"] for r in results)):
        group=[r for r in results if r["object"]==obj]
        counts[obj]=dict(n=len(group),contact=sum(r["bilateral_contact_frames"]>0 for r in group),
                         lifted=sum(r["contact_lift_m"]>=.04 for r in group),
                         placed=sum(r["placed_at_end"] for r in group),complete=sum(r["full_task_success"] for r in group))
    write_json(out/"experiment.json",dict(dataset=verification,training=train,first_loss=losses[0],
               last_loss=losses[-1],comparison_slot=chosen,shape_counts=counts,
               full_task_wilson95=wilson(t["complete"],20),placed_wilson95=wilson(t["placed"],20),
               evaluation={"base":b,"tuned":t}))

if __name__=="__main__":
    main()
