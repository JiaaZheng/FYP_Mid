"""Validate raw rollouts and build one four-panel comparison video per task."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from contextlib import ExitStack
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tasks import PROMPTS,SEEDS,FRAMES,TABLE_Z,layout
from policy import VERSION,WEIGHT_SHA
from run import ROOT

NAMES={"button":("Press and release","按压并释放弹簧按钮"),"drawer":("Open the drawer","抓握把手并拉开抽屉"),
       "lever":("Turn the lever","逆时针转动拨杆"),"push":("Push across the line","沿桌面推圆盘过线"),
       "lift":("Lift and hold","垂直举起并保持方块")}
SPEC={
 "button":("按压时右指垫接触，按钮行程 ≥8 mm。结束时脱离，复位误差 <2 mm，保持 0.5 s","弹簧刚度 90 → 180 N/m","button travel","mm"),
 "drawer":("双指曾同时接触把手。结束时松手且抽屉打开 ≥45 mm，保持 0.5 s","滑轨阻尼 2.0 → 4.5 N·s/m","drawer opening","mm"),
 "lever":("指垫曾接触旋钮。结束时松手且逆时针角度 ≥48°，保持 0.5 s","转轴阻尼 0.009 → 0.022 N·m·s/rad","lever angle","deg"),
 "push":("指垫曾接触圆盘，全程抬高 <10 mm。结束时圆心前移 ≥50 mm、横向偏差 ≤25 mm、高度偏差 <4 mm、速度 <10 mm/s 且已脱手，保持 0.5 s","圆盘滑动摩擦系数 0.38 → 0.85","forward travel","mm"),
 "lift":("结束时连续 1 s 双指夹持，物体抬高 ≥50 mm 且水平偏离起点 ≤35 mm","方块质量 35 → 70 g","height gain","mm")}
def font(size,bold=False):
    for f in (("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if Path(f).exists(): return ImageFont.truetype(f,size)
    return ImageFont.load_default(size=size)
FONTS={i:font(i) for i in (13,15,19,23,28)}
def table_status(task, row, metric):
    """Classify an entire free object using a conservative, rotation-invariant sphere."""
    if task not in ("push", "lift"):
        return None
    if task == "push":
        half_height = .012
        radius = np.hypot(.019, half_height)
    else:
        half_height = .016
        radius = np.linalg.norm([.015, .015, half_height])
    # Initial geom center follows tasks.build; metric[1:4] is its world displacement.
    x, y = np.asarray(row["origin_xy"]) + metric[1:3]
    z = TABLE_Z + half_height + .0001 + metric[3]
    if x + radius < .225 or x - radius > .825 or y + radius < -.45 or y - radius > .45:
        return "Off table"
    if z + radius < TABLE_Z:
        return "Below tabletop"
    return None


def montage(task,root,refresh=False):
    target=root/"videos";target.mkdir(exist_ok=True)
    poster=root/"posters";poster.mkdir(exist_ok=True)
    out=target/f"{task}.mp4"
    order=[(actor,domain) for actor in ("expert","model") for domain in ("nominal","ood")]
    stems=[f"{task}_{domain}_{SEEDS[0]}_{actor}" for actor,domain in order]
    if any(not (root/"raw"/f"{s}.json").exists() for s in stems): return
    if out.exists() and (poster/f"{task}.jpg").exists() and not refresh: return
    rows=[json.loads((root/"raw"/f"{s}.json").read_text()) for s in stems]
    metrics=[np.load(root/"raw"/f"{s}.npz")["metrics"] for s in stems]
    temp=out.with_suffix(".building.mp4")
    with ExitStack() as stack:
        src=[stack.enter_context(av.open(str(root/"clips"/f"{s}.mp4"))).decode(video=0) for s in stems]
        dest=stack.enter_context(av.open(str(temp),"w",options={"movflags":"+faststart"}))
        st=dest.add_stream("libx264",rate=15);st.width=1280;st.height=720;st.pix_fmt="yuv420p"
        st.options={"preset":"fast","crf":"18","threads":"3"}
        total=0
        for i,frames in enumerate(zip(*src,strict=True)):
            canvas=Image.new("RGB",(1280,720),"#101920");draw=ImageDraw.Draw(canvas)
            draw.text((14,8),NAMES[task][0],font=FONTS[28],fill="#f1f6f6")
            draw.text((14,43),"L1 MuJoCo   /   paired scene seed 91201",font=FONTS[15],fill="#b9cace")
            draw.text((943,17),f"Policy: pi0.5 base (MLX 4-bit)     {i/15:4.1f} s",font=FONTS[15],fill="#e3edee")
            for j,frame in enumerate(frames):
                x=12+(j%2)*632;y=70+(j//2)*322
                canvas.paste(frame.to_image(),(x,y))
                tx=x+428
                row=rows[j];v=metrics[j][2*i]
                draw.text((tx,y+4),("NOMINAL" if j%2==0 else "OOD"),font=FONTS[23],fill="#8adcd2")
                draw.text((tx,y+41),"Scripted expert" if j<2 else "Closed-loop policy",font=FONTS[19],fill="white")
                draw.text((tx,y+101),SPEC[task][2],font=FONTS[15],fill="#b9cace")
                value=(np.rad2deg(v[0]) if task=="lever" else (v[2] if task=="push" else v[3] if task=="lift" else v[0])*1000)
                status=table_status(task,row,v)
                display=status if status else f"{value:.1f} {SPEC[task][3]}"
                draw.text((tx,y+122),display,font=FONTS[23],fill="#ffb69f" if status else "white")
                draw.text((tx,y+170),f"Finger contact: {'yes' if v[4] else 'no'}",font=FONTS[15],fill="#d1dfe0")
                draw.text((tx,y+194),f"Goal held: {v[6]/30:.1f} s",font=FONTS[15],fill="#d1dfe0")
                draw.text((tx,y+253),"Episode outcome",font=FONTS[13],fill="#b9cace")
                draw.text((tx,y+272),"SUCCESS" if row["success"] else "FAILURE",font=FONTS[19],
                          fill="#84d799" if row["success"] else "#ffb69f")
            if i==74: canvas.save(poster/f"{task}.jpg",quality=91)
            for packet in st.encode(av.VideoFrame.from_image(canvas)):dest.mux(packet)
            total+=1
        for packet in st.encode():dest.mux(packet)
        assert total==150
    with av.open(str(temp)) as media:
        assert sum(1 for _ in media.decode(video=0))==150
    temp.replace(out)
def read_rows(root):
    rows={}
    for p in sorted((root/"raw").glob("*.json")):
        r=json.loads(p.read_text())
        key=tuple(r[k] for k in ["task","actor","domain","seed"])
        assert key not in rows
        tr=np.load(root/"raw"/r["trace"]);v=tr["metrics"]
        assert tr["state"].shape==tr["action"].shape==(FRAMES,16) and v.shape==(FRAMES,7)
        for a in tr.values(): assert np.isfinite(a).all()
        assert r["success"]==bool(v[-1,6]>=(30 if r["task"]=="lift" else 15))
        spec=layout(r["task"],r["domain"],r["seed"])
        assert all(r[k]==val for k,val in spec.items())
        if r["actor"]=="model":
            assert r["policy"]==VERSION and r["weight_sha256"]==WEIGHT_SHA
            assert len(r["observation_sha256"])==len(r["query_noise_seeds"])==10
        else: assert not r["observation_sha256"]
        rows[key]=r
    return rows
def summary(root):
    rows=read_rows(root)
    expected={(t,a,d,s) for t in PROMPTS for a in ["expert","model"] for d in ["nominal","ood"] for s in SEEDS}
    assert set(rows)==expected, f"{len(expected-set(rows))} outstanding trials"
    out=[]
    for task in PROMPTS:
        for actor in ("model","expert"):
            for domain in ("nominal","ood"):
                subset=[rows[(task,actor,domain,s)] for s in SEEDS]
                out.append(dict(task=task,actor=actor,domain=domain,successes=sum(r["success"] for r in subset),
                         total=len(subset),seeds=" ".join(map(str,SEEDS)),policy=subset[0]["policy"]))
    with (root/"scores.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
    with (root/"episodes.jsonl").open("w") as f:
        for r in rows.values(): f.write(json.dumps(r)+"\n")
    return out
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=ROOT)
    ap.add_argument("--complete",action="store_true")
    ap.add_argument("--refresh",choices=list(PROMPTS),nargs="+",default=[])
    args=ap.parse_args()
    for task in PROMPTS: montage(task,args.output,refresh=task in args.refresh)
    if args.complete: summary(args.output)
