"""Write exact-CFR camera streams from the lossless capture; align v3 episode offsets."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import os
from pathlib import Path
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from collect import ROOT,HEIGHT,WIDTH,write_json
from scene import CAMERAS,FPS
from record_demo import video_key

def encode(cam):
    root=ROOT/"lerobot"
    key=video_key(cam)
    dest=root/"videos"/key/"chunk-000/file-000.mp4"
    tmp=dest.with_name("encoding.mp4")
    with av.open(str(tmp),"w",options={"movflags":"+faststart"}) as out:
        stream=out.add_stream("libx264",rate=FPS)
        stream.width,stream.height=WIDTH,HEIGHT
        stream.pix_fmt="yuv420p"
        stream.options={"crf":"18","preset":"veryfast","threads":"3","bf":"0","g":"30"}
        for e in range(50):
            rgb=np.load(ROOT/"train"/f"{e:02d}"/f"{cam}.npy",mmap_mode="r")
            for i,img in enumerate(rgb):
                frame=av.VideoFrame.from_ndarray(img,format="rgb24")
                frame.pts,frame.time_base=e*469+i,Fraction(1,FPS)
                for packet in stream.encode(frame):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    n=0
    with av.open(str(tmp)) as inp:
        for i,frame in enumerate(inp.decode(video=0)):
            if frame.pts*frame.time_base!=Fraction(i,FPS):
                raise ValueError((cam,i))
            n+=1
    assert n==23450
    previous=ROOT/"diagnostics"/f"streaming-{cam}.mp4"
    if not previous.exists():
        os.link(dest,previous)
    tmp.replace(dest)
    return n

def main():
    diagnostics=ROOT/"diagnostics"
    diagnostics.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        counts=dict(zip(CAMERAS,pool.map(encode,CAMERAS)))
    path=ROOT/"lerobot/meta/episodes/chunk-000/file-000.parquet"
    backup=diagnostics/"streaming-episodes.parquet"
    if not backup.exists():
        os.link(path,backup)
    tab=pq.read_table(path)
    for cam in CAMERAS:
        for suffix,delta in [("from_timestamp",0),("to_timestamp",1)]:
            key=f"videos/{video_key(cam)}/{suffix}"
            field=tab.schema.field(key)
            values=(np.array(tab["episode_index"])+delta)*469/FPS
            tab=tab.set_column(tab.schema.get_field_index(key),field,pa.array(values,type=field.type))
    tmp=path.with_suffix(".new")
    pq.write_table(tab,tmp)
    tmp.replace(path)
    write_json(ROOT/"video_timestamps.json",dict(decoded_frames=counts,fps=FPS))

if __name__=="__main__":
    main()
