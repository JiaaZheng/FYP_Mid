"""Show one unannotated training trajectory per shape with its three policy views."""
import json
import av
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from collect import ROOT,HEIGHT,WIDTH
from scene import CAMERAS
from report import FONT

def main():
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    paths=[ROOT/"train"/f"{i:02d}" for i in range(5)]
    names=[json.loads((p/"manifest.json").read_text())["layout"]["object"] for p in paths]
    imgs=[{cam:np.load(p/f"{cam}.npy",mmap_mode="r") for cam in CAMERAS} for p in paths]
    width=WIDTH*5
    height=3*(HEIGHT+22)+32
    font=ImageFont.truetype(FONT,15)
    with av.open(str(out/"training_examples.mp4"),"w",options={"movflags":"+faststart"}) as dest:
        st=dest.add_stream("libx264",rate=30)
        st.width,st.height=width,height
        st.pix_fmt="yuv420p"
        st.options={"crf":"18","threads":"3","preset":"fast"}
        for i in range(469):
            canvas=Image.new("RGB",(width,height),"#111923")
            draw=ImageDraw.Draw(canvas)
            draw.text((8,6),"L1 expert demonstrations  |  One example per shape  |  30 Hz",font=font,fill="white")
            for j,episode in enumerate(imgs):
                for k,cam in enumerate(CAMERAS):
                    x,y=j*WIDTH,32+k*(HEIGHT+22)
                    draw.text((x+5,y+1),f"{names[j]}  |  {cam.replace('_',' ')}",font=font,fill="white")
                    canvas.paste(Image.fromarray(episode[cam][i]),(x,y+22))
            for packet in st.encode(av.VideoFrame.from_image(canvas)):
                dest.mux(packet)
        for packet in st.encode():
            dest.mux(packet)
if __name__=="__main__":
    main()
