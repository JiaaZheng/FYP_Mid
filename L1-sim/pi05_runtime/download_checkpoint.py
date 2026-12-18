"""Download the pinned official artifact with resumable validated byte ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, os, time
import requests
URL="https://huggingface.co/lerobot/pi05_base/resolve/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0/model.safetensors"
SIZE=14467165872
HASH="0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
dest=Path("checkpoint/model.safetensors")
part=dest.with_suffix(".safetensors.part")
marks=Path("checkpoint/download-progress")
marks.mkdir(exist_ok=True)
prefix=marks/"prefix"
if not prefix.exists():
    prefix.write_text(str(part.stat().st_size if part.exists() else 0))
start=int(prefix.read_text())
fd=os.open(part,os.O_RDWR|os.O_CREAT)
block=64*1024**2
def fetch(span):
    left,right=span
    done=marks/str(left)
    if done.exists(): return
    for attempt in range(8):
        try:
            with requests.get(URL+"?segment="+str(left),headers={"Range": f"bytes={left}-{right}"},stream=True,timeout=(25,80)) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {left}-{right}/{SIZE}":
                    raise ValueError("Invalid byte range: "+str(response.headers.get("Content-Range")))
                offset=left
                for chunk in response.iter_content(1024**2):
                    if os.pwrite(fd,chunk,offset) != len(chunk): raise OSError("short write")
                    offset+=len(chunk)
                if offset != right+1: raise OSError("Incomplete segment")
                done.touch()
                return
        except Exception as exc:
            print(left,attempt,exc,flush=True)
            if attempt==7: raise
            time.sleep(min(2**attempt,10))
spans=[(left,min(left+block,SIZE)-1) for left in range(start,SIZE,block)]
with ThreadPoolExecutor(max_workers=12) as pool:
    for _ in pool.map(fetch,spans): pass
os.fsync(fd)
os.close(fd)
with part.open("rb") as stream:
    digest=hashlib.file_digest(stream,"sha256").hexdigest()
if digest!=HASH: raise ValueError("Weight sha256 mismatch: "+digest)
part.replace(dest)
Path("checkpoint/sha256.txt").write_text(digest+"  model.safetensors"+chr(10))
print("Verified",dest,dest.stat().st_size,flush=True)
