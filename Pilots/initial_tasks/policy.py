"""Local MLX inference from the released quantized PI05 base with three camera prefixes."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from tasks import CAMERAS

WEIGHT_SHA="ff8bf110ed61224bd3d1500244787c84043bae38d673777e91023c256f1771bc"
TOKEN_SHA="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
VERSION="mohan007/pi05-mlx-4bit@d66b7b6db97b19e0211d95cfbb5a626837d3a4f7"
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

class Policy:
    def __init__(self,folder):
        import mlx.core as mx
        import mlx.nn as nn
        import sentencepiece
        from mlx_pi05.model import PI05
        w=folder/"pi05_mlx_4bit.npz"; tok=folder/"tokenizer.model"
        assert digest(w)==WEIGHT_SHA and digest(tok)==TOKEN_SHA
        self.tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(tok))
        self.stats=json.loads(Path(__file__).with_name("pnp50_calibration.json").read_text())
        self.model=PI05()
        weights=mx.load(str(w))
        # Only replace matrices that the distributed checkpoint actually quantized.
        nn.quantize(self.model,group_size=64,bits=4,
                    class_predicate=lambda path,mod: isinstance(mod,nn.Linear) and path+".scales" in weights)
        self.model.load_weights(list(weights.items()),strict=True)
        mx.eval(self.model.parameters())
        self.model.eval()
        self.mx=mx

    def observe(self,rgbs,state,prompt,seed):
        mx=self.mx
        s=self.stats["state"]
        norm=np.clip((state-np.asarray(s["center"]))/np.maximum(s["scale"],1e-8),-1,1)
        bins=np.digitize(np.pad(norm,(0,16)),np.linspace(-1,1,257)[:-1])-1
        text=f"Task: {prompt}, State: {' '.join(map(str,bins))};\nAction: "
        ids=self.tokenizer.encode(text,add_bos=True)
        # One sample per call. Drop masked padding tokens, retain every real token.
        images=[]
        for name in CAMERAS:
            image=Image.new("RGB",(224,224))
            image.paste(Image.fromarray(rgbs[name]),(0,28))
            images.append(np.asarray(image).transpose(2,0,1))
        pixels=mx.array(np.stack(images)).astype(mx.float16)/127.5-1
        visual=self.model._embed_image(pixels).reshape(1,-1,2048)
        lang=self.model.embed_tokens(mx.array([ids]))*math.sqrt(2048)
        prefix=mx.concatenate([visual,lang],axis=1).astype(mx.float16)
        _,cache=self.model.vlm(prefix,mask=None,cache=None)
        mx.eval(cache)
        mx.random.seed(seed)
        action=mx.random.normal((1,50,32)).astype(mx.float32)
        for step in range(10):
            time=mx.array([1-step/10],dtype=mx.float32)
            velocity=self.model.denoise_step(action.astype(mx.float16),time,cache)
            action=action-.1*velocity
            mx.eval(action)
        normalized=np.array(action)[0,:,:16]
        if not np.isfinite(normalized).all():
            raise FloatingPointError("non-finite PI05 output")
        a=self.stats["action"]
        return (np.array(a["center"])+np.clip(normalized,-1,1)*np.array(a["scale"])).astype("f4")
