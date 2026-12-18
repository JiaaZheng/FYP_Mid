"""Serve the fine-tuned action expert over localhost using the validated base artifact."""
import argparse
import hashlib
import json
import numpy as np
import torch
from safetensors.torch import load_file
from pi05_runtime import serve
from learn import RUN, SEED, TASK, fit_stats, action_parameters, load_policy, make_batch, physical

class Deployed:
    def __init__(self, untrained=False):
        self.base=load_policy()
        if untrained:
            self.stats=fit_stats()
            self.info=dict(model_id="local/pi05-base-matched", revision=self.base.info["revision"],
                           checkpoint_sha256=self.base.info["sha256"],task_specific_training=False,
                           normalization="same train-only state/action calibration as tuned policy")
            self.reset()
            return
        self.config=json.loads((RUN/"config.json").read_text())
        path=RUN/"expert.safetensors"
        with path.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        delta=load_file(str(path))
        params=action_parameters(self.base.policy)
        if set(delta)!=set(params) or self.config["step"]!=1800:
            raise ValueError("Incomplete fine-tuned checkpoint")
        for name,p in params.items():
            if p.shape!=delta[name].shape:
                raise ValueError(name)
            p.data.copy_(delta[name])
        self.base.policy.eval()
        self.stats=self.config["stats"]
        self.info=dict(model_id="local/l1-pnp50-pi05",revision=self.config["revision"],step=self.config["step"],
                       checkpoint_sha256=sha,inputs="3 RGB cameras, joint state, task prompt",
                       task_specific_training=True,train_episodes=50,action="physical absolute joint/finger targets")
        self.reset()

    def reset(self):
        self.base.reset()
        self.calls=0

    @torch.inference_mode()
    def infer(self,obs):
        inputs={key:obs[key] for key in ["head","left_wrist","right_wrist"]}
        if str(obs["task"].item())!=TASK:
            raise ValueError("This checkpoint is evaluated with its training task")
        batched=obs["state"].ndim==2
        states=obs["state"] if batched else obs["state"][None,:]
        rgbs=inputs if batched else {k:v[None,:] for k,v in inputs.items()}
        batch=make_batch(self.base,self.stats,states,rgbs)
        out=self.base.policy.predict_action_chunk(batch)[:,:,:16].float().cpu().numpy()
        actions=physical(out,self.stats["action"])
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite action")
        self.calls+=1
        return actions if batched else actions[0]

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--port",default=18786,type=int)
    ap.add_argument("--untrained",action="store_true")
    args=ap.parse_args()
    serve(Deployed(args.untrained),args.port)
