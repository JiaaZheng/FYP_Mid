"""Fine-tune the π0.5 action expert with its frozen three-view PaliGemma prefix."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from transformers.cache_utils import DynamicCache
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from collect import ROOT, TASK, write_json
from pi05_runtime import BasePolicy, MODEL_VIEWS, REVISION

RUNTIME = ROOT.parents[1] / "pi05_runtime"
SEED = 4107
STRIDE = 8
STEPS = 1800
BATCH = 12
RUN = ROOT / "policy"
CACHE = ROOT / "prefix"
CAM_KEYS = tuple(MODEL_VIEWS)


def fit_stats():
    if len(list((ROOT/"train").glob("[0-9][0-9]/manifest.json"))) != 50:
        raise ValueError("All 50 successful training episodes required")
    all_values = {name:[] for name in ("state","action")}
    for slot in range(50):
        ep = ROOT/"train"/f"{slot:02d}"
        assert json.loads((ep/"manifest.json").read_text())["result"]["success"]
        with np.load(ep/"trajectory.npz") as trajectory:
            for name, values in all_values.items():
                values.append(trajectory[name])
    metadata = {}
    for name, values in all_values.items():
        values = np.concatenate(values)
        lo, hi = np.quantile(values, [0.,1.], axis=0)
        half = (hi-lo)/2
        if name=="state":
            half = np.maximum(half, np.tile([.025]*7+[.0015], 2))
        metadata[name] = dict(center=((hi+lo)/2).tolist(), scale=half.tolist())
    return metadata


def normalize(x, stat):
    scale = np.asarray(stat["scale"],dtype="f4")
    return np.clip((x-np.array(stat["center"],dtype="f4"))/np.where(scale>1e-8,scale,1),-1,1)


def physical(x, stat):
    return np.asarray(stat["center"],dtype="f4")+np.clip(x,-1,1)*np.asarray(stat["scale"],dtype="f4")


def make_batch(base, stats, states, rgbs):
    normalized = np.pad(normalize(states,stats["state"]), ((0,0),(0,16)))
    discrete = np.digitize(normalized,np.linspace(-1,1,257)[:-1])-1
    prompts = [f"Task: {TASK}, State: {' '.join(map(str,row))};\nAction: " for row in discrete]
    tokens = base.tokenizer.encode(prompts,add_bos=True)
    length = base.policy.config.tokenizer_max_length
    if max(map(len,tokens))>length:
        raise ValueError("State text truncated")
    batch = {OBS_LANGUAGE_TOKENS:torch.tensor([ids+[0]*(length-len(ids)) for ids in tokens], device="cuda"),
             OBS_LANGUAGE_ATTENTION_MASK:torch.arange(length,device="cuda")[None,:]<torch.tensor(list(map(len,tokens)),device="cuda")[:,None]}
    for cam, view in MODEL_VIEWS.items():
        batch[f"observation.images.{view}"] = torch.from_numpy(rgbs[cam]).to("cuda").permute(0,3,1,2).float()/255
    return batch


@torch.no_grad()
def prefix(base,batch):
    policy = base.policy
    m = policy.model
    images,img_masks = policy._preprocess_images(batch)
    embs,pad,att = m.embed_prefix(images,img_masks,batch[OBS_LANGUAGE_TOKENS],batch[OBS_LANGUAGE_ATTENTION_MASK])
    m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _,kv = m.paligemma_with_expert.forward(attention_mask=m._prepare_attention_masks_4d(make_att_2d_masks(pad,att)),
                position_ids=pad.cumsum(1)-1, inputs_embeds=[embs,None], use_cache=True)
    return pad,kv


def cache_episode(base, stats, slot):
    output = CACHE/f"{slot:02d}.pt"
    if output.exists():
        return
    ep = ROOT/"train"/f"{slot:02d}"
    rgb = {c:np.load(ep/f"{c}.npy",mmap_mode="r") for c in CAM_KEYS}
    traj = np.load(ep/"trajectory.npz")
    frames = np.arange(slot%STRIDE,len(traj["action"]),STRIDE)
    chunks = np.minimum(frames[:,None]+np.arange(50)[None,:], len(traj["action"])-1)
    target = np.pad(normalize(traj["action"][chunks],stats["action"]), ((0,0),(0,0),(0,16)))
    cached,pads = [],[]
    for start in range(0,len(frames),6):
        rows=frames[start:start+6]
        batch=make_batch(base,stats,traj["state"][rows],{c:v[rows] for c,v in rgb.items()})
        pad,kv=prefix(base,batch)
        # [batch,layer,key/value,head,token,head_dim], as in the installed checkpoint.
        pair=torch.stack([torch.stack([k,v],dim=1) for k,v in kv.to_legacy_cache()],dim=1)
        cached.append(pair.cpu().contiguous())
        pads.append(pad.cpu())
    temp=output.with_suffix(".partial")
    torch.save(dict(kv=torch.cat(cached),pad=torch.cat(pads),target=torch.from_numpy(target),frames=frames.tolist()),temp)
    temp.replace(output)
    print("cached",slot,len(frames),flush=True)


def action_parameters(policy):
    return {n:p for n,p in policy.named_parameters() if
            n.startswith(("model.paligemma_with_expert.gemma_expert.","model.action_in_proj.",
                          "model.action_out_proj.","model.time_mlp_"))}


def load_policy():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    base=BasePolicy(RUNTIME,SEED)
    return base


def checkpoint(params, step, stats, count):
    artifact=RUN/"expert.safetensors"
    temp=artifact.with_suffix(".partial")
    save_file({n:p.detach().cpu().contiguous() for n,p in params.items()},str(temp))
    temp.replace(artifact)
    write_json(RUN/"config.json",dict(revision=REVISION,seed=SEED,step=step,
               train_episodes=50,training_contexts=count,chunk=50,replan=20,
               trainable_parameters=sum(p.numel() for p in params.values()),batch=BATCH,stats=stats,
               method="Frozen PaliGemma; full action expert, time MLP and action projections; flow matching",
               task=TASK))


def train(base,stats):
    cache=[torch.load(CACHE/f"{slot:02d}.pt",mmap=True,weights_only=True,map_location="cpu") for slot in range(50)]
    ends=np.cumsum([len(x["pad"]) for x in cache])
    policy=base.policy
    policy.requires_grad_(False)
    params=action_parameters(policy)
    for p in params.values():
        p.data=p.data.float()
        p.requires_grad_(True)
    m=policy.model
    m.paligemma_with_expert.gemma_expert.train()
    opt=torch.optim.AdamW(params.values(),lr=5e-5,betas=(.9,.95),weight_decay=.01,fused=True)
    rng=np.random.default_rng(SEED)
    window=[]
    with (RUN/"loss.jsonl").open("w",buffering=1) as log:
        for step in range(1,STEPS+1):
            sel=rng.integers(0,int(ends[-1]),size=BATCH)
            episodes=np.searchsorted(ends,sel,side="right")
            offsets=sel-np.r_[0,ends][episodes]
            def gather(key):
                return torch.stack([cache[e][key][f] for e,f in zip(episodes,offsets)]).to("cuda")
            kv=gather("kv")
            layers=tuple((kv[:,i,0],kv[:,i,1]) for i in range(kv.shape[1]))
            past=DynamicCache.from_legacy_cache(layers)
            pad,actions=gather("pad"),gather("target")
            t=m.sample_time(BATCH,"cuda")
            noise=m.sample_noise(actions.shape,"cuda")
            xt=t[:,None,None]*noise+(1-t[:,None,None])*actions
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=m.denoise_step(pad,past,xt,t)
            loss=torch.nn.functional.mse_loss(pred.float(),noise-actions)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
            frac=max(0,(step-90)/(STEPS-90))
            lr=5e-5*min(1.,step/90)*(.1+.9*(1+math.cos(math.pi*frac))/2)
            opt.param_groups[0]["lr"]=lr
            opt.step()
            window.append(loss.item())
            if step==1 or step%25==0:
                row=dict(step=step,loss=float(np.mean(window)),lr=lr,grad_norm=norm.item(),time=time.time())
                print(json.dumps(row),file=log)
                print(row,flush=True)
                window=[]
        checkpoint(params,STEPS,stats,int(ends[-1]))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["cache","train"])
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--stride",type=int,default=1)
    args=ap.parse_args()
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    stats=fit_stats()
    base=load_policy()
    if args.stage=="cache":
        for slot in range(args.start,50,args.stride):
            cache_episode(base,stats,slot)
    else:
        train(base,stats)
