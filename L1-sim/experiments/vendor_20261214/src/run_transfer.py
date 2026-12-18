"""Matched nominal and shifted L1 rollouts for the PnP50 expert and its original base."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mujoco as mj
import numpy as np
from tasks import CAMERAS, FPS, FRAMES, PROMPTS, SEEDS, Score, build, layout

HERE = Path(__file__).resolve().parent
REPLAN = 20
TUNED_SHA = "c4634412267f25d927757d97d9ad94a1870e36e14b086b6690333231b10bda7d"
BASE_SHA = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
FIELDS = ["mechanism_q_m_or_rad", "dx_m", "dy_m", "dz_m", "pad_contact", "bilateral", "end_streak_frames"]


def write_json(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class Policy:
    def __init__(self, root, variant):
        sys.path.extend([str(root / "pnp50"), str(root), str(root / "pi05_runtime")])
        import torch
        import learn
        from deploy import Deployed
        from pi05_runtime import MODEL_VIEWS
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

        self.torch = torch
        self.views = MODEL_VIEWS
        self.language = OBS_LANGUAGE_TOKENS
        self.mask = OBS_LANGUAGE_ATTENTION_MASK
        self.stats = json.loads((HERE / "pnp50_calibration.json").read_text())
        self.normalize, self.physical = learn.normalize, learn.physical
        if variant == "tuned":
            loaded = Deployed()
            if loaded.info["checkpoint_sha256"] != TUNED_SHA or loaded.stats != self.stats:
                raise ValueError("PnP50 expert or train-only calibration differs from the recorded run")
            self.base = loaded.base
            self.sha = TUNED_SHA
        else:
            self.base = learn.load_policy()
            self.sha = BASE_SHA
        if self.base.info["sha256"] != BASE_SHA:
            raise ValueError("Unexpected base model")
        print(json.dumps(dict(variant=variant, weight=self.sha, base=self.base.info,
                              mujoco=mj.__version__, prompts=PROMPTS)), flush=True)

    def infer(self, obs, prompts, seed):
        # Match learn.make_batch, passing each task's own instruction in place
        # of the fixed pick-and-place prompt used by the training-only server.
        torch = self.torch
        states = np.stack([o["state"] for o in obs])
        norm = np.pad(self.normalize(states, self.stats["state"]), ((0, 0), (0, 16)))
        bins = np.digitize(norm, np.linspace(-1, 1, 257)[:-1]) - 1
        texts = [f"Task: {task}, State: {' '.join(map(str, row))};\nAction: "
                 for task, row in zip(prompts, bins, strict=True)]
        tokens = self.base.tokenizer.encode(texts, add_bos=True)
        length = self.base.policy.config.tokenizer_max_length
        if max(map(len, tokens)) > length or len(set(map(tuple, tokens))) != len(prompts):
            raise ValueError("Invalid or repeated task prefix")
        batch = {
            self.language: torch.tensor([t + [0] * (length-len(t)) for t in tokens], device="cuda"),
            self.mask: torch.arange(length, device="cuda")[None, :] <
                       torch.tensor(list(map(len, tokens)), device="cuda")[:, None],
        }
        for cam, view in self.views.items():
            rgb = np.stack([o[cam] for o in obs])
            batch[f"observation.images.{view}"] = torch.from_numpy(rgb).to("cuda").permute(0,3,1,2).float()/255
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            raw = self.base.policy.predict_action_chunk(batch)[:, :, :16].float().cpu().numpy()
        actions = self.physical(raw, self.stats["action"])
        if not np.isfinite(actions).all() or actions.shape != (len(obs), 50, 16):
            raise ValueError("Invalid action chunk")
        return actions, [hashlib.sha256(np.asarray(t, dtype="<i4").tobytes()).hexdigest() for t in tokens]


class Rollout:
    def __init__(self, spec):
        self.spec = spec
        self.prompt = PROMPTS[spec["task"]]
        self.m, self.d, self.io = build(spec)
        self.score = Score(spec, self.m, self.d)
        self.renderer = mj.Renderer(self.m, height=168, width=224)
        self.history = {k: [] for k in ("state","action","metrics","qpos","qvel","contact_substeps")}
        self.hashes, self.warnings = [], []
        self.min_dist = float("inf")
        self.nearest = -1
        self.tcp = self.m.site("right_tcp").id
        self.substeps = round(1 / (FPS * self.m.opt.timestep))
        if self.substeps != 10:
            raise ValueError("Unexpected control/integration ratio")

    def observe(self):
        obs = {"state": self.io.state(self.d).astype("f4")}
        digest = hashlib.sha256()
        for cam in CAMERAS:
            self.renderer.update_scene(self.d, camera=cam)
            obs[cam] = self.renderer.render().copy()
            digest.update(obs[cam].tobytes())
        digest.update(obs["state"].tobytes())
        digest.update(self.prompt.encode())
        self.hashes.append(digest.hexdigest())
        return obs

    def step(self, frame, act):
        m, d, hist, score = self.m, self.d, self.history, self.score
        hist["state"].append(self.io.state(d).astype("f4"))
        hist["action"].append(act.copy())
        d.ctrl[:] = self.io.controls(act)
        contact_codes = []
        for substep in range(self.substeps):
            prior = d.time
            mj.mj_step(m, d)
            pads = set()
            for c in d.contact:
                if c.efc_address >= 0 and c.dist <= .0001 and score.target in (c.geom1, c.geom2):
                    pads.add(c.geom2 if c.geom1 == score.target else c.geom1)
            contact_codes.append(len(pads & score.pads))
            if abs(d.time - prior - m.opt.timestep) > 1e-7:
                self.warnings.append(dict(frame=frame, substep=substep, kind="clock discontinuity"))
        mj.mj_forward(m, d)
        hist["contact_substeps"].append(contact_codes)
        hist["metrics"].append(score.observe(m, d))
        hist["qpos"].append(d.qpos.copy())
        hist["qvel"].append(d.qvel.copy())
        dist = np.linalg.norm(d.site_xpos[self.tcp] - d.geom_xpos[score.target])
        if dist < self.min_dist:
            self.min_dist = float(dist)
            self.nearest = frame

    def save(self, raw, variant, sha, index, batch_seeds, token_hashes, elapsed):
        s, spec = self.score, self.spec
        stem = f"{spec['task']}_{spec['domain']}_{spec['seed']}_{variant}"
        trace = raw / (stem + ".npz")
        temp = trace.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **self.history)
        temp.replace(trace)
        metrics = np.asarray(self.history["metrics"])
        detail = np.asarray(self.history["contact_substeps"]).reshape(-1)
        warnings = self.warnings.copy()
        for i, count in enumerate(self.d.warning.number):
            if count:
                warnings.append(dict(kind=mj.mjtWarning(i).name, count=int(count)))
        dz = metrics[:, 3]
        jumps = np.flatnonzero((dz[:-1] < -1) & (dz[1:] > -.1) & (np.diff(dz) > 1))
        if jumps.size:
            warnings.append(dict(kind="abrupt reset", frames=(jumps+1).tolist()))
        row = dict(**spec, actor=variant, prompt=self.prompt, success=bool(s.passed()),
                   fps=FPS, frames=FRAMES, replan=REPLAN, sim_hz=FPS*self.substeps,
                   policy="local/l1-pnp50-pi05" if variant=="tuned" else "local/pi05-base-matched",
                   weight_sha256=sha, base_sha256=BASE_SHA, mujoco=mj.__version__,
                   end_streak_frames=s.streak, max_end_streak_frames=int(metrics[:, 6].max()),
                   max_contact_joint_value=s.peak, max_height_gain_m=s.peak_z,
                   max_y_displacement_m=float(metrics[:, 2].max()),
                   min_tcp_object_distance_m=self.min_dist, nearest_frame=self.nearest,
                   any_pad_contact=s.contact, any_bilateral_contact=s.both,
                   contact_frames=int(metrics[:, 4].sum()), bilateral_frames=int(metrics[:, 5].sum()),
                   contact_300hz_steps=int((detail>0).sum()), bilateral_300hz_steps=int((detail==2).sum()),
                   solver_flagged=bool(warnings), solver_events=warnings, final_metrics=metrics[-1].tolist(),
                   metric_columns=FIELDS, observation_sha256=self.hashes, prompt_tokens_sha256=token_hashes,
                   query_noise_seeds=batch_seeds, batch_index=index, batch_order=list(PROMPTS),
                   batch_elapsed_s=elapsed, trace=trace.name)
        write_json(raw / (stem + ".json"), row)
        print(stem, "success", row["success"], "touch", s.contact, "both", s.both,
              "solver", bool(warnings), "batch_s", round(elapsed, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("L1_ROOT", Path(__file__).resolve().parents[3])))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["base","tuned"], default="tuned")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("invalid shard")
    raw = args.output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    groups = [(seed, domain) for seed in SEEDS for domain in ("nominal","ood")]
    model = None
    for group, (seed, domain) in enumerate(groups):
        if group % args.shards != args.shard or args.seed not in (None, seed):
            continue
        done = []
        for task in PROMPTS:
            path = raw / f"{task}_{domain}_{seed}_{args.variant}.json"
            if path.exists():
                r = json.loads(path.read_text())
                expected = TUNED_SHA if args.variant == "tuned" else BASE_SHA
                if (r["weight_sha256"], r["prompt"], r["frames"], r["replan"]) != (expected, PROMPTS[task], FRAMES, REPLAN):
                    raise ValueError(f"Incompatible run in {path}")
                if (raw/r["trace"]).is_file():
                    done.append(task)
        if len(done) == len(PROMPTS):
            continue
        if model is None:
            model = Policy(args.root.resolve(), args.variant)
        model.base.reset()
        start = time.monotonic()
        trials = [Rollout(layout(task,domain,seed)) for task in PROMPTS]
        seeds, tokens = [], [[] for _ in trials]
        try:
            for frame in range(0, FRAMES, REPLAN):
                noise_seed = seed*100 + frame//REPLAN
                seeds.append(noise_seed)
                actions, hashes = model.infer([t.observe() for t in trials], list(PROMPTS.values()), noise_seed)
                for i, trial in enumerate(trials):
                    tokens[i].append(hashes[i])
                    for k in range(REPLAN):
                        trial.step(frame+k, actions[i,k])
            elapsed = time.monotonic()-start
            for i, trial in enumerate(trials):
                if trial.spec["task"] not in done:
                    trial.save(raw, args.variant, model.sha, i, seeds, tokens[i], elapsed)
        finally:
            for trial in trials:
                trial.renderer.close()


if __name__ == "__main__":
    main()
