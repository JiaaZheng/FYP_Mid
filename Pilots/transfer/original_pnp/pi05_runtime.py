"""Serve the pinned, untrained-on-L1 LeRobot π0.5 base checkpoint on loopback."""
import argparse
import hashlib
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from safetensors.torch import load_file


MODEL_ID = "lerobot/pi05_base"
REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
WEIGHTS_SHA256 = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
MODEL_VIEWS = {"head": "base_0_rgb", "left_wrist": "left_wrist_0_rgb",
               "right_wrist": "right_wrist_0_rgb"}


class BasePolicy:
    def __init__(self, directory, seed):
        ckpt = directory / "checkpoint"
        weights = ckpt / "model.safetensors"
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != WEIGHTS_SHA256:
            raise ValueError(f"Unexpected checkpoint SHA-256 {digest}")
        tokenizer_path = directory / "tokenizer.model"
        with tokenizer_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != TOKENIZER_SHA256:
                raise ValueError("Unexpected PaliGemma tokenizer SHA-256")
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
        config = PreTrainedConfig.from_pretrained(str(ckpt), local_files_only=True)
        config.device = "cuda"
        config.dtype = "bfloat16"
        config.compile_model = False
        self.policy = PI05Policy(config).eval()
        # LeRobot 0.4.4 from_pretrained may return an uninitialized model on
        # load failure. Use its official tensor remapping, then enforce coverage.
        raw = load_file(str(weights))
        mapped = self.policy._fix_pytorch_state_dict_keys(raw, config)
        tensors = {k if k.startswith("model.") else f"model.{k}": v for k, v in mapped.items()}
        expected = self.policy.state_dict()
        extra = set(tensors) - set(expected)
        # PyTorch represents tied input/output embeddings twice. A safetensors
        # artifact can store one copy; only fill a genuinely aliased parameter.
        missing = set(expected) - set(tensors)
        aliases = {v.data_ptr(): k for k, v in expected.items() if k in tensors}
        for key in sorted(missing):
            source = aliases.get(expected[key].data_ptr())
            if source is not None:
                tensors[key] = tensors[source]
        missing = set(expected) - set(tensors)
        if missing or extra:
            raise RuntimeError(f"Checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")
        self.policy.load_state_dict(tensors, strict=True)
        self.seed = seed
        self.info = dict(model_id=MODEL_ID, revision=REVISION, sha256=digest,
                         model_seed=seed, seed=seed, device=torch.cuda.get_device_name(),
                         dtype=config.dtype, checkpoint_tensors=len(raw), loaded_tensors=len(expected),
                         strict_loading=True, task_specific_training=False,
                         input_state="normalized L1 first 16, zeros in remaining 16",
                         action_output="raw normalized 50 x 32", tokenizer=TOKENIZER_URL,
                         tokenizer_sha256=TOKENIZER_SHA256,
                         denoising_steps=config.num_inference_steps, torch=version("torch"),
                         lerobot=version("lerobot"), transformers=version("transformers"))
        self.reset()

    def reset(self):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.policy.reset()
        self.calls = 0

    @torch.inference_mode()
    def infer(self, obs):
        state = np.asarray(obs["state"], dtype=np.float32)
        if state.shape not in ((16,), (32,)) or not np.isfinite(state).all():
            raise ValueError("Require finite normalized proprioception")
        if np.max(np.abs(state)) > 1.0001:
            raise ValueError("State is outside [-1,1]")
        state = np.pad(np.clip(state, -1, 1), (0, 32 - len(state)))
        if np.any(state[16:]):
            raise ValueError("Unused state channels (16 through 31) must be zero")
        # openpi PaligemmaTokenizer.format for pi05 discretizes the padded state,
        # prepends BOS, pads to 200 tokens and supplies an explicit attention mask.
        task = str(obs["task"].item()).strip().replace("_", " ").replace("\n", " ")
        bins = np.digitize(state, np.linspace(-1, 1, 257)[:-1]) - 1
        state_text = " ".join(map(str, bins))
        prompt = f"Task: {task}, State: {state_text};\nAction: "
        ids = self.tokenizer.encode(prompt, add_bos=True)
        max_len = self.policy.config.tokenizer_max_length
        if len(ids) > max_len:
            raise ValueError("Prompt exceeds the checkpoint token limit")
        batch = {
            OBS_LANGUAGE_TOKENS: torch.tensor([ids + [0] * (max_len - len(ids))], device="cuda"),
            OBS_LANGUAGE_ATTENTION_MASK: (torch.arange(max_len, device="cuda") < len(ids)).unsqueeze(0),
        }
        for name, model_view in MODEL_VIEWS.items():
            image = obs[name]
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Need HWC RGB uint8 for {name}")
            tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0)
            batch[f"observation.images.{model_view}"] = tensor.to(device="cuda", dtype=torch.float32) / 255
        out = self.policy.predict_action_chunk(batch)[0].float().cpu().numpy()
        if out.shape != (50, 32) or not np.isfinite(out).all():
            raise RuntimeError("Invalid base-policy output")
        self.calls += 1
        return out


def serve(policy, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, payload, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                return self.send_error(404)
            self.send(json.dumps(dict(policy.info, calls=policy.calls)).encode(), "application/json")

        def do_POST(self):
            if self.path == "/reset":
                policy.reset()
                return self.send(json.dumps(dict(policy.info, calls=policy.calls)).encode(), "application/json")
            if self.path != "/infer":
                return self.send_error(404)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 32 * 1024 * 1024:
                    raise ValueError("Invalid observation size")
                with np.load(io.BytesIO(self.rfile.read(size)), allow_pickle=False) as obs:
                    chunk = policy.infer(obs)
                result = io.BytesIO()
                np.save(result, chunk, allow_pickle=False)
                self.send(result.getvalue(), "application/x-npy")
            except (KeyError, ValueError) as exc:
                self.send_error(400, str(exc))

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(json.dumps(policy.info), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--port", type=int, default=18785)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probe", type=Path, help="Initial rendered observation (.npz) to verify before serving")
    args = parser.parse_args()
    policy = BasePolicy(args.runtime, args.seed)
    if args.probe:
        started = time.monotonic()
        with np.load(args.probe, allow_pickle=False) as observation:
            chunk = policy.infer(observation)
        np.save(args.runtime / "probe_action.npy", chunk, allow_pickle=False)
        probe = dict(policy.info, probe_shape=list(chunk.shape), probe_range=[float(chunk.min()), float(chunk.max())],
                     probe_seconds=time.monotonic()-started,
                     probe_action_sha256=hashlib.sha256(chunk.tobytes()).hexdigest())
        (args.runtime / "probe_report.json").write_text(json.dumps(probe, indent=2) + "\n")
        policy.reset()
    serve(policy, args.port)
