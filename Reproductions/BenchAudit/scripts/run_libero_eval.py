"""Run the released evaluator with progress logging and full provenance."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'ManipulationBenchmarkAudit'
STEPS = {'libero_spatial': 13425, 'libero_object': 16110, 'libero_goal': 5370, 'libero_10': 15215}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=STEPS, required=True)
    parser.add_argument('--mode', choices=['smoke', 'full'], required=True)
    parser.add_argument('--task', type=int)
    args = parser.parse_args()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(ROOT / 'external/LIBERO_runtime'))
    import numpy as np
    import torch
    import yaml
    from shortcut_solvability.code.shortcut_policy import libero
    from libero.libero import envs

    step = STEPS[args.suite]
    source_config = REPO / f'shortcut_solvability/configs/libero/{args.suite}_step{step}.yaml'
    cfg = yaml.safe_load(source_config.read_text())
    # The selected policy checkpoint contains the complete visual encoder state.
    # Strict checkpoint loading overwrites all initial weights and buffers.
    cfg['pretrained_visual'] = False
    if args.mode == 'smoke':
        cfg['tasks'] = [0]
        cfg['eval_trials'] = 1
    if args.task is not None:
        assert args.mode == 'full' and 0 <= args.task < 10
        cfg['tasks'] = [args.task]
    cfg_dir = ROOT / 'configs/libero_eval' / args.mode
    cfg_dir.mkdir(parents=True, exist_ok=True)
    config_path = cfg_dir / f'{args.suite}.yaml'
    if args.task is not None:
        cfg_dir = ROOT / 'configs/libero_eval/task_shards' / args.suite
        cfg_dir.mkdir(parents=True, exist_ok=True)
        config_path = cfg_dir / f'task_{args.task}.yaml'
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    out_dir = ROOT / ('runs/libero' if args.mode == 'full' else 'runs/libero_smoke') / args.suite / f'step{step}'
    if args.task is not None:
        out_dir = ROOT / 'runs/libero_task_shards' / args.suite / f'step{step}' / f'task_{args.task}'
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'summary.json').exists():
        raise RuntimeError(f'Refusing to overwrite completed evaluation: {out_dir}')

    def git_head(path):
        if (path / '_SOURCE_MANIFEST.json').is_file():
            return json.loads((path / '_SOURCE_MANIFEST.json').read_text())['commit']
        return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()

    packages = {}
    for name in ['torch', 'torchvision', 'numpy', 'mujoco', 'robosuite', 'libero', 'h5py', 'numba']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    provenance = {
        'mode': args.mode, 'suite': args.suite, 'task_shard': args.task, 'checkpoint_step': step,
        'source_config': str(source_config),
        'source_config_sha256': hashlib.sha256(source_config.read_bytes()).hexdigest(),
        'executed_config': str(config_path),
        'executed_config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'config_changes': {'pretrained_visual': False, **({'tasks': [0], 'eval_trials': 1} if args.mode == 'smoke' else {}), **({'tasks': [args.task]} if args.task is not None else {})},
        'config_change_reason': 'The complete policy state is loaded strictly; skip downloading unused pretrained initialization weights.',
        'packages': packages, 'python': sys.version,
        'commits': {'audit': git_head(REPO), 'libero': git_head(ROOT / 'external/LIBERO_runtime'),
                    'dinov2': git_head(ROOT / 'cache/torch/hub/facebookresearch_dinov2_main')},
        'dinov2_source_notes': json.loads((ROOT / 'reports/dinov2_runtime_source.json').read_text()),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu': torch.cuda.get_device_name(0), 'torch_cuda': torch.version.cuda,
        'telemetry': 'Subclass logs calls and outputs; no changes to actions, observations, reset arguments, success parsing, or evaluation loop.',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'running',
    }
    provenance_path = out_dir / 'runtime_provenance.json'
    provenance_path.write_text(json.dumps(provenance, indent=2))
    progress = (out_dir / 'progress.jsonl').open('a', buffering=1)

    def emit(event):
        event = {'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **event}
        line = json.dumps(event)
        progress.write(line + '\n')
        print(line, flush=True)

    original_env = envs.OffScreenRenderEnv

    class ProgressEnv(original_env):
        def __init__(self, *values, **kwargs):
            self._audit_task = Path(kwargs['bddl_file_name']).stem
            self._audit_trial = -1
            self._audit_active = False
            super().__init__(*values, **kwargs)

        def _audit_flush(self):
            if self._audit_active:
                emit({'event': 'trial_finished', 'task': self._audit_task, 'trial_idx': self._audit_trial,
                      'observed_success': self._audit_done, 'steps': self._audit_steps,
                      'elapsed_s': round(time.monotonic() - self._audit_start, 3)})
                self._audit_active = False

        def set_init_state(self, state):
            self._audit_flush()
            result = super().set_init_state(state)
            self._audit_trial += 1
            self._audit_steps = 0
            self._audit_done = False
            self._audit_start = time.monotonic()
            self._audit_active = True
            emit({'event': 'trial_started', 'task': self._audit_task, 'trial_idx': self._audit_trial,
                  'input_state_sha256': hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()})
            return result

        def step(self, action):
            result = super().step(action)
            if self._audit_active:
                self._audit_steps += 1
                self._audit_done = self._audit_done or bool(result[2])
            return result

        def close(self):
            self._audit_flush()
            return super().close()

    envs.OffScreenRenderEnv = ProgressEnv
    original_builder = libero.build_policy_from_cfg

    def record_model(*values, **kwargs):
        model = original_builder(*values, **kwargs)
        emit({'event': 'real_model_created', 'class': type(model).__name__,
              'visual_class': type(model.visual_encoder).__name__,
              'parameters': sum(parameter.numel() for parameter in model.parameters())})
        captured = {'done': False}

        def shape_hook(module, inputs, output):
            if not captured['done']:
                captured['done'] = True
                emit({'event': 'first_real_forward', 'output_shape': list(output.shape), 'dtype': str(output.dtype), 'device': str(output.device)})

        model.register_forward_hook(shape_hook)
        return model

    libero.build_policy_from_cfg = record_model
    try:
        libero.eval(argparse.Namespace(config=str(config_path), data_root=str(ROOT / 'data'),
                                       checkpoint_root=str(ROOT / 'checkpoints'), output_root=str(ROOT / 'runs'),
                                       device='cuda', step=step, out_dir=str(out_dir), render_gpu=int(os.environ.get('BENCHAUDIT_RENDER_GPU', '0'))))
        provenance['status'] = 'completed'
        provenance['summary'] = json.loads((out_dir / 'summary.json').read_text())
        emit({'event': 'evaluation_completed', 'summary': provenance['summary']})
    except Exception as exc:
        provenance['status'] = 'failed'
        provenance['error'] = repr(exc)
        provenance['traceback'] = traceback.format_exc()
        raise
    finally:
        provenance['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        provenance_path.write_text(json.dumps(provenance, indent=2))
        progress.close()


if __name__ == '__main__':
    main()
