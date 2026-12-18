"""Install and document an isolated runtime for the released LIBERO evaluator."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / 'envs/libero/bin/python'
UV = '/snap/bin/uv'
REQUIREMENTS = [
    'numpy==1.23.5', 'h5py==3.11.0', 'pyyaml==6.0.2',
    'scipy==1.10.1', 'numba==0.58.1', 'matplotlib==3.7.5',
    'robosuite==1.4.1', 'mujoco==2.3.7', 'bddl==1.0.1',
    'robomimic==0.2.0', 'easydict==1.9', 'termcolor==2.4.0',
    'opencv-python==4.6.0.66', 'gym==0.25.2', 'cloudpickle==2.1.0',
    'hydra-core==1.2.0', 'einops==0.4.1', 'imageio==2.35.1',
    'imageio-ffmpeg==0.5.1', 'tqdm==4.66.5',
    'xformers==0.0.28.post1',
    'future==0.18.2',
]


def record(phase, **extra):
    payload = {'phase': phase, 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra}
    (ROOT / 'reports/libero_setup_status.json').write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload), flush=True)


def main():
    record('waiting_for_base_torch_and_libero_checkout')
    deadline = time.monotonic() + 3600
    source = ROOT / 'external/LIBERO_runtime'
    while time.monotonic() < deadline:
        log = ROOT / 'logs/install_torch.log'
        ready = log.exists() and 'Installed ' in log.read_text()
        if ready and (source / 'setup.py').is_file() and (source / '_SOURCE_MANIFEST.json').is_file():
            break
        if log.exists() and '\nerror:' in log.read_text():
            raise RuntimeError('Base Torch installation failed; inspect install_torch.log')
        time.sleep(10)
    else:
        raise TimeoutError('Base runtime or LIBERO checkout did not finish')

    instructions = list(source.rglob('AGENTS.md'))
    if instructions:
        for path in instructions:
            print(str(path), path.read_text(), flush=True)
        raise RuntimeError('Review newly discovered repository instructions before continuing')
    env = {**os.environ, 'UV_CACHE_DIR': str(ROOT / 'cache/uv'), 'UV_LINK_MODE': 'copy'}
    requirement_file = ROOT / 'configs/libero_runtime_requirements.txt'
    requirement_file.write_text('\n'.join(REQUIREMENTS) + '\n')
    record('installing_libero_dependencies')
    subprocess.run([UV, 'pip', 'install', '--python', str(PYTHON), '-r', str(requirement_file)], env=env, check=True)
    subprocess.run([UV, 'pip', 'install', '--python', str(PYTHON), '--no-deps', '-e', str(source)], env=env, check=True)

    runtime_config = ROOT / 'configs/libero_runtime'
    runtime_config.mkdir(exist_ok=True)
    benchmark_root = source / 'libero/libero'
    paths = {'benchmark_root': str(benchmark_root), 'bddl_files': str(benchmark_root / 'bddl_files'),
             'init_states': str(benchmark_root / 'init_files'), 'assets': str(benchmark_root / 'assets'),
             'datasets': str(ROOT / 'data/libero')}
    (ROOT / 'data/libero').mkdir(exist_ok=True)
    # JSON is a YAML subset and avoids importing the target environment here.
    (runtime_config / 'config.yaml').write_text(json.dumps(paths, indent=2))
    shell_env = {
        'PYTHONPATH': os.pathsep.join([str(source), str(ROOT / 'ManipulationBenchmarkAudit')]),
        'CUDA_VISIBLE_DEVICES': '0', 'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl',
        'MUJOCO_EGL_DEVICE_ID': '0', 'LIBERO_CONFIG_PATH': str(runtime_config),
        'TORCH_HOME': str(ROOT / 'cache/torch'), 'XDG_CACHE_HOME': str(ROOT / 'cache/xdg'),
        'MPLCONFIGDIR': str(ROOT / 'cache/matplotlib'), 'MPLBACKEND': 'Agg',
        'NUMBA_CACHE_DIR': str(ROOT / 'cache/numba'), 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
    }
    import shlex
    (ROOT / 'configs/libero_env.sh').write_text('\n'.join('export ' + key + '=' + shlex.quote(value) for key, value in shell_env.items()) + '\n')
    freeze = subprocess.run([UV, 'pip', 'freeze', '--python', str(PYTHON)], capture_output=True, text=True, env=env, check=True)
    (ROOT / 'reports/libero_pip_freeze.txt').write_text(freeze.stdout)
    commits = {}
    for name, path in [('audit', ROOT / 'ManipulationBenchmarkAudit'), ('libero', source), ('dinov2', ROOT / 'cache/torch/hub/facebookresearch_dinov2_main')]:
        if (path / '_SOURCE_MANIFEST.json').is_file():
            commits[name] = json.loads((path / '_SOURCE_MANIFEST.json').read_text())['commit']
        else:
            commits[name] = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    (ROOT / 'reports/source_commits.json').write_text(json.dumps(commits, indent=2))
    record('dependencies_ready', commits=commits)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        record('failed', error=repr(exc))
        raise
