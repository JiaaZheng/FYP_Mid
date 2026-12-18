"""Follow setup to completion, run real checkpoint evaluation, and compare rows."""
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'ManipulationBenchmarkAudit'
STEPS = {'libero_spatial': 13425, 'libero_object': 16110, 'libero_goal': 5370, 'libero_10': 15215}
LOCK = threading.Lock()


def status(phase, **extra):
    data = {'phase': phase, 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra}
    (ROOT / 'reports/libero_pipeline_status.json').write_text(json.dumps(data, indent=2))
    print(json.dumps(data), flush=True)


def env_for(gpu):
    return {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'BENCHAUDIT_RENDER_GPU': str(gpu),
            'PYTHONPATH': os.pathsep.join([str(ROOT / 'external/LIBERO_runtime'), str(REPO)]),
            'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl', 'MUJOCO_EGL_DEVICE_ID': str(gpu),
            'LIBERO_CONFIG_PATH': str(ROOT / 'configs/libero_runtime'), 'TORCH_HOME': str(ROOT / 'cache/torch'),
            'XDG_CACHE_HOME': str(ROOT / 'cache/xdg'), 'MPLCONFIGDIR': str(ROOT / 'cache/matplotlib'),
            'MPLBACKEND': 'Agg', 'NUMBA_CACHE_DIR': str(ROOT / 'cache/numba'),
            'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'}


def wait_checkpoint(suite):
    target = ROOT / f'checkpoints/shortcut_libero/{suite}/step{STEPS[suite]}.pt'
    while not target.is_file():
        time.sleep(10)
    return target


def compare_finished():
    with LOCK:
        rows = []
        for suite, step in STEPS.items():
            folder = ROOT / f'runs/libero/{suite}/step{step}'
            if not (folder / 'summary.json').is_file():
                continue
            summary = json.loads((folder / 'summary.json').read_text())
            actual = list(csv.DictReader((folder / 'trials.csv').open()))
            expected_path = REPO / f'shortcut_solvability/results/libero/best_checkpoint/{suite}_step{step}/trials.csv'
            expected_rows = list(csv.reader(expected_path.open()))
            if expected_rows and not expected_rows[0][0].isdigit():
                expected_rows = expected_rows[1:]
            expected = {(int(row[0]), int(row[2])): int(row[3]) for row in expected_rows}
            observed = {(int(row['task_idx']), int(row['trial_idx'])): int(row['success']) for row in actual}
            assert len(observed) == len(actual) == 500
            assert set(observed) == set(expected)
            target_successes = sum(expected.values())
            rows.append({'suite': suite, 'step': step, 'trials': len(actual), 'successes': summary['successes'],
                         'success_rate': summary['success_rate'], 'paper_successes': target_successes,
                         'paper_success_rate': target_successes / 500,
                         'delta_percentage_points': 100 * (summary['success_rate'] - target_successes / 500),
                         'paired_outcome_disagreements': sum(observed[key] != expected[key] for key in expected),
                         'result_dir': str(folder)})
        if rows:
            path = ROOT / 'reports/libero_reproduction_summary.csv'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return rows


def evaluate(suite, mode, gpu):
    wait_checkpoint(suite)
    out = ROOT / ('runs/libero' if mode == 'full' else 'runs/libero_smoke') / suite / f'step{STEPS[suite]}'
    if (out / 'summary.json').is_file():
        return
    log = ROOT / 'logs' / f'libero_{mode}_{suite}_gpu{gpu}.log'
    print(json.dumps({'event': 'evaluation_started', 'suite': suite, 'mode': mode, 'gpu': gpu, 'log': str(log)}), flush=True)
    with log.open('w') as handle:
        result = subprocess.run([str(ROOT / 'envs/libero/bin/python'), '-u', str(ROOT / 'scripts/run_libero_eval.py'),
                                 '--suite', suite, '--mode', mode], env=env_for(gpu), cwd=REPO,
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{mode} {suite} failed with exit {result.returncode}; {log}\n{log.read_text()[-5000:]}')
    print(json.dumps({'event': 'evaluation_finished', 'suite': suite, 'mode': mode, 'gpu': gpu}), flush=True)
    if mode == 'full':
        compare_finished()


def main():
    status('waiting_for_runtime_and_checkpoints')
    while True:
        path = ROOT / 'reports/libero_setup_status.json'
        if path.exists():
            setup = json.loads(path.read_text())
            if setup['phase'] == 'failed':
                raise RuntimeError(f'Runtime setup failed: {setup}')
            if setup['phase'] == 'dependencies_ready':
                break
        time.sleep(10)
    while int(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()) >= 500:
        status('waiting_for_idle_gpu0')
        time.sleep(30)
    status('running_real_model_smoke')
    evaluate('libero_spatial', 'smoke', 0)
    status('running_official_500_trials_per_suite', requested_suites=list(STEPS))
    # Only devices previously observed idle are candidates; never use 2 or 3.
    gpu1 = subprocess.check_output(['nvidia-smi', '--id=1', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()
    use_gpu1 = int(gpu1) < 500

    def lane(gpu, suites):
        for suite in suites:
            evaluate(suite, 'full', gpu)

    if use_gpu1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(lane, 0, ['libero_spatial', 'libero_goal']),
                       pool.submit(lane, 1, ['libero_object', 'libero_10'])]
            for future in concurrent.futures.as_completed(futures):
                future.result()
    else:
        lane(0, list(STEPS))
    rows = compare_finished()
    assert len(rows) == 4
    status('completed', summary=rows)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed', error=repr(exc))
        raise
