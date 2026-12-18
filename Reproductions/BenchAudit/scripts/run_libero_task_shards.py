"""Evaluate each task with the unmodified official loop and join all 500 rows."""
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from run_libero_pipeline import ROOT, REPO, STEPS, env_for, compare_finished

LOCK = threading.Lock()
FINISHED = []
FAILED = []


def status(phase, **extra):
    value = {'phase': phase, 'execution': 'task_shards', 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'completed_tasks': len(FINISHED), 'total_tasks': 40, 'failed_tasks': FAILED, **extra}
    temporary = ROOT / 'reports/libero_pipeline_status.tmp'
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(ROOT / 'reports/libero_pipeline_status.json')
    print(json.dumps(value), flush=True)


def aggregate(suite):
    step = STEPS[suite]
    source = ROOT / f'runs/libero_task_shards/{suite}/step{step}'
    paths = [source / f'task_{task}/summary.json' for task in range(10)]
    if not all(path.is_file() for path in paths):
        return
    rows = []
    for task in range(10):
        folder = source / f'task_{task}'
        task_rows = list(csv.DictReader((folder / 'trials.csv').open()))
        assert len(task_rows) == 50
        assert {int(row['task_idx']) for row in task_rows} == {task}
        assert {int(row['trial_idx']) for row in task_rows} == set(range(50))
        rows.extend(task_rows)
    rows.sort(key=lambda row: (int(row['task_idx']), int(row['trial_idx'])))
    assert len(rows) == 500
    destination = ROOT / f'runs/libero/{suite}/step{step}'
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'trials.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['task_idx', 'task_name', 'trial_idx', 'success'])
        writer.writeheader()
        writer.writerows(rows)
    successes = sum(int(row['success']) for row in rows)
    summary = {'benchmark': 'LIBERO', 'task_suite': suite, 'successes': successes, 'trials': 500,
               'success_rate': successes / 500, 'checkpoint': str(ROOT / f'checkpoints/shortcut_libero/{suite}/step{step}.pt'),
               'execution': '10 independent task shards; 50 official instances per task',
               'source_summaries': [str(path) for path in paths]}
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2))
    (destination / 'runtime_provenance.json').write_text(json.dumps({'status': 'completed', 'execution': 'task_shards',
        'note': 'Each shard calls the released libero.eval with one task id. No changes to physics, observations, actions, success parsing, or per-task initial states.',
        'source_provenance': [str(path.parent / 'runtime_provenance.json') for path in paths]}, indent=2))
    compare_finished()


def run_task(suite, task, gpu):
    step = STEPS[suite]
    directory = ROOT / f'runs/libero_task_shards/{suite}/step{step}/task_{task}'
    if (directory / 'summary.json').is_file():
        return
    log = ROOT / f'logs/libero_shard_{suite}_task{task}_gpu{gpu}.log'
    environment = {**env_for(gpu), 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '2'}
    with log.open('w') as handle:
        result = subprocess.run([str(ROOT / 'envs/libero/bin/python'), '-u', str(ROOT / 'scripts/run_libero_eval.py'),
                                 '--suite', suite, '--mode', 'full', '--task', str(task)],
                                env=environment, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{suite} task {task} exited {result.returncode}; {log}\n{log.read_text()[-3000:]}')


def main():
    available = []
    for gpu in [0, 1]:
        used = int(subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        if used < 500:
            available.append(gpu)
    if not available:
        raise RuntimeError('Devices 0 and 1 are occupied; do not interfere with other jobs')
    jobs = queue.Queue()
    for task in range(10):
        for suite in STEPS:
            jobs.put((suite, task))

    def worker(gpu):
        while True:
            try:
                suite, task = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                run_task(suite, task, gpu)
                with LOCK:
                    FINISHED.append((suite, task))
                    aggregate(suite)
                    status('running_official_task_shards', gpus=available)
            except Exception as exc:
                with LOCK:
                    FAILED.append({'suite': suite, 'task': task, 'gpu': gpu, 'error': repr(exc)})
                    status('running_with_task_errors', gpus=available)
            finally:
                jobs.task_done()

    status('running_official_task_shards', gpus=available, processes_per_gpu=8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8 * len(available)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in available for _ in range(8)]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    if FAILED:
        status('failed', errors=FAILED)
        raise RuntimeError(f'{len(FAILED)} task shards failed; completed shards are reusable')
    rows = compare_finished()
    assert len(rows) == 4
    status('completed', summary=rows)


if __name__ == '__main__':
    main()
