"""Accelerate remaining pinned CUDA dependencies using official PyPI hashes."""
import concurrent.futures
import json
import os
from pathlib import Path
import requests
from accelerate_setup_downloads import wheel, emit

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [('nvidia-cudnn-cu12', '9.1.0.70'), ('nvidia-cublas-cu12', '12.1.3.1'),
            ('nvidia-nccl-cu12', '2.20.5'), ('nvidia-cusparse-cu12', '12.1.0.106'), ('triton', '3.0.0')]


def fetch(item):
    name, version = item
    if (' Downloaded ' + name + '\n') in (ROOT / 'logs/install_torch.log').read_text():
        emit(event='using_uv_verified_cache', package=name)
        return None
    response = requests.get(f'https://pypi.org/pypi/{name}/{version}/json', timeout=30)
    response.raise_for_status()
    candidates = [item for item in response.json()['urls'] if item['filename'].endswith('.whl')
                  and 'x86_64' in item['filename'] and 'linux' in item['filename']
                  and ('cp38-cp38' in item['filename'] if name == 'triton' else '-py3-none-' in item['filename'])]
    assert len(candidates) == 1, [item['filename'] for item in candidates]
    metadata = {key: candidates[0][key] for key in ['filename', 'url', 'size', 'digests']}
    record_name = 'wheel_' + name + '.json'
    (ROOT / 'reports' / record_name).write_text(json.dumps(metadata, indent=2))
    wheel(metadata_filename=record_name, chunk_dir='wheel_chunks/' + name,
          report_name='wheel_' + name + '_verified.json', workers=int(os.environ.get('BENCHAUDIT_WHEEL_WORKERS', '12')))
    return str(ROOT / 'data/downloads' / metadata['filename'])


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        paths = [result for result in pool.map(fetch, PACKAGES) if result]
    (ROOT / 'reports/cuda_wheels_ready.json').write_text(json.dumps(paths, indent=2))
    emit(event='cuda_wheels_verified', paths=paths)
