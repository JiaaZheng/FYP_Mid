"""Fetch official source blobs and the PyPI Torch wheel with verified hashes."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1]


def emit(**values):
    print(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values}), flush=True)


def snapshot():
    manifest = json.loads((ROOT / 'reports/libero_source_snapshot_manifest.json').read_text())
    assert manifest['truncated'] is False
    destination = ROOT / 'external/LIBERO_runtime'
    destination.mkdir(exist_ok=True)

    def fetch(entry):
        assert entry['mode'] in ('100644', '100755'), entry
        target = destination / entry['path']
        target.resolve().relative_to(destination.resolve())
        if target.is_file():
            content = target.read_bytes()
            if hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest() == entry['sha']:
                return len(content)
        url = f"https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/{manifest['commit']}/{entry['path']}"
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=(20, 90))
                response.raise_for_status()
                content = response.content
                actual = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
                assert actual == entry['sha'], (entry['path'], actual, entry['sha'])
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + '.partial')
                temporary.write_bytes(content)
                temporary.replace(target)
                if entry['mode'] == '100755':
                    target.chmod(0o755)
                return len(content)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    total = 0
    emit(event='source_snapshot_started', files=len(manifest['entries']), commit=manifest['commit'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(fetch, entry) for entry in manifest['entries']]
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            total += future.result()
            if n % 50 == 0:
                emit(event='source_snapshot_progress', files_done=n, files_total=len(futures), bytes=total)
    (destination / '_SOURCE_MANIFEST.json').write_text(json.dumps(manifest, indent=2))
    emit(event='source_snapshot_verified', path=str(destination), files=len(manifest['entries']), bytes=total)


def wheel(metadata_filename='torch_wheel_source.json', chunk_dir='torch_wheel_chunks', report_name='torch_wheel_verified.json', workers=8):
    metadata = json.loads((ROOT / 'reports' / metadata_filename).read_text())
    target = ROOT / 'data/downloads' / metadata['filename']
    expected = metadata['digests']['sha256']
    chunks = ROOT / 'data/downloads' / chunk_dir
    chunks.mkdir(parents=True, exist_ok=True)
    chunk_size = 16 * 1024 * 1024
    count = (metadata['size'] + chunk_size - 1) // chunk_size

    def fetch(index):
        size = min(chunk_size, metadata['size'] - index * chunk_size)
        target = chunks / f'{index:04d}.part'
        if target.exists() and target.stat().st_size == size:
            return size
        start = index * chunk_size
        end = start + size - 1
        for attempt in range(4):
            try:
                with requests.get(metadata['url'], headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    assert response.status_code == 206 and response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/')
                    partial = target.with_suffix('.downloading')
                    written = 0
                    with partial.open('wb') as handle:
                        for block in response.iter_content(1024 * 1024):
                            handle.write(block)
                            written += len(block)
                    assert written == size
                    partial.replace(target)
                    return size
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    emit(event='artifact_wheel_started', name=metadata['filename'], bytes=metadata['size'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for n, future in enumerate(concurrent.futures.as_completed([pool.submit(fetch, i) for i in range(count)]), 1):
            future.result()
            if n % 4 == 0:
                emit(event='artifact_wheel_progress', name=metadata['filename'], chunks_done=n, chunks_total=count)
    sha = hashlib.sha256()
    temporary = target.with_suffix('.assembling')
    with temporary.open('wb') as handle:
        for index in range(count):
            with (chunks / f'{index:04d}.part').open('rb') as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                    handle.write(block)
                    sha.update(block)
    assert sha.hexdigest() == expected
    temporary.replace(target)
    (ROOT / 'reports' / report_name).write_text(json.dumps({'path': str(target), 'sha256': expected}, indent=2))
    for index in range(count):
        (chunks / f'{index:04d}.part').unlink()
    emit(event='artifact_wheel_verified', path=str(target), sha256=expected)


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(snapshot), pool.submit(wheel)]
        for future in futures:
            future.result()
