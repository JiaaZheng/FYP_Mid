"""Fetch official checkpoint members by HTTP ranges from the public tar archive."""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time

import requests


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ID = '1BsCmTO2YOKnCAhmTvSRgPP0tnVVDGIPf'
URL = f'https://drive.usercontent.google.com/download?id={ARCHIVE_ID}&export=download&confirm=t'
CHUNK = 16 * 1024 * 1024
WORKERS = 8


def emit(**values):
    print(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values}), flush=True)


def get_range(start, end, destination=None):
    expected = end - start + 1
    for attempt in range(4):
        try:
            with requests.get(URL, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                actual_range = response.headers.get('Content-Range', '')
                if response.status_code != 206 or not actual_range.startswith(f'bytes {start}-{end}/'):
                    raise RuntimeError(f'Incorrect HTTP range: {response.status_code} {actual_range}')
                total = 0
                if destination is None:
                    data = response.content
                    if len(data) != expected:
                        raise RuntimeError(f'Wrong response size: {len(data)} != {expected}')
                    return data
                temporary = destination.with_suffix('.downloading')
                started = time.monotonic()
                with temporary.open('wb') as handle:
                    for block in response.iter_content(1024 * 1024):
                        if time.monotonic() - started > 180:
                            raise TimeoutError('Refresh a range connection with abnormally low throughput')
                        handle.write(block)
                        total += len(block)
                if total != expected:
                    raise RuntimeError(f'Incomplete chunk: {total} != {expected}')
                temporary.replace(destination)
                return total
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def scan_tar():
    cached = ROOT / 'reports/libero_tar_members.json'
    if cached.is_file():
        return json.loads(cached.read_text())
    offset = 0
    members = []
    pending_name = None
    while True:
        block = get_range(offset, offset + 511)
        if block == bytes(512):
            break
        member = tarfile.TarInfo.frombuf(block, 'utf-8', 'surrogateescape')
        data_offset = offset + 512
        if member.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.GNUTYPE_LONGNAME):
            content = get_range(data_offset, data_offset + member.size - 1)
            if member.type == tarfile.GNUTYPE_LONGNAME:
                pending_name = content.rstrip(b'\0').decode()
            else:
                for line in content.decode().splitlines():
                    record = line.partition(' ')[2]
                    if record.startswith('path='):
                        pending_name = record.partition('=')[2]
        else:
            name = pending_name or member.name
            pending_name = None
            members.append({'name': name, 'size': member.size, 'offset': data_offset, 'isfile': member.isfile()})
        offset = data_offset + ((member.size + 511) // 512) * 512
    (ROOT / 'reports/libero_tar_members.json').write_text(json.dumps(members, indent=2))
    return members


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fetch_member(member, expected):
    target = ROOT / 'checkpoints' / member['name']
    target.resolve().relative_to((ROOT / 'checkpoints').resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(target) == expected:
            emit(event='checkpoint_already_verified', path=str(target))
            return target
        raise RuntimeError(f'Refusing to replace an existing checkpoint with a wrong digest: {target}')
    chunks = ROOT / 'data/downloads/range_chunks' / target.parent.name
    chunks.mkdir(parents=True, exist_ok=True)
    count = (member['size'] + CHUNK - 1) // CHUNK
    (chunks / 'source.json').write_text(json.dumps(member, indent=2))

    def fetch(index):
        size = min(CHUNK, member['size'] - index * CHUNK)
        chunk = chunks / f'{index:04d}.part'
        if chunk.exists() and chunk.stat().st_size == size:
            return size
        start = member['offset'] + index * CHUNK
        return get_range(start, start + size - 1, chunk)

    downloaded = 0
    emit(event='checkpoint_started', path=str(target), bytes=member['size'], chunks=count)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch, i) for i in range(count)]
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            downloaded += future.result()
            if n % 4 == 0 or n == count:
                emit(event='checkpoint_progress', name=target.parent.name, chunks_done=n, chunks_total=count, bytes=downloaded)
    temporary = target.with_suffix('.assembling')
    with temporary.open('wb') as handle:
        for index in range(count):
            with (chunks / f'{index:04d}.part').open('rb') as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                    handle.write(block)
    actual = digest(temporary)
    if actual != expected:
        raise RuntimeError(f'Checkpoint SHA256 mismatch: {actual} != {expected}')
    temporary.replace(target)
    for index in range(count):
        (chunks / f'{index:04d}.part').unlink()
    emit(event='checkpoint_verified', path=str(target), sha256=actual)
    return target


def main():
    (ROOT / 'reports/range_download.pid').write_text(str(os.getpid()))
    members = scan_tar()
    weights = [member for member in members if member['isfile'] and member['name'].endswith('.pt')]
    rows = list(csv.DictReader((ROOT / 'ManipulationBenchmarkAudit/provenance/checkpoint_identity_manifest.csv').open()))
    expected = {row['local_filename']: row for row in rows if row['record_id'].startswith('shortcut_libero_')}
    priority = {'libero_spatial': 0, 'libero_object': 1, 'libero_goal': 2, 'libero_10': 3}
    weights.sort(key=lambda member: priority.get(Path(member['name']).parent.name, 99))
    assert len(weights) == 4, weights
    results = []
    for member in weights:
        row = expected[Path(member['name']).name]
        assert member['size'] == int(row['file_size_bytes'])
        target = fetch_member(member, row['sha256'])
        results.append({'record_id': row['record_id'], 'path': str(target), 'sha256': row['sha256'], 'bytes': member['size'], 'matches': True})
        (ROOT / 'reports/libero_checkpoint_hashes.json').write_text(json.dumps(results, indent=2))
    emit(event='all_libero_checkpoints_verified', count=len(results))


if __name__ == '__main__':
    main()
