"""Bounded HTTP Range acceleration, preserving the original linear partial."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.request

import download

SERIAL_FETCH = download.fetch
CHUNK_BYTES = 128 * 1024**2
WORKERS = 4


def parallel_fetch(path, info, progress):
    if path.exists() or info['size'] < 256 * 1024**2:
        return SERIAL_FETCH(path, info, progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = path.with_name(path.name + '.partial')
    prefix_size = prefix.stat().st_size if prefix.exists() else 0
    if prefix_size >= info['size']:
        return SERIAL_FETCH(path, info, progress)
    parts = path.with_name(path.name + '.range_parts')
    parts.mkdir(exist_ok=True)
    descriptor = dict(url=info['url'], size=info['size'], prefix_bytes=prefix_size,
                      chunk_bytes=CHUNK_BYTES, workers=WORKERS)
    index = parts / 'index.json'
    if index.exists() and json.loads(index.read_text()) != descriptor:
        raise RuntimeError('Range descriptor changed; preserving all partial files')
    download.atomic(index, descriptor)
    ranges = [(start, min(start + CHUNK_BYTES, info['size']))
              for start in range(prefix_size, info['size'], CHUNK_BYTES)]
    received = {start: 0 for start, _ in ranges}
    guard = threading.Lock()
    last = [0.0]

    def update(start, count, force=False):
        with guard:
            received[start] = count
            if force or time.monotonic() - last[0] >= 5:
                progress(prefix_size + sum(received.values()), 'DOWNLOADING',
                         workers=WORKERS, transfer='HTTP_RANGE')
                last[0] = time.monotonic()

    def one(bounds):
        start, stop = bounds
        size = stop - start
        ready = parts / f'{start:012d}-{stop:012d}.part'
        receipt = ready.with_suffix('.json')
        pending = ready.with_suffix('.partial')
        if ready.exists():
            expected = json.loads(receipt.read_text())
            if ready.stat().st_size != size or download.digest(ready, {'sha256': ''}) != expected['sha256']:
                raise RuntimeError('Existing range part mismatch; preserved')
            update(start, size)
            return ready
        for attempt in range(3):
            offset = pending.stat().st_size if pending.exists() else 0
            if offset > size:
                raise RuntimeError('Oversized range partial; preserved')
            try:
                if offset < size:
                    first = start + offset
                    # Distinct resolve URL prevents proxy reuse of a different byte range.
                    separator = '&' if '?' in info['url'] else '?'
                    url = info['url'] + separator + f'fore_range={first}-{stop-1}'
                    req = urllib.request.Request(url, headers={
                        'Range': f'bytes={first}-{stop-1}',
                        'User-Agent': 'FORE-public-checkpoints/1.0'})
                    with urllib.request.urlopen(req, timeout=90) as response:
                        expected_range = f'bytes {first}-{stop-1}/{info["size"]}'
                        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                            raise RuntimeError('Server did not honor exact range: ' + str(response.headers.get('Content-Range')))
                        with pending.open('ab' if offset else 'wb') as stream:
                            while True:
                                data = response.read(4 * 1024**2)
                                if not data:
                                    break
                                stream.write(data)
                                offset += len(data)
                                if offset > size:
                                    raise RuntimeError('Range exceeded pinned size')
                                update(start, offset)
                            stream.flush()
                            os.fsync(stream.fileno())
                if pending.stat().st_size != size:
                    raise RuntimeError('Incomplete range response')
                sha = download.digest(pending, {'sha256': ''})
                pending.replace(ready)
                download.atomic(receipt, dict(start=start, stop=stop, size=size, sha256=sha))
                update(start, size, True)
                return ready
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        ordered = list(pool.map(one, ranges))
    assembled = path.with_name(path.name + '.assembling')
    progress(info['size'], 'ASSEMBLING', workers=WORKERS)
    with assembled.open('wb') as out:
        if prefix_size:
            with prefix.open('rb') as source:
                shutil.copyfileobj(source, out, 8 * 1024**2)
        for part in ordered:
            with part.open('rb') as source:
                shutil.copyfileobj(source, out, 8 * 1024**2)
        out.flush()
        os.fsync(out.fileno())
    progress(info['size'], 'VERIFYING_SHA', workers=WORKERS)
    if not download.valid(assembled, info):
        raise RuntimeError('Pinned full-file SHA mismatch; prefix and chunks preserved')
    assembled.replace(path)
    if prefix.exists():
        prefix.unlink()
    shutil.rmtree(parts)
    return 'DOWNLOADED_VERIFIED'


if __name__ == '__main__':
    download.fetch = parallel_fetch
    raise SystemExit(download.run(Path(__file__).resolve().parent / 'MANIFEST.json'))
