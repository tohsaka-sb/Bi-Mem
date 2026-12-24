"""Download the pinned V2 text data with bounded HTTP range recovery."""
import argparse
import hashlib
from pathlib import Path

import requests

from src.bimem.benchmarks.longmemeval_v2 import DATA_REVISION


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def ranged_download(url, destination, size, digest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != size or sha256(destination) != digest:
            raise ValueError('Existing file differs from pinned source')
        return
    partial = destination.with_name(destination.name + '.part')
    for attempt in range(400):
        start = partial.stat().st_size if partial.exists() else 0
        if start == size:
            break
        if start > size:
            raise ValueError('Partial download exceeds expected size')
        end = min(start + 8 * 1024 * 1024 - 1, size - 1)
        try:
            with requests.get(url + f'?offset={start}&end={end}',
                              headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=60) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                    raise ValueError('Unexpected HTTP range response')
                received = 0
                with partial.open('ab') as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        if received + len(chunk) > end - start + 1:
                            raise ValueError('Response exceeds requested range')
                        stream.write(chunk)
                        received += len(chunk)
        except requests.RequestException as error:
            print('Retry:', type(error).__name__, flush=True)
        if attempt % 10 == 0:
            print(destination.name, partial.stat().st_size if partial.exists() else 0, '/', size, flush=True)
    if not partial.exists() or partial.stat().st_size != size or sha256(partial) != digest:
        raise RuntimeError('Download incomplete or checksum mismatch')
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/benchmarks/longmemeval-v2')
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    base = f'https://huggingface.co/datasets/xiaowu0162/longmemeval-v2/resolve/{DATA_REVISION}/'
    response = requests.get(base + 'checksums.sha256', timeout=60)
    response.raise_for_status()
    (root / 'checksums.sha256').write_bytes(response.content)
    hashes = {line.split()[-1].removeprefix('./'): line.split()[0] for line in response.text.splitlines()}
    sizes = {'questions.jsonl': 286186, 'haystacks/lme_v2_small.json': 822632, 'trajectories.jsonl': 1195604539}
    for name, size in sizes.items():
        ranged_download(base + name, root / name, size, hashes[name])
        print('Verified:', name, flush=True)
    (root / 'revision.txt').write_text(DATA_REVISION + '\n')


if __name__ == '__main__':
    main()
