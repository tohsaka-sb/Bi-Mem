"""Download fingerprinted official diagnostic resources with interrupted-download recovery."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from src.bimem.benchmarks.datasets import fingerprint


def download(url, destination, expected_size, expected_sha256):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == expected_size:
        if fingerprint(destination) == expected_sha256:
            print('Verified:', destination, flush=True)
            return
        raise ValueError(f'Existing file checksum mismatch: {destination}')
    temporary = destination.with_name(destination.name + '.part')
    for attempt in range(5):
        start = temporary.stat().st_size if temporary.exists() else 0
        if start > expected_size:
            raise ValueError(f'Partial file larger than expected: {temporary}')
        if start == expected_size:
            break
        request = urllib.request.Request(url, headers={'Range': f'bytes={start}-'} if start else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                append = response.status == 206 and start > 0
                if append and not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                    raise ValueError('Server resumed at the wrong byte offset')
                with temporary.open('ab' if append else 'wb') as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
            if temporary.stat().st_size == expected_size:
                break
        except (OSError, ValueError) as error:
            print(f'Download retry {attempt + 1}: {type(error).__name__}', flush=True)
    if not temporary.exists() or temporary.stat().st_size != expected_size:
        raise RuntimeError(f'Download incomplete: {destination}')
    if fingerprint(temporary) != expected_sha256:
        raise ValueError(f'Download checksum mismatch: {destination}')
    temporary.replace(destination)
    print('Downloaded and verified:', destination, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/benchmarks')
    parser.add_argument('--embedding-output', help='Also download the pinned MiniLM model here')
    args = parser.parse_args()
    resources = json.loads(Path('src/bimem/benchmarks/resources.json').read_text())
    for item in resources['datasets'].values():
        download(item['url'], Path(args.output) / item['filename'], item['size'], item['sha256'])
    if args.embedding_output:
        for name, item in resources['embedding_files'].items():
            url = ('https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/'
                   + resources['embedding_revision'] + '/' + name)
            download(url, Path(args.embedding_output) / name, item['size'], item['sha256'])


if __name__ == '__main__':
    main()
