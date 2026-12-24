"""Fetch fingerprinted GateMem tooling/data and FEVER diagnostic resources."""
import argparse
import json
from pathlib import Path

from scripts.maintenance.download_recent_benchmarks import download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/benchmarks/extended')
    args = parser.parse_args()
    registry = json.loads(Path('src/bimem/benchmarks/extended_resources.json').read_text())
    root = Path(args.output)
    for item in registry['files']:
        download(item['url'], root / item['path'], item['size'], item['sha256'])
    (root / 'gatemem/revision.txt').write_text(registry['gatemem_revision'])
    (root / 'fever/revision.txt').write_text(registry['fever_evidence_revision'])


if __name__ == '__main__':
    main()
