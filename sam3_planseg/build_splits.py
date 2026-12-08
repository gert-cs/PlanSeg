"""Recreate the notebook's seed-42 style-stratified 500/50/original-test split."""
import argparse
import collections
import json
import random
from pathlib import Path


def style(name):
    if name.startswith('high_quality_architectural'):
        return 'scanned'
    if name.startswith('high_quality'):
        return 'clean'
    if name.startswith('colorful'):
        return 'colorful'
    return 'other'


def sample(names, n):
    groups = collections.defaultdict(list)
    for name in names:
        groups[style(name)].append(name)
    quota = {k: n * len(v) / len(names) for k, v in groups.items()}
    counts = {k: int(v) for k, v in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - counts[k]), k))[:n - sum(counts.values())]:
        counts[k] += 1
    rng = random.Random(42)
    return sorted(x for k in sorted(groups) for x in rng.sample(groups[k], counts[k]))


def make_splits(meta):
    splits = {s: sorted(p['name'] for p in meta['plans'] if p['split'] == s) for s in ('train', 'val', 'test')}
    if len(splits['train']) not in (4172, 4200) or len(splits['val']) != 400 or len(splits['test']) != 400:
        raise ValueError('Unexpected original split counts')
    for split, names in splits.items():
        if len(names) != len(set(names)):
            raise ValueError(f'Duplicate IDs in {split}')
    if set(splits['train']) & set(splits['val']) or set(splits['train']) & set(splits['test']) or set(splits['val']) & set(splits['test']):
        raise ValueError('Split IDs overlap')
    return {'train': sample(splits['train'], 500), 'val': sample(splits['val'], 50), 'test': splits['test']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--meta', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    data = make_splits(json.loads(args.meta.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print({k: len(v) for k, v in data.items()})


if __name__ == '__main__':
    main()
