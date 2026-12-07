"""Apply the notebook's recorded SAM3 MLP compatibility patch idempotently."""
import argparse
from pathlib import Path


def patch(repo):
    path = Path(repo) / 'sam3/model/vitdet.py'
    source = path.read_text()
    old = 'x = addmm_act(type(self.act), self.fc1, x)'
    new = 'x = self.act(self.fc1(x))'
    if old in source:
        path.write_text(source.replace(old, new))
        return 'applied'
    if new in source:
        return 'already applied'
    raise ValueError('Unexpected upstream MLP; inspect the pinned SAM3 version first')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sam3_repo', type=Path)
    args = parser.parse_args()
    print(patch(args.sam3_repo))


if __name__ == '__main__':
    main()
