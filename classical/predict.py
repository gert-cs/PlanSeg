"""Predict five-class masks for a directory of RGB floor-plan PNGs."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from classical.model import classical_segment_v2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True, help='Folder containing PNG images')
    parser.add_argument('--output', type=Path, required=True, help='Folder to write class-index PNG masks')
    args = parser.parse_args()
    paths = sorted(args.images.glob('*.png'))
    if not paths:
        parser.error(f'No PNG images found in {args.images}')
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        prediction = classical_segment_v2(rgb)
        Image.fromarray(prediction).save(args.output / path.name)
    print(f'Wrote {len(paths)} masks to {args.output}')


if __name__ == '__main__':
    main()
