"""Evaluate indexed PNG predictions against masks using a global confusion matrix."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def evaluate(pred_dir, mask_dir):
    paths = sorted(Path(mask_dir).glob('*.png'))
    if not paths:
        raise ValueError(f'No PNG masks found in {mask_dir}')
    cm = np.zeros((5, 5), dtype=np.int64)
    for gt_path in paths:
        pred_path = Path(pred_dir) / gt_path.name
        if not pred_path.is_file():
            raise FileNotFoundError(pred_path)
        with Image.open(gt_path) as im:
            gt = np.asarray(im)
        with Image.open(pred_path) as im:
            pred = np.asarray(im)
        if gt.ndim != 2 or pred.shape != gt.shape or not np.isin(gt, range(5)).all() or not np.isin(pred, range(5)).all():
            raise ValueError(f'Expected matching 2D class-index masks with IDs 0..4: {gt_path.name}')
        cm += np.bincount((gt.astype(np.int64) * 5 + pred).ravel(), minlength=25).reshape(5, 5)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.divide(tp, union, out=np.zeros(5, dtype=float), where=union != 0)
    return {'plans': len(paths), 'iou': dict(zip(('background', 'wall', 'door', 'window', 'room'), iou.tolist())),
            'foreground_miou': float(iou[1:].mean()), 'confusion_matrix': cm.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--masks', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = evaluate(args.predictions, args.masks)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
