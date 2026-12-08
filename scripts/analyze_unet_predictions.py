"""Summarize saved per-plan U-Net predictions (image, gt, d arrays in NPZ)."""
import argparse
import json
from pathlib import Path

import numpy as np

CLASSES = ["background", "wall", "door", "window", "room"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="Directory of one NPZ per plan")
    args = parser.parse_args()
    paths = sorted(args.predictions.glob("*.npz"))
    if len(paths) != 400:
        raise ValueError(f"Expected 400 test predictions, found {len(paths)}")
    cm = np.zeros((5, 5), dtype=np.int64)
    absent = {name: [] for name in CLASSES[1:]}
    for path in paths:
        with np.load(path) as data:
            gt, pred = data["gt"], data["d"]
            if gt.shape != (512, 512) or pred.shape != gt.shape:
                raise ValueError(f"Unexpected shape: {path}")
            if not (np.isin(gt, range(5)).all() and np.isin(pred, range(5)).all()):
                raise ValueError(f"Unexpected class: {path}")
            cm += np.bincount((gt.astype(np.int64) * 5 + pred).ravel(), minlength=25).reshape(5, 5)
            for index, name in enumerate(CLASSES[1:], 1):
                if not (gt == index).any():
                    absent[name].append(path.stem)
    tp = np.diag(cm)
    gt_count, pred_count = cm.sum(1), cm.sum(0)
    iou = tp / (gt_count + pred_count - tp)
    recall = tp / gt_count
    print(json.dumps({
        "n": len(paths),
        "description": "Dataset-level pixel confusion matrix; rows are ground truth, columns are prediction.",
        "classes": CLASSES,
        "confusion_matrix": cm.tolist(),
        "iou": dict(zip(CLASSES, iou.tolist())),
        "recall": dict(zip(CLASSES, recall.tolist())),
        "miou_wall_door_window": float(iou[1:4].mean()),
        "miou_all_foreground": float(iou[1:5].mean()),
        "macro_recall_wall_door_window": float(recall[1:4].mean()),
        "macro_recall_all_foreground": float(recall[1:5].mean()),
        "zero_gt_pixels_by_class": absent,
    }, indent=2))


if __name__ == "__main__":
    main()
