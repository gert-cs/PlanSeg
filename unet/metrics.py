"""Pixel metrics for 5-class floor plan segmentation (same definitions as Phase 2).

Scores are computed from one confusion matrix summed over all evaluated pixels.
Rows are the true class, columns the predicted class.
"""
import numpy as np

NUM_CLASSES = 5
CLASSES = ('background', 'wall', 'door', 'window', 'room')


def confusion_matrix(pred, gt, num_classes=NUM_CLASSES):
    """Return a num_classes x num_classes int64 matrix for label maps of the same shape."""
    pred = np.asarray(pred).astype(np.int64)
    gt = np.asarray(gt).astype(np.int64)
    if pred.shape != gt.shape:
        raise ValueError(f'shape mismatch: pred {pred.shape} vs gt {gt.shape}')
    if pred.size and (pred.min() < 0 or pred.max() >= num_classes or gt.min() < 0 or gt.max() >= num_classes):
        raise ValueError('labels must be in 0..num_classes-1')
    idx = gt.ravel() * num_classes + pred.ravel()
    return np.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def iou_dice(cm):
    """Per-class IoU and Dice from a confusion matrix (0 when a class never appears)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    pred_sum, gt_sum = cm.sum(0), cm.sum(1)
    iou = tp / np.maximum(pred_sum + gt_sum - tp, 1)
    dice = 2 * tp / np.maximum(pred_sum + gt_sum, 1)
    return iou, dice


def foreground_miou(cm):
    """Mean IoU over wall, door, window and room (background excluded), as in Phase 2."""
    iou, _ = iou_dice(cm)
    return float(iou[1:].mean())
