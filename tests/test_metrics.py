import numpy as np
import pytest

from unet.metrics import confusion_matrix, foreground_miou, iou_dice


def random_label_map(seed=0, shape=(64, 64)):
    return np.random.default_rng(seed).integers(0, 5, size=shape)


def test_perfect_prediction_scores_one():
    gt = random_label_map()
    cm = confusion_matrix(gt, gt)
    iou, dice = iou_dice(cm)
    assert np.allclose(iou, 1.0) and np.allclose(dice, 1.0)
    assert foreground_miou(cm) == pytest.approx(1.0)


def test_all_background_prediction_scores_zero_foreground():
    gt = random_label_map(1)
    cm = confusion_matrix(np.zeros_like(gt), gt)
    iou, _ = iou_dice(cm)
    assert np.allclose(iou[1:], 0.0)
    assert foreground_miou(cm) == 0.0


def test_small_example_by_hand():
    gt = np.array([[1, 1], [0, 0]])
    pred = np.array([[1, 0], [0, 0]])
    iou, dice = iou_dice(confusion_matrix(pred, gt))
    assert iou[1] == pytest.approx(1 / 2)      # wall: 1 overlap, 2 in union
    assert iou[0] == pytest.approx(2 / 3)      # background: 2 overlap, 3 in union
    assert dice[1] == pytest.approx(2 / 3)


def test_matrix_counts_every_pixel():
    gt, pred = random_label_map(2), random_label_map(3)
    assert confusion_matrix(pred, gt).sum() == gt.size


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2)), np.zeros((3, 3)))


def test_out_of_range_label_raises():
    with pytest.raises(ValueError):
        confusion_matrix(np.array([5]), np.array([0]))
