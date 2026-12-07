import numpy as np
from PIL import Image

from classical.evaluate import evaluate
from classical.model import classical_segment_v2


def test_blank_floorplan_is_background():
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    prediction = classical_segment_v2(image)
    assert prediction.shape == (64, 64)
    assert prediction.dtype == np.uint8
    assert not prediction.any()


def test_evaluate_confusion_and_foreground_iou(tmp_path):
    masks = tmp_path / 'masks'
    predictions = tmp_path / 'predictions'
    masks.mkdir()
    predictions.mkdir()
    gt = np.array([[0, 1], [2, 4]], dtype=np.uint8)
    pred = np.array([[0, 1], [1, 4]], dtype=np.uint8)
    Image.fromarray(gt).save(masks / 'plan.png')
    Image.fromarray(pred).save(predictions / 'plan.png')
    result = evaluate(predictions, masks)
    assert result['plans'] == 1
    assert result['confusion_matrix'][2][1] == 1
    assert result['iou']['wall'] == 0.5
    assert result['iou']['door'] == 0
    assert result['iou']['room'] == 1
    assert result['foreground_miou'] == 0.375
