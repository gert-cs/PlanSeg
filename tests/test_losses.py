import pytest

torch = pytest.importorskip('torch')

from unet.losses import class_weights, dice_loss, make_loss


def confident_logits(target, num_classes=5, scale=20.0):
    """Logits that put almost all probability on the target class."""
    onehot = torch.nn.functional.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    return onehot * scale


def test_dice_near_zero_for_perfect_prediction():
    y = torch.randint(0, 5, (2, 32, 32))
    assert dice_loss(confident_logits(y), y).item() < 1e-3


def test_dice_high_for_wrong_prediction():
    y = torch.randint(1, 5, (2, 32, 32))
    wrong = torch.zeros_like(y)                 # predict background everywhere
    assert dice_loss(confident_logits(wrong), y).item() > 0.9


def test_class_weights_mean_one_and_door_largest():
    w = class_weights()
    assert w.mean().item() == pytest.approx(1.0, abs=1e-6)
    assert int(w.argmax()) == 2                 # door is the rarest class


@pytest.mark.parametrize('name', ['ce', 'ce_weighted', 'ce_dice'])
def test_losses_are_finite_and_have_gradients(name):
    y = torch.randint(0, 5, (2, 16, 16))
    logits = torch.randn(2, 5, 16, 16, requires_grad=True)
    loss = make_loss(name)(logits, y)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_unknown_loss_raises():
    with pytest.raises(ValueError):
        make_loss('focal')
