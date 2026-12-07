"""Training losses: cross entropy, class-weighted cross entropy, cross entropy + Dice."""
import numpy as np
import torch
import torch.nn.functional as F

# pixel share per class on the cleaned validation set (label spec v2): bg, wall, door, window, room
PIXEL_SHARE = np.array([0.576, 0.054, 0.005, 0.011, 0.355])


def class_weights(share=PIXEL_SHARE):
    """Inverse square-root frequency weights, scaled to mean 1."""
    w = 1 / np.sqrt(np.asarray(share, dtype=np.float64))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def dice_loss(logits, target, eps=1.0):
    """Soft Dice loss over the foreground classes (1..C-1), averaged per class.

    logits: B x C x H x W, target: B x H x W int64. Averaging per class keeps
    small classes such as doors from being drowned out by background and rooms.
    """
    num_classes = logits.shape[1]
    prob = logits.softmax(1)
    onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).to(prob.dtype)
    inter = (prob * onehot).sum((0, 2, 3))
    total = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    dice = (2 * inter + eps) / (total + eps)
    return 1 - dice[1:].mean()


def make_loss(name, device='cpu'):
    """Return loss_fn(logits, target) for 'ce', 'ce_weighted' or 'ce_dice'."""
    if name == 'ce':
        return lambda logits, y: F.cross_entropy(logits, y)
    if name == 'ce_weighted':
        w = class_weights().to(device)
        return lambda logits, y: F.cross_entropy(logits, y, weight=w)
    if name == 'ce_dice':
        return lambda logits, y: F.cross_entropy(logits, y) + dice_loss(logits, y)
    raise ValueError(f'unknown loss: {name}')
