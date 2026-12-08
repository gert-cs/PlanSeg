"""Evaluate a trained U-Net on cleaned validation, cleaned test and the original 400-plan test.

The original 400-plan test is the one to compare with Phase 2 (U-Net 0.619, classical 0.301).
The cleaned 373-plan test is a filtered subset, not a new independent test set.

Example:
    python -m unet.evaluate \
        --checkpoint /content/drive/MyDrive/PlanSeg/results/unet_phase3/r34_lr3e-4_ce_dice_24ep_noaug/best.pt \
        --data-root /content/drive/MyDrive/PlanSeg/data/cubicasa5k_512_v2 \
        --out results/unet_phase3/test_metrics.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from unet.metrics import CLASSES, confusion_matrix, iou_dice
from unet.model import build_unet, normalize
from unet.train import MANIFEST, load_pipeline


@torch.no_grad()
def evaluate_dataset(model, ds, device, batch=8):
    """Score a data-interface dataset through get_numpy(); returns a result dict."""
    model.eval()
    cm = np.zeros((5, 5), np.int64)
    by_style, t_model = {}, 0.0
    for s in range(0, len(ds), batch):
        items = [ds.get_numpy(i) for i in range(s, min(s + batch, len(ds)))]
        x = torch.from_numpy(np.stack([im for im, _, _ in items])).permute(0, 3, 1, 2).float() / 255
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            pred = model(normalize(x, device)).argmax(1)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_model += time.time() - t0
        for p, (_, gt, info) in zip(pred.cpu().numpy(), items):
            c = confusion_matrix(p, gt)
            cm += c
            style = info.get('style', 'unknown') if isinstance(info, dict) else 'unknown'
            by_style[style] = by_style.get(style, np.zeros((5, 5), np.int64)) + c
    iou, dice = iou_dice(cm)
    return dict(plans=len(ds), iou=np.round(iou, 4).tolist(), dice=np.round(dice, 4).tolist(),
                miou4=round(float(iou[1:].mean()), 4), fps=round(len(ds) / t_model, 1), device=device.type,
                per_style={st: round(float(iou_dice(c)[0][1:].mean()), 4) for st, c in sorted(by_style.items())},
                cm=cm.tolist())


def print_result(name, r):
    print(f"\n{name}: {r['plans']} plans, {r['fps']} FPS on {r['device']} (model time only)")
    for k, c in enumerate(CLASSES):
        print(f"{c:>10s}  IoU {r['iou'][k]:.3f}  Dice {r['dice'][k]:.3f}")
    print(f"mIoU (4 cls) {r['miou4']:.4f}   " + '  '.join(f'{s} {v:.3f}' for s, v in r['per_style'].items()))


def main(argv=None):
    p = argparse.ArgumentParser(description='Evaluate a PlanSeg U-Net checkpoint')
    p.add_argument('--checkpoint', required=True, help='best.pt saved by unet.train')
    p.add_argument('--data-root', required=True)
    p.add_argument('--out', required=True, help='JSON file for the results')
    p.add_argument('--encoder', default='resnet34')
    p.add_argument('--policy', default='audit391_dedup_source', help='selection policy of the cleaned splits')
    p.add_argument('--split', choices=('all', 'test_original_400'), default='all',
                   help='evaluate all three splits (default) or only the original 400-plan test')
    a = p.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_unet(a.encoder, pretrained=False).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device))
    pipeline = load_pipeline()
    sets = {}
    if a.split == 'all':
        sets['val_cleaned'] = pipeline.PlanSegDataset(MANIFEST, Path(a.data_root), 'val', policy=a.policy, augmentation='none')
        sets['test_cleaned'] = pipeline.PlanSegDataset(MANIFEST, Path(a.data_root), 'test', policy=a.policy, augmentation='none')
    sets['test_original_400'] = pipeline.PlanSegDataset(MANIFEST, Path(a.data_root), 'test', policy='original', augmentation='none')
    results = {}
    for name, ds in sets.items():
        results[name] = evaluate_dataset(model, ds, device)
        print_result(name, results[name])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(a.out, 'w'), indent=1)
    print('\nsaved to', a.out)


if __name__ == '__main__':
    main()
