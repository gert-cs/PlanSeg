"""Train the PlanSeg U-Net on the shared data interface.

Features: mixed precision on GPU, warmup + cosine learning-rate schedule,
a checkpoint after every epoch (an interrupted run resumes from it),
best model kept by validation foreground mIoU, and early stopping.

Example (Colab, after mounting Drive):
    python -m unet.train --config unet/configs/exp_D.json \
        --data-root /content/drive/MyDrive/PlanSeg/data/cubicasa5k_512_v2 \
        --out-root /content/drive/MyDrive/PlanSeg/results/unet_phase3
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from unet.losses import make_loss
from unet.metrics import iou_dice
from unet.model import build_unet, normalize

REPO = Path(__file__).resolve().parents[1]
HANDOFF = REPO / 'data_pipeline' / 'handoff'
MANIFEST = HANDOFF / 'planseg_manifest.json'

DEFAULTS = dict(
    run_name='run', encoder='resnet34', lr=3e-4, weight_decay=1e-4,
    max_epochs=24, patience=8, warmup_epochs=1, loss='ce_dice',
    augmentation='none', policy='audit391_dedup_source',
    batch_size=8, num_workers=2, seed=42, amp=True, limit_train_batches=None,
)


def load_config(path):
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(path)))
    return cfg


def load_pipeline():
    """Import Guanyu's data interface (data_pipeline/handoff/planseg_data.py)."""
    if str(HANDOFF) not in sys.path:
        sys.path.insert(0, str(HANDOFF))
    import planseg_data
    return planseg_data


def make_loaders(cfg, data_root):
    pipeline = load_pipeline()
    return pipeline.make_loaders(
        MANIFEST, Path(data_root), policy=cfg['policy'], train_augmentation=cfg['augmentation'],
        batch_size=cfg['batch_size'], num_workers=cfg['num_workers'], seed=cfg['seed'],
        image_format='float_chw', normalization='none')


@torch.no_grad()
def evaluate_loader(model, loader, device, amp=True):
    """Confusion matrix (5 x 5, rows = true class) over every pixel in the loader."""
    model.eval()
    cm = torch.zeros(25, dtype=torch.int64, device=device)
    for images, masks in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == 'cuda'):
            pred = model(normalize(images, device)).argmax(1)
        gt = masks.to(device)
        cm += torch.bincount((gt * 5 + pred).view(-1), minlength=25)
    return cm.view(5, 5).cpu().numpy()


def train(cfg, train_loader, val_loader, out_dir, device=None, model=None):
    """Train with cfg; write config.json, history.json, last.pt and best.pt to out_dir."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = bool(cfg['amp']) and device.type == 'cuda'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg['seed'])

    model = (model or build_unet(cfg['encoder'])).to(device)
    loss_fn = make_loss(cfg['loss'], device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    limit = cfg['limit_train_batches']
    steps_per_epoch = min(len(train_loader), limit) if limit else len(train_loader)
    total_steps = cfg['max_epochs'] * steps_per_epoch
    warm_steps = cfg['warmup_epochs'] * steps_per_epoch

    def lr_factor(s):
        if s < warm_steps:
            return (s + 1) / warm_steps
        progress = min(1.0, (s - warm_steps) / max(1, total_steps - warm_steps))
        return 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    start_epoch, step, best, bad, history = 0, 0, -1.0, 0, []
    if (out_dir / 'last.pt').exists():
        ck = torch.load(out_dir / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
        start_epoch, step, best, bad, history = ck['epoch'] + 1, ck['step'], ck['best'], ck['bad'], ck['history']
        print(f'resumed from epoch {ck["epoch"]}, best val mIoU {best:.4f}')
    json.dump(cfg, open(out_dir / 'config.json', 'w'), indent=1)

    for epoch in range(start_epoch, cfg['max_epochs']):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for b, (images, masks) in enumerate(train_loader):
            if limit and b >= limit:
                break
            x, y = normalize(images, device), masks.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1; loss_sum += loss.item(); n += 1
        t_train = time.time() - t0

        iou, _ = iou_dice(evaluate_loader(model, val_loader, device, amp))
        miou = float(iou[1:].mean())
        improved = miou > best + 1e-4
        if improved:
            best, bad = miou, 0
            torch.save(model.state_dict(), out_dir / 'best.pt')
        else:
            bad += 1
        history.append(dict(epoch=epoch, step=step, train_loss=loss_sum / max(n, 1),
                            val_iou=np.round(iou, 4).tolist(), val_miou4=round(miou, 4),
                            lr=opt.param_groups[0]['lr'], train_sec=round(t_train, 1)))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, step=step, best=best, bad=bad,
                        history=history), out_dir / 'last.pt')
        json.dump(history, open(out_dir / 'history.json', 'w'), indent=1)
        print(f'epoch {epoch:2d} | step {step:6d} | loss {loss_sum / max(n, 1):.4f} | val mIoU {miou:.4f} '
              f'| wall {iou[1]:.3f} door {iou[2]:.3f} window {iou[3]:.3f} room {iou[4]:.3f} '
              f'| {t_train:.0f}s{"  * best" if improved else ""}')
        if bad >= cfg['patience']:
            print(f'early stop: no gain for {bad} epochs')
            break

    print(f'done. best val mIoU {best:.4f}, saved in {out_dir}')
    return dict(best=best, history=history)


def main(argv=None):
    p = argparse.ArgumentParser(description='Train the PlanSeg U-Net')
    p.add_argument('--config', required=True, help='JSON file in unet/configs')
    p.add_argument('--data-root', required=True, help='folder with the prepared v2 images and masks')
    p.add_argument('--out-root', required=True, help='a subfolder named run_name is created here')
    p.add_argument('--limit-train-batches', type=int, default=None, help='small number for a smoke test')
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.limit_train_batches:
        cfg['limit_train_batches'] = a.limit_train_batches
    _, loaders = make_loaders(cfg, a.data_root)
    train(cfg, loaders['train'], loaders['val'], Path(a.out_root) / cfg['run_name'])


if __name__ == '__main__':
    main()
