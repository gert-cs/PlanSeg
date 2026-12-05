# ===== Cell 7: test-set evaluation (run once per frozen model; never tune on these numbers) =====
# Needs cells 1-3 (data incl. test split in memory, model/to_input defined). Cell 4 (training) is NOT needed.
# Same preprocessing and metric as cell 5; the checkpoint is the one chosen by val mIoU in cell 4.
import os, json, time, numpy as np, torch, pandas as pd

RUN = 'exp1_smp_unet_baseline_v2'
CKPT = f'/content/drive/MyDrive/PlanSeg/checkpoints/{RUN}.pt'
OUT = f'/content/drive/MyDrive/PlanSeg/results/{RUN}'
CLASSES = ['background', 'wall', 'door', 'window', 'room']
model.load_state_dict(torch.load(CKPT, map_location=device)); model.eval()

names_te, Xte, Yte = data['test']
print(f'test: {len(names_te)} plans | overlap with train: {len(set(names_te) & set(data["train"][0]))} (should be 0)')

def confusion(pred, y):
    return torch.bincount((y.long() * 5 + pred.long()).flatten(), minlength=25).view(5, 5)

def scores_from_cm(cm):
    cm = cm.double(); tp = cm.diag(); pred_n = cm.sum(0); true_n = cm.sum(1)
    return dict(iou=(tp / (pred_n + true_n - tp)).tolist(), dice=(2 * tp / (pred_n + true_n)).tolist(),
                precision=(tp / pred_n).tolist(), recall=(tp / true_n).tolist())

# ---------- 1. run the model over the whole test set ----------
preds = np.empty_like(Yte)
cm = torch.zeros(5, 5, dtype=torch.long, device=device); per_img = []
with torch.no_grad():
    for k in range(0, len(Xte), 8):
        x = torch.from_numpy(Xte[k:k + 8]); y = torch.from_numpy(Yte[k:k + 8]).to(device).long()
        pred = model(to_input(x)).argmax(1)
        preds[k:k + 8] = pred.cpu().numpy()
        cm += confusion(pred, y)
        per_img += [confusion(pred[j], y[j]).cpu() for j in range(len(y))]

te = scores_from_cm(cm.cpu()); te['miou'] = float(np.mean(te['iou'][1:]))

# ---------- 2. val vs test side by side (val numbers from cell 5's metrics.json) ----------
va = json.load(open(f'{OUT}/metrics.json'))
va.update({k: v for k, v in scores_from_cm(torch.tensor(va['confusion'])).items() if k in ('precision', 'recall')})
print(f'\n{"class":>10s} {"val IoU":>8s} {"test IoU":>9s} {"test Dice":>10s} {"test P":>7s} {"test R":>7s}')
for c in range(5):
    print(f'{CLASSES[c]:>10s} {va["iou"][c]:8.3f} {te["iou"][c]:9.3f} {te["dice"][c]:10.3f} '
          f'{te["precision"][c]:7.3f} {te["recall"][c]:7.3f}')
print(f'{"mIoU (4)":>10s} {va["miou"]:8.3f} {te["miou"]:9.3f}')

# ---------- 3. per-plan mIoU on test (for the score distribution) ----------
def plan_miou(m):
    i = np.array(scores_from_cm(m)['iou'][1:])
    return float(np.nanmean(i)) if not np.isnan(i).all() else float('nan')
per_plan = pd.DataFrame({'plan': names_te, 'miou': [plan_miou(m) for m in per_img]})
s = per_plan['miou'].dropna()
bins = {'>=0.8': (s >= 0.8).sum(), '0.6-0.8': ((s >= 0.6) & (s < 0.8)).sum(),
        '0.4-0.6': ((s >= 0.4) & (s < 0.6)).sum(), '<0.4': (s < 0.4).sum()}
print(f'\nper-plan mIoU on test: median {s.median():.3f}, mean {s.mean():.3f} | bins {bins}')

# ---------- 4. inference speed (Phase 1 promised FPS) ----------
x = torch.from_numpy(Xte[:8])
with torch.no_grad():
    for _ in range(3): model(to_input(x))                 # warm-up
    torch.cuda.synchronize(); t0 = time.time(); n = 0
    for k in range(0, 160, 8):
        model(to_input(torch.from_numpy(Xte[k:k + 8]))).argmax(1); n += 8
    torch.cuda.synchronize(); fps = n / (time.time() - t0)
print(f'\ninference speed: {fps:.1f} images/s (512x512, batch 8, {torch.cuda.get_device_name(0)}, excl. data loading)')

# ---------- 5. save ----------
json.dump(dict(run=RUN, split='test', n_test=len(names_te), checkpoint_selected_on='val mIoU',
               fps=fps, fps_setting='512x512, batch 8, ' + torch.cuda.get_device_name(0),
               confusion=cm.cpu().tolist(), **te), open(f'{OUT}/metrics_test.json', 'w'))
os.makedirs(f'{OUT}/analysis', exist_ok=True)
per_plan.to_csv(f'{OUT}/analysis/per_plan_test.csv', index=False)
np.savez_compressed(f'{OUT}/analysis/test_predictions.npz', names=np.array(names_te), preds=preds)
print(f'saved metrics_test.json, analysis/per_plan_test.csv, analysis/test_predictions.npz to {OUT}')
