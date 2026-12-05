# ===== Cell 8: test-set analysis for the slides (room instances + 12 thumbnails) =====
# Needs cells 1-3 and cell 7 (reuses its test `preds`; reloads them from Drive if missing).
# Same room-instance definition as cell 6. Writes to results/<RUN>/analysis/:
#   room_instances_test.csv  one row per ground-truth room in test (plan, area, recall)
#   thumbs_test.npz          12 test plans at evenly spaced ranks of plan mIoU: image, ground truth, prediction
import csv, os, numpy as np, cv2

RUN = 'exp1_smp_unet_baseline_v2'
A = f'/content/drive/MyDrive/PlanSeg/results/{RUN}/analysis'
names_te, Xte, Yte = data['test']
if 'preds' not in globals() or len(preds) != len(Yte) or 'names_te' not in globals():
    z = np.load(f'{A}/test_predictions.npz'); assert list(z['names']) == list(names_te); preds = z['preds']
G, P = Yte, preds

# ---------- 1. room instances (identical to cell 6) ----------
rooms = []
for i in range(len(G)):
    g, p = G[i], P[i]
    n, lab, st, _ = cv2.connectedComponentsWithStats((g == 4).astype(np.uint8), connectivity=4)
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < 50: continue
        rooms.append(dict(plan=names_te[i], area=int(area), recall=float((p[lab == k] == 4).mean())))
with open(f'{A}/room_instances_test.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['plan', 'area', 'recall']); w.writeheader(); w.writerows(rooms)

rec = np.array([r['recall'] for r in rooms]); area = np.array([r['area'] for r in rooms])
print(f'{len(rooms)} ground-truth rooms in test')
for lo, hi, t in ((0.9, 1.01, 'found >= 90%'), (0.5, 0.9, 'found 50-90%'), (0.1, 0.5, 'found 10-50%'), (0, 0.1, 'found < 10%')):
    print(f'  {t:>14s}: {((rec >= lo) & (rec < hi)).mean():6.1%} of rooms')
q = np.quantile(area, [0, .25, .5, .75, 1])
for a0, a1 in zip(q[:-1], q[1:]):
    m = (area >= a0) & (area <= a1)
    print(f'  area {int(a0):6d}-{int(a1):6d} px: fully missed (<10%) {(rec[m] < 0.1).mean():.1%}')

# ---------- 2. 12 thumbnails at evenly spaced ranks of plan mIoU ----------
def plan_miou(g, p):
    v = []
    for c in (1, 2, 3, 4):
        u = ((g == c) | (p == c)).sum()
        if u: v.append(((g == c) & (p == c)).sum() / u)
    return float(np.mean(v)) if v else np.nan
s = np.array([plan_miou(G[i], P[i]) for i in range(len(G))])
order = [i for i in np.argsort(-s) if not np.isnan(s[i])]               # best first
pick = [order[int(round(r))] for r in np.linspace(0, len(order) - 1, 12)]
np.savez_compressed(f'{A}/thumbs_test.npz', names=np.array([names_te[i] for i in pick]),
                    miou=s[pick], rank=np.array([order.index(i) + 1 for i in pick]),
                    img=Xte[pick], gt=G[pick], pred=P[pick])
print('\nthumbnails (rank / 400, plan, mIoU):')
for i in pick: print(f'  {order.index(i) + 1:3d}  {names_te[i]:40s} {s[i]:.3f}')
print(f'saved room_instances_test.csv and thumbs_test.npz to {A}')
