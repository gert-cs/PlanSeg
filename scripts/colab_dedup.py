"""One-off data QA run in Colab on 2026-11-19 (archived here, removed from the main notebook).

Three steps, each was its own Colab cell. Output lives in Drive:
  PlanSeg/results/data_qa/near_duplicates.csv   pairs with similarity >= 0.80
  PlanSeg/results/data_qa/dup_sheet_*.jpg       contact sheets (A | B | difference)
  PlanSeg/results/data_qa/exclude_train.json    training images to skip (read by notebook cell 2)

Result: 56 candidate pairs; >= 0.99 are all true copies, 0.80-0.90 mostly false positives
(same paper color or black borders). 28 training images excluded: 9 duplicate val/test
(4 test, 5 val), 19 are copies inside train. val/test are unchanged.
Known limitation: the comparison is sensitive to shift and scale (1844/1859 is the same
drawing but scored 0.91), so copies cropped very differently can be missed.

To rerun: paste each step into a Colab cell after the data exists in Drive.
"""

# %% Step 1: near-duplicate screen (read-only)
# Every image -> grayscale 64x64 thumbnail -> zero-mean unit vector.
# Pairwise cosine similarity (1.0 = pixel-identical), also against the 8 rotations/flips
# of every image, so mirrored or rotated copies are found too.
# Calibrated on the 90-plan sample: the one true duplicate scored 1.000, the next pair 0.58.
import os, json, time, csv
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
drive.mount('/content/drive')

DATA = '/content/drive/MyDrive/PlanSeg/data/cubicasa5k_512'
QA = '/content/drive/MyDrive/PlanSeg/results/data_qa'
assert os.path.ismount('/content/drive') and os.path.exists(f'{DATA}/meta.json'), 'Drive not mounted or data missing'
os.makedirs(QA, exist_ok=True)
meta = json.load(open(f'{DATA}/meta.json'))
plans = sorted(meta['plans'], key=lambda p: (p['split'], p['name']))
ids = [p['name'] for p in plans]
splits = np.array([p['split'] for p in plans])
ORDER = ['train', 'val', 'test']
T = 64

def read(p):
    g = cv2.imread(f"{DATA}/{p['split']}/images/{p['name']}.png", cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (T, T), interpolation=cv2.INTER_AREA).astype(np.float32)

t0 = time.time()
with ThreadPoolExecutor(32) as ex:
    thumbs = list(ex.map(read, plans))
print(f'{len(thumbs)} thumbnails in {time.time() - t0:.0f}s')

def vec(t):
    v = t.ravel() - t.mean()
    return v / (np.linalg.norm(v) + 1e-8)

def orient(t, k):            # k = 0..7: rotate by k//2 * 90 degrees, flip if k is odd
    r = np.rot90(t, k // 2)
    return r[:, ::-1] if k % 2 else r

V = np.stack([vec(t) for t in thumbs])
best = np.full((len(V), len(V)), -1.0, np.float32)
arg = np.zeros((len(V), len(V)), np.int8)
for k in range(8):
    S = V @ np.stack([vec(orient(t, k)) for t in thumbs]).T
    upd = S > best
    best[upd], arg[upd] = S[upd], k
    del S, upd
best = np.maximum(best, best.T)
np.fill_diagonal(best, -1)

ki, kj = np.nonzero(np.triu(best >= 0.80, 1))      # only keep candidate pairs
ks = best[ki, kj]
n_pairs = len(V) * (len(V) - 1) // 2
print(f'{n_pairs:,} pairs compared in {time.time() - t0:.0f}s total\n')

kp = np.array(['-'.join(sorted((splits[i], splits[j]), key=ORDER.index)) for i, j in zip(ki, kj)])
combos = ['train-train', 'val-val', 'test-test', 'train-val', 'train-test', 'val-test']
bands = [(0.999, 1.01), (0.99, 0.999), (0.95, 0.99), (0.90, 0.95), (0.80, 0.90)]
print('pairs by similarity band and split pair')
print(f"{'band':>12s}" + ''.join(f'{c:>12s}' for c in combos) + f"{'total':>8s}")
for lo, hi in bands:
    m = (ks >= lo) & (ks < hi)
    print(f'{lo:.3f}-{min(hi, 1):.3f}' + ''.join(f'{(m & (kp == c)).sum():12d}' for c in combos) + f'{m.sum():8d}')

names8 = ['same', 'flipH', 'rot90', 'rot90+flip', 'rot180', 'rot180+flip', 'rot270', 'rot270+flip']
rows = sorted(zip(ks, ki, kj), reverse=True)
with open(f'{QA}/near_duplicates.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['similarity', 'a', 'a_split', 'b', 'b_split', 'orientation'])
    for s, i, j in rows:
        w.writerow([f'{s:.4f}', ids[i], splits[i], ids[j], splits[j], names8[arg[i, j]]])
print(f'\nsaved {len(rows)} pairs (similarity >= 0.80) to {QA}/near_duplicates.csv')


# %% Step 2: contact sheets (read-only, saves JPGs to Drive)
# Each row: image A | image B (rotated/flipped to match A if needed) | difference (white = same).
rows = list(csv.DictReader(open(f'{QA}/near_duplicates.csv')))
sheet_bands = [('A_0.999-1', 0.999, 2), ('B_0.99-0.999', 0.99, 0.999), ('C_0.90-0.99', 0.90, 0.99), ('D_0.80-0.90', 0.80, 0.90)]
SZ = 260

def load(name, split):
    return cv2.imread(f'{DATA}/{split}/images/{name}.png', cv2.IMREAD_COLOR)

def caption(text, width, color=(30, 30, 30)):
    c = np.full((24, width, 3), 255, np.uint8)
    cv2.putText(c, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return c

for tag, lo, hi in sheet_bands:
    sel = [r for r in rows if lo <= float(r['similarity']) < hi]
    for k0 in range(0, len(sel), 8):
        blocks = []
        for r in sel[k0:k0 + 8]:
            a = load(r['a'], r['a_split'])
            b = np.ascontiguousarray(orient(load(r['b'], r['b_split']), names8.index(r['orientation'])))
            d = 255 - cv2.absdiff(a, b)
            tiles = [cv2.resize(x, (SZ, SZ), interpolation=cv2.INTER_AREA) for x in (a, b, d)]
            gap = np.full((SZ, 6, 3), 200, np.uint8)
            row = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], 1)
            cross = r['a_split'] != r['b_split']
            txt = f"{r['similarity']}  A={r['a']} ({r['a_split']})  B={r['b']} ({r['b_split']})  [{r['orientation']}]"
            blocks += [caption(txt, row.shape[1], (0, 0, 200) if cross else (30, 30, 30)), row,
                       np.full((8, row.shape[1], 3), 255, np.uint8)]
        cv2.imwrite(f'{QA}/dup_sheet_{tag}_{k0 // 8 + 1}.jpg', np.concatenate(blocks, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


# %% Step 3: exclusion list (decided after looking at the contact sheets)
#   - every pair with similarity >= 0.99 is the same drawing
#   - plus two pairs checked by eye: 1844/1859 (same drawing, shifted) and 1849/1840 (same layout, test vs train)
# Pairs are merged into groups. A group touching val/test drops all its train members (no leakage);
# a train-only group keeps one member (alphabetically first) and drops the rest. val/test are never changed.
MANUAL = {('high_quality_architectural_1844', 'high_quality_architectural_1859'),
          ('high_quality_architectural_1849', 'high_quality_architectural_1840')}
split_of, parent = {}, {}

def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x

for r in rows:
    if float(r['similarity']) >= 0.99 or (r['a'], r['b']) in MANUAL or (r['b'], r['a']) in MANUAL:
        split_of[r['a']], split_of[r['b']] = r['a_split'], r['b_split']
        parent[find(r['a'])] = find(r['b'])

groups = {}
for n in split_of:
    groups.setdefault(find(n), []).append(n)
exclude = {}
for members in groups.values():
    trains = sorted(m for m in members if split_of[m] == 'train')
    others = sorted(m for m in members if split_of[m] != 'train')
    if others:
        for m in trains: exclude[m] = f'duplicate of {", ".join(others)} ({split_of[others[0]]})'
    else:
        for m in trains[1:]: exclude[m] = f'duplicate of {trains[0]} (train, kept)'

json.dump(dict(rule='similarity >= 0.99 plus manual pairs', manual=sorted(map(list, MANUAL)),
               exclude_train=exclude), open(f'{QA}/exclude_train.json', 'w'), indent=1)
print(f'exclude {len(exclude)} train images -> {QA}/exclude_train.json')
