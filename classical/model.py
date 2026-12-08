"""Classical segmenter from the project Phase 2 comparison."""

import cv2
import numpy as np
from scipy import ndimage as ndi

P2 = dict(thr_max=128, open_k=3, min_area=40, gap_len=61, win_dark=0.15, min_wall=0.005, thr_max_light=220)


def get_walls(dark, k, min_area, merge=False):
    if merge:
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    wall = cv2.morphologyEx(dark, cv2.MORPH_OPEN, se)
    n, lab, st, _ = cv2.connectedComponentsWithStats(wall, connectivity=8)
    keep = np.zeros(n, np.uint8); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def classical_segment_v2(img, p=P2):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray <= np.clip(otsu, 60, p['thr_max'])).astype(np.uint8)
    wall = get_walls(dark, p['open_k'], p['min_area'])
    if wall.mean() < p['min_wall']:
        dark = (gray <= np.clip(otsu, 60, p['thr_max_light'])).astype(np.uint8)
        wall = get_walls(dark, p['open_k'], p['min_area'], merge=True)
    dist = cv2.distanceTransform(wall, cv2.DIST_L2, 3)
    T = float(np.clip(2 * np.percentile(dist[dist > 0], 90), 2, 12)) if wall.any() else 4.0
    L = p['gap_len']
    gaps = np.zeros_like(wall)
    for kern, horiz in ((np.ones((1, L), np.uint8), True), (np.ones((L, 1), np.uint8), False)):
        g = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, kern) & (1 - wall)
        n, lab, st, _ = cv2.connectedComponentsWithStats(g, connectivity=4)
        for i in range(1, n):
            w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            thick, length = (h, w) if horiz else (w, h)
            if thick <= 1.5 * T + 1 and length >= 3 and length > thick:
                gaps[lab == i] = 1
    n_gap, gap_lab = cv2.connectedComponents(gaps, connectivity=8)
    hull = np.zeros_like(wall)
    pts = cv2.findNonZero(wall)
    if pts is not None:
        cv2.fillPoly(hull, [cv2.convexHull(pts)], 1)
    inside = None
    for ks in (5, 9, 15):
        barrier = cv2.morphologyEx(dark | wall | gaps, cv2.MORPH_CLOSE, np.ones((ks, ks), np.uint8))
        cand = ndi.binary_fill_holes(barrier).astype(np.uint8)
        if cand.sum() >= 0.5 * hull.sum():
            inside = cand; break
    if inside is None:
        inside = hull
    out = np.zeros(gray.shape, np.uint8)
    out[inside == 1] = 4
    out[wall == 1] = 1
    for i in range(1, n_gap):
        m = gap_lab == i
        out[m] = 3 if dark[m].mean() >= p['win_dark'] else 2
    return out
