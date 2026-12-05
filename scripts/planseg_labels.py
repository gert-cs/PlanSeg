"""PlanSeg label spec v2: CubiCasa5K model.svg -> 5-class mask.

Classes: 0 background, 1 wall, 2 door, 3 window, 4 room.

Layers, painted in this order (later layers cover earlier ones):
  1. regions    every Space group, including Space Outdoor        -> room
  2. structure  Wall, Wall External, Column, Railing              -> wall
  3. openings   Door (except Door None)                           -> door
                Window                                            -> window
                Door None (opening without a leaf)                -> room
Everything else (furniture, stairs, door swing arcs, signs, text, dimensions,
editor controls) is not painted: its pixels keep the label of the layer below.

Geometry: the first direct polygon of each group (for doors this is the opening,
identical to its Threshold), or a circle for round columns. SVG coordinates are
F1_scaled.png pixels; group transforms are applied (they are identity in practice).
"""
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

NS = "{http://www.w3.org/2000/svg}"
CLASSES = ["background", "wall", "door", "window", "room"]
LABEL_SPEC = "v2"
_NUM = r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _matrix(g):
    m = re.search(r"matrix\(([^)]*)\)", g.get("transform", ""))
    if not m:
        return None
    a, b, c, d, e, f = [float(v) for v in re.findall(_NUM, m.group(1))]
    return np.array([[a, c, e], [b, d, f]], np.float32)


def _shape(g):
    """First direct polygon (or circle) of a group, as an int32 point array in image pixels."""
    pts = None
    poly = g.find(NS + "polygon")
    if poly is not None and poly.get("points"):
        v = [float(x) for x in re.findall(_NUM, poly.get("points"))]
        pts = np.array(v, np.float32).reshape(-1, 2)
    else:
        circ = g.find(NS + "circle")
        if circ is not None:
            cx, cy, r = (float(circ.get(k, 0)) for k in ("cx", "cy", "r"))
            pts = cv2.ellipse2Poly((round(cx), round(cy)), (round(r), round(r)), 0, 0, 360, 10).astype(np.float32)
    if pts is None or len(pts) < 3:
        return None
    M = _matrix(g)
    if M is not None:
        pts = pts @ M[:, :2].T + M[:, 2]
    return np.round(pts).astype(np.int32)


def polygons(svg_path):
    """Return {layer_name: [(class_id, points), ...]} following label spec v2."""
    root = ET.parse(svg_path).getroot()
    out = {"region": [], "structure": [], "opening": []}
    for g in root.iter(NS + "g"):                       # whole SVG = all floors
        gid = g.get("id", "")
        tokens = g.get("class", "").split()
        if tokens[:1] == ["Space"]:
            layer, cid = "region", 4                     # every Space, Outdoor included
        elif gid in ("Wall", "Column", "Railing"):
            layer, cid = "structure", 1
        elif gid == "Door":
            layer, cid = "opening", (4 if tokens[1:2] == ["None"] else 2)   # Door None: walkable gap
        elif gid == "Window":
            layer, cid = "opening", 3
        else:
            continue
        pts = _shape(g)
        if pts is not None:
            out[layer].append((cid, pts))
    return out


def make_mask(svg_path, h, w):
    m = np.zeros((h, w), np.uint8)
    p = polygons(svg_path)
    for layer in ("region", "structure", "opening"):
        for cid, pts in p[layer]:
            cv2.fillPoly(m, [pts], cid)
    return m
