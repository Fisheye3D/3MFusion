"""Color Split AI Assist: tells painted details from stray spots.

A painted model that was made from a picture is often full of specks that nobody painted. Dropping everything small would
take real details along, such as the light spot in an eye. So a small model of 300 decision trees looks at 16 measures of
each spot: its size, width and shape, the colors around it, and how many like it are near. It was trained on made-up models
only, whose right paint is known (scripts/train_stray.py). It ships with the program, needs no download and never decides:
it makes a proposal that the user sees first. Nothing here is loaded unless the assist is switched on and used."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..model import Paint
from .details import Details, measure
from .surface import face_areas

MODEL = Path(__file__).resolve().parents[1] / "app/assets/stray.npz"
MEASURES = ("width", "area", "perimeter", "compact", "faces", "neighbours", "first share", "second share", "share of its color",
            "like it near", "area of those", "distance to its color", "off the mix", "color gap", "roughness", "largest neighbour")
LARGEST = 20.0          # mm2, larger areas are never called stray
SMALL = 5.0
LIMITS = {"careful": 0.06, "normal": 0.35}      # a spot goes when its chance of being real is below this


def measures(paint: Paint, colors) -> tuple[Details, np.ndarray]:
    """One row of MEASURES for every painted region. colors: the color of every label, 0 to 255."""
    d = measure(paint)
    n, k, colors = len(d.area), int(d.label.max()) + 1, np.asarray(colors, float)
    a, b, length = d.edges
    a, b, length = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([length, length])
    around = np.bincount(a, length, minlength=n)
    share = np.bincount(a * k + d.label[b], length, minlength=n * k).reshape(n, k) / np.maximum(around, 1e-9)[:, None]
    order = np.argsort(-share, axis=1)
    every = np.arange(n)
    one, two = order[:, 0], order[:, min(1, k - 1)]
    first, second = share[every, one], share[every, two] if k > 1 else np.zeros(n)
    c1, c2, own = colors[one], colors[two], colors[d.label]
    way = c2 - c1                               # a converted border often has specks of a color between the two beside it
    t = np.clip(((own - c1) * way).sum(1) / np.maximum((way * way).sum(1), 1), 0, 1)
    mix = np.where(second < 0.05, 1, np.linalg.norm(own - c1 - t[:, None] * way, axis=1) / 255)
    middle, size = paint.vertices[paint.faces].mean(1), face_areas(paint.vertices, paint.faces)
    centre = np.stack([np.bincount(d.region, middle[:, i] * size, minlength=n) for i in range(3)], 1) / np.maximum(d.area, 1e-12)[:, None]
    near, near_area, gap = np.zeros(n), np.zeros(n), np.full(n, 50.0)
    small = d.area < SMALL
    for c in range(k):
        i = np.flatnonzero((d.label == c) & small)
        if not len(i):
            continue
        pairs = cKDTree(centre[i]).query_pairs(3.0, output_type="ndarray")
        p, q = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
        near[i] = np.bincount(p, minlength=len(i))
        near_area[i] = d.area[i] + np.bincount(p, d.area[i[q]], minlength=len(i))
        large = (d.label[d.region] == c) & ~small[d.region]
        if large.any():
            gap[i] = np.minimum(cKDTree(middle[large]).query(centre[i], distance_upper_bound=50, workers=-1)[0], 50)
    largest = np.zeros(n)
    np.maximum.at(largest, a, d.area[b])
    total = np.bincount(d.label, d.area, minlength=k)[d.label]
    return d, np.stack([np.minimum(d.width, 50), np.minimum(d.area, 500), np.minimum(around, 500), 4 * np.pi * d.area / np.maximum(around, 1e-9) ** 2,
                        np.minimum(np.bincount(d.region, minlength=n), 5000), (share > 0.02).sum(1), first, second, d.area / np.maximum(total, 1e-9),
                        near, near_area, gap, mix, np.linalg.norm(own - c1, axis=1) / 255,
                        around / np.maximum(2 * np.sqrt(np.pi * d.area), 1e-9), np.minimum(largest, 500)], 1)


@lru_cache(1)
def _trees() -> dict:
    with np.load(MODEL, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def chance_real(x: np.ndarray) -> np.ndarray:
    """How likely each spot is a real detail, from 0 to 1."""
    m = _trees()
    total = np.full(len(x), float(m["start"]))
    rows = np.arange(len(x))
    for root in m["roots"]:
        at = np.full(len(x), root)
        while True:
            go = m["left"][at] > 0
            if not go.any():
                break
            down = np.where(x[rows, m["feature"][at]] <= m["limit"][at], m["left"][at], m["right"][at])
            at = np.where(go, root + down, at)
        total += m["value"][at]
    return 1 / (1 + np.exp(-total))


def find(paint: Paint, colors, level: str = "careful", only=None) -> tuple[Details, np.ndarray]:
    """The regions that look like stray spots. only: a set of labels to look at, or None for all."""
    d, x = measures(paint, colors)
    ask = d.area < LARGEST
    if only is not None:
        ask &= np.isin(d.label, list(only))
    ask[np.setdiff1d(np.arange(len(ask)), np.concatenate([d.edges[0], d.edges[1]]))] = False       # a shell of its own has nothing around it
    i = np.flatnonzero(ask)
    return d, i[chance_real(x[i]) < LIMITS[level]] if len(i) else i
