"""Stroke features: what an online recogniser reads instead of pixels.

Default (pairing item 2 confirms or changes it): one row per point, (dx, dy, pen_up).
- Each stroke is resampled to points `step` line-heights apart. Trilium and IAM-OnDB sample the
  pen at different rates and Trilium keeps no timing, so spacing-based resampling makes ink from
  both look alike to the model (and keeps sequences short).
- Coordinates are divided by the line's height (the y-range of all its points), so the size of
  the writing doesn't matter; y points down, as in Trilium and IAM-OnDB.
- dx, dy = movement since the previous point (0, 0 for the first point of the line).
- pen_up = 1 on the first point of every stroke after the first: the pen was lifted to get there.
No timing and no pressure: IAM-OnDB has no pressure and Trilium has no per-point time.
"""
from __future__ import annotations

import math

import numpy as np

from .ink import Stroke

DEFAULT_STEP = 0.05  # line-heights between resampled points
FEATURES = ("dx", "dy", "pen_up")


def resample(points: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    """Points along the polyline every `step` units of arc length, keeping both ends."""
    if step <= 0:
        raise ValueError("step must be positive")
    if len(points) < 2:
        return list(points)
    out = [points[0]]
    carried = 0.0  # arc length since the last emitted point
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg == 0:
            continue
        pos = step - carried  # distance into this segment of the next point
        while pos <= seg:
            t = pos / seg
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
            pos += step
        carried = seg - (pos - step)
    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


def line_height(strokes: list[Stroke]) -> float:
    ys = [p[1] for s in strokes for p in s.points]
    return max(max(ys) - min(ys), 1e-6) if ys else 1.0


def line_features(strokes: list[Stroke], step: float = DEFAULT_STEP) -> np.ndarray:
    """(N, 3) float32 array of (dx, dy, pen_up) for one text line, strokes in writing order."""
    strokes = [s for s in strokes if s.points]
    if not strokes:
        return np.zeros((0, len(FEATURES)), dtype=np.float32)
    h = line_height(strokes)
    x0 = min(p[0] for s in strokes for p in s.points)
    y0 = min(p[1] for s in strokes for p in s.points)
    rows: list[tuple[float, float, float]] = []
    prev = None
    for i, s in enumerate(strokes):
        pts = resample([((x - x0) / h, (y - y0) / h) for x, y, _ in s.points], step)
        for j, (x, y) in enumerate(pts):
            dx, dy = (0.0, 0.0) if prev is None else (x - prev[0], y - prev[1])
            rows.append((dx, dy, 1.0 if (j == 0 and i > 0) else 0.0))
            prev = (x, y)
    return np.asarray(rows, dtype=np.float32)


def reconstruct(features: np.ndarray) -> list[list[tuple[float, float]]]:
    """Strokes back from features (normalised units): for checks and for drawing what the model
    saw. Inverse of line_features up to the resampling and the scale."""
    strokes: list[list[tuple[float, float]]] = []
    x = y = 0.0
    for dx, dy, pen_up in features.tolist():
        x, y = x + dx, y + dy
        if pen_up or not strokes:
            strokes.append([])
        strokes[-1].append((x, y))
    return strokes
