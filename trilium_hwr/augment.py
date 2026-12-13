"""Training-time data augmentation for stroke features: off unless asked for (`train --augment`).

Whether to use it, and with which ranges, is part of the recogniser design (pairing item 2):
this module only makes the option exist.

The idea in one line: the features are movements (dx, dy) between points, so any linear change
of the handwriting's shape - leaning it, stretching it sideways, turning it a little - is a 2x2
matrix applied to every (dx, dy) row. Applying it to the movements gives exactly the movements of
the transformed strokes (the matrix of a sum is the sum of the matrices), so there is no need to
go back to the ink.

Per training line, a random matrix is drawn from AugmentConfig's ranges:
- slant: shear, x moves by -slant * y (y points down, so a positive slant leans the tops of the
  letters to the right) - people slant their writing differently;
- stretch: sideways scale 1 +/- stretch - narrow vs wide writing;
- rotate: a small turn of the whole line, radians - lines written uphill or downhill;
- jitter: optional per-point noise on the movements (line-heights), off by default.
There is no overall size change: features are already divided by the line's height.
pen_up (column 2), each line's first row (the start point, always 0, 0) and the padding after
x_len are never touched. The movements are no longer exactly `step` long after a stretch; that
changes the point density a little, which is itself a realistic variation.

Validation and test data are never augmented (train.fit applies this to training batches only).
To see what the ranges do before choosing them: `python -m trilium_hwr features-check ...
--augment-preview 6` draws a few real lines next to augmented versions of them (preview() below).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    slant: float = 0.2      # shear factor drawn from [-slant, +slant]
    stretch: float = 0.15   # sideways scale drawn from [1 - stretch, 1 + stretch]
    rotate: float = 0.05    # radians drawn from [-rotate, +rotate] (0.05 rad ~ 3 degrees)
    jitter: float = 0.0     # s.d. of noise added to each movement, in line-heights
    seed: int = 0           # the same seed gives the same augmented batches

    def describe(self) -> str:
        return (f"slant +/-{self.slant}, stretch +/-{self.stretch}, rotate +/-{self.rotate} rad, "
                f"jitter {self.jitter}, seed {self.seed}")


def matrix(slant: float = 0.0, stretch: float = 1.0, rotate: float = 0.0) -> np.ndarray:
    """2x2 matrix: stretch x, then shear by slant, then rotate. Acts on column vectors (dx, dy)."""
    s = np.array([[stretch, 0.0], [0.0, 1.0]])
    k = np.array([[1.0, -slant], [0.0, 1.0]])
    c, n = math.cos(rotate), math.sin(rotate)
    r = np.array([[c, -n], [n, c]])
    return r @ k @ s


def random_params(cfg: AugmentConfig, rng: np.random.Generator) -> dict[str, float]:
    """One line's draw: slant, stretch and rotate (in that order, so a seed always gives the same
    lines)."""
    return {"slant": float(rng.uniform(-cfg.slant, cfg.slant)),
            "stretch": float(rng.uniform(1 - cfg.stretch, 1 + cfg.stretch)),
            "rotate": float(rng.uniform(-cfg.rotate, cfg.rotate))}


def random_matrix(cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    return matrix(**random_params(cfg, rng))


def apply_matrix(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """(T, F) features with columns dx, dy, pen_up... -> a new array, movements mapped by m."""
    out = x.copy()
    out[:, :2] = (x[:, :2].astype(np.float64) @ m.T).astype(x.dtype)
    return out


def augment_batch(x: np.ndarray, x_len: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """A padded batch (B, T, F) -> a new, augmented batch: one random matrix per line, applied to
    rows 1..x_len-1 (row 0 is the start point; the rest is padding). The input is not changed."""
    out = x.copy()
    for i, n in enumerate(np.asarray(x_len).tolist()):
        if n >= 2:
            out[i, :n] = augment_line(x[i, :n], cfg, rng)[0]
    return out


def augment_line(x: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
    """One unpadded line (T, F) -> (augmented copy, the slant/stretch/rotate drawn for it). Row 0
    (the start point) and pen_up are kept. Training (augment_batch) and the preview both use this,
    so the preview shows exactly what training would see."""
    params = random_params(cfg, rng)
    out = x.copy()
    if len(x) < 2:
        return out, params
    rows = apply_matrix(x[1:], matrix(**params))
    if cfg.jitter:
        rows[:, :2] += rng.normal(0.0, cfg.jitter, size=(len(x) - 1, 2)).astype(x.dtype)
    out[1:] = rows
    return out, params


def preview(x: np.ndarray, cfg: AugmentConfig, n: int, seed: int | None = None) -> list[tuple[np.ndarray, dict[str, float] | None]]:
    """The line as the model sees it, then `n` augmented versions of it, each with its draw (None
    for the original): what `features-check --augment-preview` draws, so the ranges can be judged by
    eye before choosing them. Seeded (`seed`, else cfg.seed): the same call gives the same pictures."""
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    return [(x.copy(), None)] + [augment_line(x, cfg, rng) for _ in range(n)]
