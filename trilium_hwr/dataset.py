"""Training data plumbing, independent of the model: lines -> (features, label ids), batches.

Batches are padded numpy arrays (any framework can wrap them): x (B, T, F) float32, x_len (B,),
y (B, L) int64 padded with the blank id, y_len (B,). Lines are grouped by length so little of a
batch is padding, and the batch order is shuffled with a fixed seed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .charset import BLANK, Charset, ctc_min_frames
from .features import DEFAULT_STEP, line_features
from .ink import Stroke


@dataclass
class Example:
    id: str
    text: str
    x: np.ndarray        # (T, F)
    y: list[int]


@dataclass
class Skipped:
    id: str
    reason: str


def make_examples(lines: list[tuple[str, str, list[Stroke]]], charset: Charset,
                  step: float = DEFAULT_STEP, frame_stride: int = 1) -> tuple[list[Example], list[Skipped]]:
    """(id, text, strokes) -> examples. A line is skipped, with the reason kept, if its text has
    characters outside the alphabet or its ink is too short for CTC after the model shortens it
    by `frame_stride`."""
    examples: list[Example] = []
    skipped: list[Skipped] = []
    for line_id, text, strokes in lines:
        missing = charset.unknown(text)
        if missing:
            skipped.append(Skipped(line_id, f"characters not in the alphabet: {''.join(sorted(missing))}"))
            continue
        x = line_features(strokes, step=step)
        y = charset.encode(text)
        frames = len(x) // frame_stride
        if frames < ctc_min_frames(y):
            skipped.append(Skipped(line_id, f"too short for its label ({frames} frames, need {ctc_min_frames(y)})"))
            continue
        examples.append(Example(line_id, text, x, y))
    return examples, skipped


def pad_batch(examples: list[Example]) -> dict[str, np.ndarray]:
    if not examples:
        raise ValueError("empty batch")
    b = len(examples)
    t = max(len(e.x) for e in examples)
    l = max(len(e.y) for e in examples)
    f = examples[0].x.shape[1]
    x = np.zeros((b, t, f), dtype=np.float32)
    y = np.full((b, l), BLANK, dtype=np.int64)
    for i, e in enumerate(examples):
        x[i, : len(e.x)] = e.x
        y[i, : len(e.y)] = e.y
    return {"x": x, "x_len": np.array([len(e.x) for e in examples], dtype=np.int64),
            "y": y, "y_len": np.array([len(e.y) for e in examples], dtype=np.int64)}


def length_batches(lengths: list[int], batch_size: int, seed: int = 0) -> list[list[int]]:
    """Indices grouped into batches of similar length; every index exactly once; batch order
    shuffled with `seed` (same seed, same order)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batches = [order[i: i + batch_size] for i in range(0, len(order), batch_size)]
    random.Random(seed).shuffle(batches)
    return batches


def padding_share(examples: list[Example], batches: list[list[int]]) -> float:
    """Fraction of x cells that are padding over all batches (lower is better)."""
    total = used = 0
    for batch in batches:
        t = max(len(examples[i].x) for i in batch)
        total += t * len(batch)
        used += sum(len(examples[i].x) for i in batch)
    return 1 - used / total if total else 0.0
