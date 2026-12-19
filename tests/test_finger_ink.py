"""Ink written with a finger on a phone, as docs/native-set.md allows.

A finger writes bigger than a pen, and Trilium simulates its pressure (the stroke is saved with
`"s":1` and made-up pressure values). Neither may change what is read: line grouping and the
features only look at positions relative to the writing's own height, and never at pressure.
These are rule checks on hand-made pages, not accuracy numbers."""
import json
import random

import numpy as np
import pytest

from trilium_hwr.features import line_features
from trilium_hwr.ink import Stroke, build_note, encode_points, parse_ink
from trilium_hwr.lines import group_lines, group_lines_geometric, group_lines_order

KINDS = {"x": (-10, 0), "asc": (-18, 0), "desc": (-10, 7)}
PATTERN = ["x", "asc", "x", "desc", "x", "x", "asc", "desc", "x", "asc", "x", "x"]


def page(rows=4, pitch=25.0, order=None):
    """Rows of one-stroke letters written in `order`; returns (strokes, expected ids per row)."""
    rows_strokes = []
    for r in range(rows):
        base, x, out = 30 + r * pitch, 0.0, []
        for k in range(16):
            top, bottom = KINDS[PATTERN[(k + r) % len(PATTERN)]]
            pts = [(x, base + top), (x + 2, base + bottom), (x + 4, base + top), (x + 5, base + bottom)]
            out.append(Stroke(points=[(px, py, 0.5) for px, py in pts], width=1.5, id=f"r{r}-{k}"))
            x += 7 if k % 4 != 3 else 13
        rows_strokes.append(out)
    strokes = [s for r in (order or range(rows)) for s in rows_strokes[r]]
    return strokes, [[s.id for s in rs] for rs in rows_strokes]


def scaled(strokes, f, dx=0.0, dy=0.0):
    return [Stroke(points=[(x * f + dx, y * f + dy, p) for x, y, p in s.points], width=s.width * f, id=s.id)
            for s in strokes]


def with_pressure(strokes, seed=0):
    rng = random.Random(seed)
    return [Stroke(points=[(x, y, rng.random()) for x, y, _ in s.points], width=s.width, id=s.id)
            for s in strokes]


def ids(lines):
    return [[s.id for s in line.strokes] for line in lines]


@pytest.mark.parametrize("group", [group_lines, group_lines_order, group_lines_geometric],
                         ids=["robust", "order", "geometric"])
@pytest.mark.parametrize("factor", [0.2, 0.5, 3.0, 8.0])
def test_bigger_or_smaller_writing_splits_into_the_same_lines(group, factor):
    strokes, expected = page(rows=5, order=[0, 2, 1, 4, 3])
    assert ids(group(strokes)) == expected
    assert ids(group(scaled(strokes, factor, dx=1234.5, dy=-77.0))) == expected


@pytest.mark.parametrize("group", [group_lines, group_lines_order, group_lines_geometric],
                         ids=["robust", "order", "geometric"])
def test_pressure_does_not_change_the_lines(group):
    strokes, expected = page(rows=4)
    assert ids(group(with_pressure(strokes))) == ids(group(strokes)) == expected


@pytest.mark.parametrize("factor", [0.5, 3.0, 8.0])
def test_features_do_not_depend_on_the_size_of_the_writing(factor):
    strokes, _ = page(rows=1)
    a = line_features(strokes)
    b = line_features(scaled(strokes, factor, dx=500.0, dy=900.0))
    assert a.shape == b.shape and a.shape[0] > 0
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_features_ignore_pressure():
    strokes, _ = page(rows=1)
    np.testing.assert_array_equal(line_features(strokes), line_features(with_pressure(strokes, seed=3)))


def test_a_finger_stroke_with_simulated_pressure_reads_like_a_pen_stroke():
    """Trilium saves a finger's stroke with `"s":1` and pressure it made up from the speed."""
    pts = [(10.0, 20.0, 0.5), (12.5, 25.0, 0.5), (15.0, 20.0, 0.5)]
    pen = json.loads(build_note([pts]))
    finger = json.loads(build_note([pts]))
    finger["objects"][0]["s"] = 1
    finger["objects"][0]["p"] = encode_points([(x, y, p) for (x, y, _), p in zip(pts, (0.2, 0.9, 0.4))])
    a, b = parse_ink(pen).strokes[0], parse_ink(finger).strokes[0]
    assert [(x, y) for x, y, _ in a.points] == [(x, y) for x, y, _ in b.points]
    np.testing.assert_array_equal(line_features([a]), line_features([b]))
