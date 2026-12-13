"""Stroke features, the CTC alphabet and batching. Hand-made strokes; plumbing, not accuracy."""
import math

import numpy as np
import pytest

from test_eval import iam_with_lists
from trilium_hwr.__main__ import main
from trilium_hwr.charset import BLANK, Charset, ctc_min_frames
from trilium_hwr.dataset import length_batches, make_examples, pad_batch, padding_share
from trilium_hwr.features import line_features, reconstruct, resample
from trilium_hwr.ink import Stroke


def S(pts):
    return Stroke(points=[(x, y, 0.5) for x, y in pts], width=1.0)


def test_resample_spacing_and_ends():
    out = resample([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], 0.25)
    assert out[0] == (0.0, 0.0) and out[-1] == (1.0, 1.0)
    gaps = [math.dist(a, b) for a, b in zip(out, out[1:])]
    assert all(g == pytest.approx(0.25) for g in gaps) and len(out) == 9
    assert resample([(3.0, 4.0)], 0.1) == [(3.0, 4.0)]
    assert resample([(0.0, 0.0), (0.0, 0.0), (0.1, 0.0)], 0.25) == [(0.0, 0.0), (0.1, 0.0)]
    with pytest.raises(ValueError):
        resample([(0, 0), (1, 1)], 0)


def test_features_pen_up_and_deltas():
    strokes = [S([(0, 0), (0, 10)]), S([(5, 0), (5, 10)])]  # two vertical bars, height 10
    f = line_features(strokes, step=0.5)
    assert f.dtype == np.float32 and f.shape[1] == 3
    assert f[0].tolist() == [0.0, 0.0, 0.0]
    pen = f[:, 2].tolist()
    assert pen.count(1.0) == 1 and pen.index(1.0) == 3  # 3 points for the first bar (0, .5, 1)
    assert f[3, 0] == pytest.approx(0.5) and f[3, 1] == pytest.approx(-1.0)  # jump to the next bar
    assert float(f[:, 1].sum()) == pytest.approx(1.0)  # top of the line to the bottom


def test_features_ignore_size_and_position():
    a = [S([(0, 0), (3, 10), (6, 0)]), S([(8, 5), (9, 5)])]
    b = [S([(100 + 4 * x, 50 + 4 * y) for x, y, _ in s.points]) for s in a]
    assert np.allclose(line_features(a), line_features(b), atol=1e-5)


def test_reconstruct_gives_back_the_strokes():
    strokes = [S([(0, 0), (0, 10)]), S([(5, 0), (5, 10)])]
    back = reconstruct(line_features(strokes, step=0.5))
    assert len(back) == 2
    assert back[1][0] == pytest.approx((0.5, 0.0)) and back[1][-1] == pytest.approx((0.5, 1.0))
    assert line_features([]).shape == (0, 3)


def test_charset_build_encode_decode():
    cs = Charset.from_texts(["abba", "cab"])
    assert cs.chars == "abc" and cs.num_classes == 4  # a=3, b=3 (tie -> code point), c=1
    assert cs.encode("cab") == [3, 1, 2] and cs.decode([3, 1, 2]) == "cab"
    with pytest.raises(KeyError, match="'z'"):
        cs.encode("az")
    assert Charset.from_json(cs.to_json()).chars == "abc"
    assert Charset.from_texts(["aab"], min_count=2).chars == "a"


def test_greedy_decode_merges_repeats_and_drops_blanks():
    cs = Charset("ab")
    a, b = 1, 2
    assert cs.decode_greedy([a, a, BLANK, a, b, b, BLANK]) == "aab"
    assert cs.decode_greedy([BLANK, BLANK]) == ""


def test_ctc_min_frames():
    assert ctc_min_frames([1, 2, 3]) == 3
    assert ctc_min_frames([1, 1, 2, 2, 2]) == 8


def test_examples_skip_with_reasons_and_pad():
    cs = Charset("ab")
    long_line = [S([(0, 0), (0, 10)]), S([(5, 0), (5, 10)])]  # ~42 points at the default step
    lines = [("l1", "ab", long_line), ("l2", "abz", long_line), ("l3", "abababab", [S([(0, 0)])])]
    ex, skipped = make_examples(lines, cs)
    assert [e.id for e in ex] == ["l1"]
    assert [s.id for s in skipped] == ["l2", "l3"]
    assert "not in the alphabet: z" in skipped[0].reason and "too short" in skipped[1].reason
    ex2 = ex + [ex[0].__class__("l4", "a", ex[0].x[:5], [1])]
    batch = pad_batch(ex2)
    assert batch["x"].shape == (2, len(ex[0].x), 3) and batch["x_len"].tolist() == [len(ex[0].x), 5]
    assert batch["y"].tolist() == [[1, 2], [1, BLANK]] and batch["y_len"].tolist() == [2, 1]
    with pytest.raises(ValueError):
        pad_batch([])


def test_length_batches_cover_everything_once_and_group_lengths():
    lengths = [5, 50, 6, 51, 7, 52, 8, 53]
    batches = length_batches(lengths, 2, seed=1)
    assert sorted(i for b in batches for i in b) == list(range(8))
    assert batches == length_batches(lengths, 2, seed=1)
    for b in batches:
        assert abs(lengths[b[0]] - lengths[b[-1]]) <= 1
    with pytest.raises(ValueError):
        length_batches(lengths, 0)


def test_padding_share():
    cs = Charset("a")
    ex, _ = make_examples([("a", "a", [S([(0, 0), (0, 10)])]), ("b", "a", [S([(0, 0), (0, 10), (0, 0)])])], cs)
    assert padding_share(ex, [[0], [1]]) == 0.0
    assert 0 < padding_share(ex, [[0, 1]]) < 0.5


def test_cli_features_check(tmp_path, capsys):
    root = iam_with_lists(tmp_path)
    assert main(["features-check", "--iamondb", str(root), "--splits", str(root), "--part", "train"]) == 0
    out = capsys.readouterr().out
    assert "lines: 1  alphabet:" in out and "frame stride 4:" in out
    assert main(["features-check", "--iamondb", str(root)]) == 2


def test_cli_augment_preview_draws_pngs_and_their_draws(tmp_path, capsys):
    from PIL import Image
    root = iam_with_lists(tmp_path / "db")
    out = tmp_path / "prev"
    args = ["features-check", "--iamondb", str(root), "--splits", str(root), "--part", "train",
            "--augment-preview", "2", "--preview-out", str(out)]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "augment preview: slant +/-0.2, stretch +/-0.15, rotate +/-0.05 rad" in text
    assert "to train with these ranges: train ... --augment --aug-slant 0.2 --aug-stretch 0.15 --aug-rotate 0.05 --aug-jitter 0.0" in text
    png = out / "a01-000u-01.png"
    assert Image.open(png).size[1] == 2 * 24 + 3 * 72 + 2 * 24  # the line + 2 augmented rows, stacked
    report = (out / "preview.txt").read_text()
    assert "label: A MOVE to stop" in report and "row 3: slant" in report and "row 4" not in report
    first = png.read_bytes()
    assert main(args + ["--slant", "0", "--stretch", "0", "--rotate", "0"]) == 0
    assert "slant +/-0.0, stretch +/-0.0, rotate +/-0.0 rad" in capsys.readouterr().out
    assert png.read_bytes() != first  # zero ranges: every row is the line itself
    assert main(args) == 0 and png.read_bytes() == first  # same seed, same picture


def test_cli_features_check_without_preview_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = iam_with_lists(tmp_path / "db")
    assert main(["features-check", "--iamondb", str(root), "--splits", str(root), "--part", "train"]) == 0
    assert not (tmp_path / "augment-preview").exists()
