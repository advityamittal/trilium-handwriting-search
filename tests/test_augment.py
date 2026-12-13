"""Training-time augmentation (augment.py) on hand-made strokes: the geometry, what is never
touched, determinism. Plumbing only - whether augmentation helps is for real data to show.
(The fit()/CLI checks with augmentation on are in test_train.py, which needs PyTorch.)"""
import numpy as np
import pytest

from trilium_hwr.augment import AugmentConfig, apply_matrix, augment_batch, matrix, random_matrix
from trilium_hwr.charset import Charset
from trilium_hwr.dataset import make_examples, pad_batch
from trilium_hwr.features import line_features, reconstruct
from trilium_hwr.ink import Stroke


def S(pts):
    return Stroke(points=[(x, y, 0.5) for x, y in pts], width=1.0)


LINE = [S([(0, 0), (3, 10), (6, 0)]), S([(8, 5), (12, 5)]), S([(14, 0), (14, 10)])]


def batch():
    cs = Charset("ab")
    ex, _ = make_examples([("l1", "ab", LINE), ("l2", "a", LINE[:2])], cs)
    return pad_batch(ex)


def test_a_matrix_on_the_movements_moves_the_whole_drawing():
    # (dx, dy) are movements, so mapping each one by M maps every reconstructed point by M.
    f = line_features(LINE, step=0.1)
    m = matrix(slant=0.3, stretch=1.2, rotate=0.1)
    before = reconstruct(f)
    after = reconstruct(apply_matrix(f, m))
    assert [len(s) for s in after] == [len(s) for s in before]  # same strokes, same points
    for sb, sa in zip(before, after):
        want = np.asarray(sb) @ m.T
        assert np.allclose(np.asarray(sa), want, atol=1e-5)


def test_positive_slant_leans_tops_to_the_right():
    bar = line_features([S([(0, 0), (0, 10)])], step=0.1)  # drawn top to bottom (y down)
    pts = reconstruct(apply_matrix(bar, matrix(slant=0.2)))[0]
    top, bottom = pts[0], pts[-1]
    assert top[0] > bottom[0] and top[0] - bottom[0] == pytest.approx(0.2, abs=1e-5)


def test_pen_lifts_first_row_padding_and_input_are_untouched():
    b = batch()
    x = b["x"]
    keep = x.copy()
    out = augment_batch(x, b["x_len"], AugmentConfig(jitter=0.05), np.random.default_rng(0))
    assert np.array_equal(x, keep)  # the input batch is not changed
    assert out.dtype == x.dtype and out.shape == x.shape
    assert np.array_equal(out[:, :, 2], x[:, :, 2])  # pen_up
    assert np.array_equal(out[:, 0], x[:, 0])  # each line's start point
    n = int(b["x_len"][1])
    assert np.array_equal(out[1, n:], x[1, n:]) and not out[1, n:].any()  # padding stays zero
    assert not np.allclose(out[0, 1:], x[0, 1:])  # the movements did change


def test_zero_ranges_give_bit_identical_batches():
    b = batch()
    none = AugmentConfig(slant=0.0, stretch=0.0, rotate=0.0, jitter=0.0)
    assert np.array_equal(augment_batch(b["x"], b["x_len"], none, np.random.default_rng(1)), b["x"])


def test_deterministic_for_a_seed_and_one_draw_per_line():
    b = batch()
    cfg = AugmentConfig(jitter=0.01)
    one = augment_batch(b["x"], b["x_len"], cfg, np.random.default_rng(cfg.seed))
    two = augment_batch(b["x"], b["x_len"], cfg, np.random.default_rng(cfg.seed))
    assert np.array_equal(one, two)
    other = augment_batch(b["x"], b["x_len"], cfg, np.random.default_rng(cfg.seed + 1))
    assert not np.array_equal(one, other)


def test_draws_stay_inside_the_ranges():
    cfg = AugmentConfig(slant=0.2, stretch=0.15, rotate=0.05)
    rng = np.random.default_rng(3)
    for _ in range(200):
        m = random_matrix(cfg, rng)
        # m = R(theta) @ shear(s) @ stretch(k); its determinant is the stretch alone
        k = np.linalg.det(m)
        assert 0.85 - 1e-9 <= k <= 1.15 + 1e-9
        theta = np.arctan2(m[1, 0], m[0, 0])  # the first column is R @ (k, 0)
        assert abs(theta) <= 0.05 + 1e-9
    assert "slant +/-0.2" in cfg.describe() and "seed 0" in cfg.describe()


# --- preview (v0.11.0: features-check --augment-preview) ----------------------------------------

def test_preview_shows_exactly_what_training_would_draw():
    from trilium_hwr.augment import augment_line, preview
    x = line_features(LINE, step=0.1)
    cfg = AugmentConfig(jitter=0.01)
    rows = preview(x, cfg, 3, seed=7)
    assert len(rows) == 4 and rows[0][1] is None and np.array_equal(rows[0][0], x)
    rng = np.random.default_rng(7)
    for got, params in rows[1:]:
        want, want_params = augment_line(x, cfg, rng)
        assert np.array_equal(got, want) and params == want_params
    # a batch of three copies of the line, same seed: augment_batch makes the same three lines
    batch = augment_batch(np.stack([x] * 3), np.array([len(x)] * 3), cfg, np.random.default_rng(7))
    assert all(np.array_equal(batch[i], rows[i + 1][0]) for i in range(3))


def test_preview_is_seeded_and_draws_stay_in_the_ranges():
    from trilium_hwr.augment import preview
    x = line_features(LINE, step=0.1)
    cfg = AugmentConfig(slant=0.1, stretch=0.05, rotate=0.02)
    a, b = preview(x, cfg, 5, seed=1), preview(x, cfg, 5, seed=1)
    assert all(np.array_equal(r[0], s[0]) for r, s in zip(a, b))
    assert not np.array_equal(a[1][0], preview(x, cfg, 1, seed=2)[1][0])
    for _, p in a[1:]:
        assert abs(p["slant"]) <= 0.1 and 0.95 <= p["stretch"] <= 1.05 and abs(p["rotate"]) <= 0.02
    assert np.array_equal(preview(x, cfg, 0)[0][0], x) and len(preview(x, cfg, 0)) == 1


# --- train range flags (v0.12.0: train --augment --aug-slant ...) -------------------------------

@pytest.mark.parametrize("extra, message", [
    (["--aug-slant", "0.3"], "use --aug-slant together with --augment"),
    (["--aug-slant", "0.3", "--aug-jitter", "0.1"], "use --aug-slant, --aug-jitter together with --augment"),
    (["--augment", "--aug-rotate", "-0.1"], "--aug-rotate must be 0 or more"),
    (["--augment", "--aug-stretch", "1.0"], "--aug-stretch must be below 1"),
])
def test_cli_train_refuses_bad_range_flags_before_reading_data(tmp_path, capsys, extra, message):
    from trilium_hwr.__main__ import main
    # no data and no model module exist: the flags are checked first, so the refusal names them
    args = ["train", "--iamondb", str(tmp_path / "nothing"), "--splits", str(tmp_path / "nothing"),
            "--model-module", "no_such_module:build", "--out", str(tmp_path / "run")]
    assert main(args + extra) == 2
    assert f"cannot start: {message}" in capsys.readouterr().out
    assert not (tmp_path / "run").exists()


def test_train_range_flags_build_the_config():
    import argparse

    from trilium_hwr.__main__ import _train_augment
    def ns(augment, **kw):
        base = {f"aug_{k}": None for k in ("slant", "stretch", "rotate", "jitter")}
        return argparse.Namespace(augment=augment, seed=4, **{**base, **kw})
    assert _train_augment(ns(False)) == (None, None)
    assert _train_augment(ns(True)) == (AugmentConfig(seed=4), None)  # the defaults, as before v0.12.0
    cfg, problem = _train_augment(ns(True, aug_slant=0.0, aug_rotate=0.1))
    assert problem is None and cfg == AugmentConfig(slant=0.0, rotate=0.1, seed=4)
