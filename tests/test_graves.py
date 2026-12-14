"""graves-as-iamondb (v0.35.0): the Graves 6000 copy written out shaped like IAM-OnDB. Hand-made files, not real data."""
import collections
import io
import json

import numpy as np
import pytest

from trilium_hwr import iamondb, intervals
from trilium_hwr.__main__ import main
from trilium_hwr.brush import BrushFormatError
from trilium_hwr.graves import (GravesFormatError, convert, read_npy, recover_writers, split_lines,
                                strokes_from_offsets)


def _line(seed: int, n: int = 12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.zeros((n, 3), dtype=np.float32)
    pts[:, 1] = rng.uniform(0.2, 1.0, n)
    pts[:, 2] = rng.uniform(-0.5, 0.5, n)
    pts[n // 2 - 1, 0] = 1
    pts[-1, 0] = 1
    return pts


def make_graves(folder, texts):
    folder.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(texts), dtype=object)
    for i in range(len(texts)):
        arr[i] = _line(i)
    np.save(folder / "strokes.npy", arr, allow_pickle=True)
    (folder / "sentences.txt").write_text("\n".join(texts), encoding="utf-8")
    return folder / "strokes.npy", folder / "sentences.txt"


def make_deepwriting(folder, pairs, object_texts=False):
    folder.mkdir(parents=True, exist_ok=True)
    texts = np.array([t for t, _ in pairs], dtype=object if object_texts else None)
    np.savez(folder / "deepwriting_training.npz", texts=texts, subject_labels=np.array([s for _, s in pairs]),
             samples=np.array([0] * len(pairs)))


def test_offsets_become_absolute_points_y_down_with_inclusive_pen_up():
    pts = np.array([[0, 0, 0], [0, 1, 1], [1, 1, 0], [0, 0.5, -1], [1, 1, 0]], dtype=float)
    strokes = strokes_from_offsets(pts, scale=20)
    assert strokes == [[(0, 0), (20, -20), (40, -20)], [(50, 0), (70, 0)]]


def test_npy_reader_refuses_anything_but_arrays(tmp_path):
    arr = np.empty(1, dtype=object)
    arr[0] = collections.OrderedDict(a=1)
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=True)
    with pytest.raises(BrushFormatError, match="refused"):
        read_npy(buf.getvalue())
    with pytest.raises(GravesFormatError):
        read_npy(b"not numpy at all")


def test_all_lines_mode_groups_of_8_in_source_order_no_writer_ids(tmp_path):
    texts = [f"line number {i}" for i in range(20)]
    s, t = make_graves(tmp_path / "src", texts)
    out = tmp_path / "o"
    meta = convert(s, t, out)
    assert meta["writer_ids"] is False and meta["lines"] == {"test": 20} and meta["forms"] == {"test": 3}
    assert meta["source_matches_expected"] is False          # hand-made files, not the pre-registered copy
    samples = list(iamondb.iter_samples(out))
    assert [x.text for x in samples] == texts
    assert [x.line_id for x in samples[:9]][-2:] == ["g00-000-08", "g00-001-01"]
    parts = iamondb.load_split_lists(out)
    assert all(iamondb.assign_by_lists(x.line_id, parts) == "test" for x in samples)
    assert intervals.cluster_unit(out) == "form/note"       # no writer ids: never resample "writers"
    assert len(samples[0].strokes) == 2


def test_writer_recovery_is_exact_text_match():
    c = recover_writers(["a b", " c d ", "nothing"], [("a b", "1"), ("a b", "2"), ("c d", "3")])
    assert c == [frozenset({"1", "2"}), frozenset({"3"}), frozenset()]


def test_split_is_writer_disjoint_text_disjoint_and_deterministic():
    writers = [str(i) for i in range(30)]
    texts = [f"t{i}" for i in range(30)] + ["shared"] * 30 + ["two writers"]
    cands = [frozenset({w}) for w in writers] + [frozenset({w}) for w in writers] + [frozenset({"0", "1"})]
    part, part_of, why = split_lines(texts, cands, seed=1, n_test=5, n_val=3)
    assert split_lines(texts, cands, seed=1, n_test=5, n_val=3)[0] == part
    assert sorted(collections.Counter(part_of.values()).values()) == [3, 5, 22]
    for t, c, p in zip(texts, cands, part):
        if p is not None:
            assert all(part_of[w] == p for w in c)
    assert not any(p in ("train", "val1") for t, p in zip(texts, part) if t == "shared")   # test keeps it
    assert any(p == "test" for t, p in zip(texts, part) if t == "shared")
    assert part_of["0"] != part_of["1"]                       # seed 1 puts them apart (train / test)
    assert part[-1] is None and why["candidates in different parts"] == 1
    assert sum(why.values()) == sum(p is None for p in part)


def test_deepwriting_mode_writes_writer_coded_forms_and_intervals_use_writers(tmp_path):
    texts = [f"sentence {i}" for i in range(60)]
    s, t = make_graves(tmp_path / "src", texts)
    pairs = [(f"sentence {i}", i % 20) for i in range(58)]        # 2 lines have no match
    make_deepwriting(tmp_path / "dw", pairs, object_texts=True)
    out = tmp_path / "o"
    meta = convert(s, t, out, deepwriting=tmp_path / "dw", n_test=4, n_val=2)
    assert meta["writer_ids"] is True and meta["writer_match"] == {"one": 58, "several": 0, "none": 2}
    assert sum(meta["lines"].values()) + meta["unused_total"] == 60
    samples = list(iamondb.iter_samples(out))
    parts = iamondb.load_split_lists(out)
    seen = {}
    for x in samples:
        assert x.line_id[0] == "m"
        p = iamondb.assign_by_lists(x.line_id, parts)
        assert seen.setdefault(x.line_id[:3], p) == p              # one part per writer
    train_texts = {x.text for x in samples if iamondb.assign_by_lists(x.line_id, parts) == "train"}
    test_texts = {x.text for x in samples if iamondb.assign_by_lists(x.line_id, parts) == "test"}
    assert not train_texts & test_texts
    assert intervals.cluster_unit(out) == "writer"
    m = json.loads((out / "GRAVES-AS-IAMONDB.json").read_text())
    assert m["split"]["n_test"] == 4 and set(m["part_of_writer"].values()) == {"train", "val1", "test"}


def test_count_mismatch_is_refused(tmp_path):
    s, t = make_graves(tmp_path / "src", ["a", "b", "c"])
    t.write_text("a\nb", encoding="utf-8")
    with pytest.raises(GravesFormatError, match="3 stroke arrays but 2 text lines"):
        convert(s, t, tmp_path / "o")


def test_cli_prints_counts_and_overlap(tmp_path, capsys):
    s, t = make_graves(tmp_path / "src", [f"x {i}" for i in range(9)])
    s2, t2 = make_graves(tmp_path / "src2", ["x 3", "other"])
    convert(s2, t2, tmp_path / "other")
    assert main(["graves-as-iamondb", "--strokes", str(s), "--sentences", str(t), "--out", str(tmp_path / "o"),
                 "--check-overlap", str(tmp_path / "other")]) == 0
    printed = capsys.readouterr().out
    assert "DOES NOT match the pre-registered files" in printed
    assert "test 9 in 2 forms of 8" in printed
    assert "text overlap with" in printed and ": 1 of 9 labels" in printed
    with pytest.raises(FileExistsError):
        main(["graves-as-iamondb", "--strokes", str(s), "--sentences", str(t), "--out", str(tmp_path / "o")])
