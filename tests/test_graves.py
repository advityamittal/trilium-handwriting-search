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


# --- v0.39.0: the split the 2026-12-14 fine-tune used, reproduced; --split-file -----------------

def reference_split(texts, pairs, seed=20261213):
    """The one-off procedure that made the 2026-12-14 split, restated line for line as a test
    oracle: whitespace-collapsed texts, writers sorted as numbers, random.Random(seed).shuffle,
    40 test / 12 val / rest train, all candidates in one part, train drops test/val texts, val
    drops test texts. Returns the saved-split dict."""
    import random
    t2w = collections.defaultdict(set)
    for t, w in pairs:
        t2w[" ".join(str(t).split())].add(int(w))
    T = [" ".join(t.split()) for t in texts]
    W = [sorted(t2w.get(t, set())) for t in T]
    writers = sorted({w for s in W for w in s})
    random.Random(seed).shuffle(writers)
    test_w, val_w, train_w = set(writers[:40]), set(writers[40:52]), set(writers[52:])

    def bucket(s):
        if not s:
            return None
        if set(s) <= test_w:
            return "test"
        if set(s) <= val_w:
            return "val"
        if set(s) <= train_w:
            return "train"
        return None
    B = [bucket(s) for s in W]
    test_txt = {T[i] for i, b in enumerate(B) if b == "test"}
    val_txt = {T[i] for i, b in enumerate(B) if b == "val"}
    for i, b in enumerate(B):
        if b == "train" and (T[i] in test_txt or T[i] in val_txt):
            B[i] = None
        if b == "val" and T[i] in test_txt:
            B[i] = None
    from trilium_hwr.graves import SPLIT_RULE
    return {"seed": seed, "rule": SPLIT_RULE, "test_writers": sorted(test_w), "val_writers": sorted(val_w), "part": B}


def iam_like(seed, n_writers=300, n_lines=1500):
    """Hand-made stand-in for the real files: writers with ids 0..n (some never used), shared texts
    (IAM reuses texts across writers), whitespace variants of the same text, lines no writer wrote."""
    rng = np.random.default_rng(seed)
    pool = [f"shared text {k} of the pool" for k in range(n_lines // 20)]
    pairs, texts = [], []
    for i in range(n_lines):
        if rng.random() < 0.07:
            texts.append(f"nobody wrote line {i}")
            continue
        t = pool[int(rng.integers(len(pool)))] if rng.random() < 0.3 else f"line {i} of its own"
        w = int(rng.integers(n_writers))
        pairs.append((t, w))
        if rng.random() < 0.2:                                 # IAM-style: another writer wrote it too
            pairs.append((t, min(n_writers - 1, w + int(rng.integers(1, 4)))))
        texts.append(t.replace(" of ", "  of ") if rng.random() < 0.1 else t)   # stray double spaces
    return texts, pairs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_equals_the_one_off_procedure(seed):
    from trilium_hwr.graves import split_json
    texts, pairs = iam_like(seed)
    ref = reference_split(texts, pairs)
    cands = recover_writers(texts, [(t, str(w)) for t, w in pairs])
    part, part_of, why = split_lines(texts, cands)
    mine = split_json(part, part_of, 20261213)
    assert mine["part"] == ref["part"]
    assert mine == ref
    assert json.dumps(mine) == json.dumps(ref)                    # the saved file would be byte-identical


def test_split_counts_pinned_on_a_fixed_fixture():
    texts, pairs = iam_like(7)
    cands = recover_writers(texts, [(t, str(w)) for t, w in pairs])
    part, part_of, why = split_lines(texts, cands)
    assert collections.Counter(part_of.values()) == {"test": 40, "val1": 12, "train": 248}
    assert collections.Counter(part) == {"train": 909, "test": 103, "val1": 30, None: 458}
    assert why == {"no writer match": 94, "candidates in different parts": 364}
    # candidates come from the text, so equal texts always share a part: the text rule never has to drop
    # anything on matched data (it does on hand-set candidates, test_split_is_writer_disjoint_...)


def test_whitespace_is_collapsed_when_matching_and_for_the_text_rule():
    c = recover_writers(["a  b", "a b "], [("a b", "1"), (" a\tb", "2")])
    assert c == [frozenset({"1", "2"})] * 2


def test_writers_sort_as_numbers_before_the_shuffle():
    from trilium_hwr.graves import shuffle_writers
    a = shuffle_writers(["10", "9", "100", "2"], seed=3, n_test=1, n_val=1)
    import random
    order = [2, 9, 10, 100]
    random.Random(3).shuffle(order)
    assert a[str(order[0])] == "test" and a[str(order[1])] == "val1"
    assert all(a[str(w)] == "train" for w in order[2:])


def _real_like(tmp_path, seed=0, n_writers=80, n_lines=240):
    texts, pairs = iam_like(seed, n_writers=n_writers, n_lines=n_lines)
    s, t = make_graves(tmp_path / "src", texts)
    make_deepwriting(tmp_path / "dw", pairs, object_texts=True)
    return texts, pairs, s, t


def test_split_json_is_written_and_split_file_reproduces_the_folder(tmp_path, capsys):
    texts, pairs, s, t = _real_like(tmp_path)
    m1 = convert(s, t, tmp_path / "a", deepwriting=tmp_path / "dw")
    saved = json.loads((tmp_path / "a" / "split.json").read_text())
    assert saved == reference_split(texts, pairs)
    assert m1["split"]["source"] == "computed"
    m2 = convert(s, t, tmp_path / "b", deepwriting=tmp_path / "dw", split_file=tmp_path / "a" / "split.json")
    assert m2["split"]["computed_lines_differing"] == 0
    assert m2["split"]["parts_sha256"] == m1["split"]["parts_sha256"]
    assert m2["lines"] == m1["lines"] and m2["writers_with_lines"] == m1["writers_with_lines"]
    for name in ("trainset.txt", "testset_v.txt", "testset_f.txt", "split.json"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    assert main(["graves-as-iamondb", "--strokes", str(s), "--sentences", str(t), "--out", str(tmp_path / "c"),
                 "--deepwriting", str(tmp_path / "dw"), "--split-file", str(tmp_path / "a" / "split.json")]) == 0
    out = capsys.readouterr().out
    assert "agrees with it on every line" in out and m1["split"]["parts_sha256"] in out


def test_split_file_wins_and_the_difference_is_reported(tmp_path, capsys):
    texts, pairs, s, t = _real_like(tmp_path)
    convert(s, t, tmp_path / "a", deepwriting=tmp_path / "dw")
    saved = json.loads((tmp_path / "a" / "split.json").read_text())
    moved = [i for i, p in enumerate(saved["part"]) if p == "train"][:3]
    for i in moved:
        saved["part"][i] = None                                 # an older split that left 3 lines out
    (tmp_path / "old.json").write_text(json.dumps(saved))
    m = convert(s, t, tmp_path / "b", deepwriting=tmp_path / "dw", split_file=tmp_path / "old.json")
    assert m["split"]["computed_lines_differing"] == 3
    assert m["lines"]["train"] == json.loads((tmp_path / "a" / "split.json").read_text())["part"].count("train") - 3
    assert json.loads((tmp_path / "b" / "split.json").read_text())["part"] == saved["part"]
    main(["graves-as-iamondb", "--strokes", str(s), "--sentences", str(t), "--out", str(tmp_path / "c"),
          "--deepwriting", str(tmp_path / "dw"), "--split-file", str(tmp_path / "old.json")])
    assert "DIFFERS from it on 3 lines" in capsys.readouterr().out


def test_split_file_refusals(tmp_path):
    texts, pairs, s, t = _real_like(tmp_path)
    convert(s, t, tmp_path / "a", deepwriting=tmp_path / "dw")
    good = json.loads((tmp_path / "a" / "split.json").read_text())
    with pytest.raises(ValueError, match="needs --deepwriting"):
        convert(s, t, tmp_path / "x0", split_file=tmp_path / "a" / "split.json")
    short = dict(good, part=good["part"][:-1])
    (tmp_path / "short.json").write_text(json.dumps(short))
    with pytest.raises(GravesFormatError, match="parts but the source has"):
        convert(s, t, tmp_path / "x1", deepwriting=tmp_path / "dw", split_file=tmp_path / "short.json")
    odd = dict(good, part=["holdout"] + good["part"][1:])
    (tmp_path / "odd.json").write_text(json.dumps(odd))
    with pytest.raises(GravesFormatError, match="unknown part"):
        convert(s, t, tmp_path / "x2", deepwriting=tmp_path / "dw", split_file=tmp_path / "odd.json")
    cands = recover_writers(texts, [(x, str(w)) for x, w in pairs])
    i = next(k for k, p in enumerate(good["part"]) if p == "train")
    w = next(iter(cands[i]))
    j = next(k for k, c in enumerate(cands) if w in c and k != i)
    both = dict(good, part=list(good["part"]))
    both["part"][i], both["part"][j] = "train", "test"         # one writer in two parts
    (tmp_path / "both.json").write_text(json.dumps(both))
    with pytest.raises(GravesFormatError, match=f"writer {w} has lines in"):
        convert(s, t, tmp_path / "x3", deepwriting=tmp_path / "dw", split_file=tmp_path / "both.json")
    k = next(k for k, c in enumerate(cands) if not c)
    nobody = dict(good, part=list(good["part"]))
    nobody["part"][k] = "test"
    (tmp_path / "nobody.json").write_text(json.dumps(nobody))
    with pytest.raises(GravesFormatError, match="no DeepWriting writer"):
        convert(s, t, tmp_path / "x4", deepwriting=tmp_path / "dw", split_file=tmp_path / "nobody.json")


def test_several_candidates_file_under_the_lowest_numeric_id(tmp_path):
    texts = ["shared text"] + [f"solo {i}" for i in range(3)]
    s, t = make_graves(tmp_path / "src", texts)
    make_deepwriting(tmp_path / "dw", [("shared text", 10), ("shared text", 9), ("solo 0", 9), ("solo 1", 10),
                                       ("solo 2", 9)], object_texts=True)
    meta = convert(s, t, tmp_path / "o", deepwriting=tmp_path / "dw", n_test=0, n_val=0)
    m = json.loads((tmp_path / "o" / "GRAVES-AS-IAMONDB.json").read_text())
    form_of = {}
    for line_id, src in m["line_to_source_index"].items():
        form_of[int(src)] = m["writer_codes"][line_id[:3]]
    assert form_of[0] == "9"                                    # "10" < "9" as text, 9 < 10 as numbers
    assert meta["lines"]["train"] == 4
