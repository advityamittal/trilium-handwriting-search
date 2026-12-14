"""mix-iamondb (v0.36.0): several IAM-OnDB-shaped folders -> one training folder. Hand-made files, not real data."""
import json

import pytest

from trilium_hwr import evaluate, iamondb
from trilium_hwr.__main__ import main
from trilium_hwr.graves import _write_form, convert
from trilium_hwr.mix import MixError, Source, copy_name, mix

from test_graves import make_deepwriting, make_graves


def _strokes(seed: int):
    return [[(seed + i * 10, (i * 7) % 13) for i in range(6)], [(seed + 70, 3), (seed + 80, 5), (seed + 90, 2)]]


def make_folder(root, parts):
    """parts: part -> {form: [texts]} written with the same layout the converters use."""
    root.mkdir(parents=True, exist_ok=True)
    seed = 0
    for part, forms in parts.items():
        for form, texts in forms.items():
            rows = []
            for t in texts:
                seed += 1
                rows.append((str(seed), _strokes(seed), t))
            _write_form(root, form, rows, "hand-made")
    for part, name in {"train": "trainset.txt", "val1": "testset_v.txt", "test": "testset_f.txt"}.items():
        (root / name).write_text("".join(f + "\n" for f in sorted(parts.get(part, {}))), encoding="utf-8")
    return root


def brush_like(root):
    # like BRUSH: its own test part repeats a train text ("hello world")
    return make_folder(root, {"train": {"a00-000": ["hello world", "abc def"], "a01-000": ["xyz"]},
                              "val1": {"a02-000": ["val text"]},
                              "test": {"a03-000": ["hello world", "brush only test"]}})


def iam_like(root):
    # like graves-as-iamondb --deepwriting: text-disjoint across its parts
    return make_folder(root, {"train": {"m00-000": ["iam one", "iam two"], "m01-000": ["iam three"]},
                              "val1": {"m02-000": ["iam val"]},
                              "test": {"m03-000": ["iam test a", "iam test b"]}})


def _texts(out, part):
    items, _ = evaluate.iamondb_items(out, out, part)
    return sorted(i.text for i in items), sorted(i.id for i in items)


def test_mix_repeats_train_keeps_val_once_and_has_no_test(tmp_path):
    b, m = brush_like(tmp_path / "b"), iam_like(tmp_path / "m")
    out = tmp_path / "mix"
    meta = mix([Source(b, 1), Source(m, 3)], out)
    assert meta["lines"] == {"train": 3 + 3 * 3, "val1": 2}
    texts, ids = _texts(out, "train")
    assert texts.count("iam one") == 3 and texts.count("hello world") == 1
    assert {"m00-000-01", "m00-000a-01", "m00-000b-01"} <= set(ids)
    vt, _ = _texts(out, "val1")
    assert vt == ["iam val", "val text"]
    assert (out / "testset_f.txt").read_text() == ""
    assert not list(out.rglob("a03-000*")) and not list(out.rglob("m03-000*"))   # no test ink copied at all
    src = next((m / "lineStrokes-all").rglob("m00-000-01.xml")).read_bytes()
    assert next((out / "lineStrokes-all").rglob("m00-000b-01.xml")).read_bytes() == src   # byte-identical copy
    j = json.loads((out / "MIX-IAMONDB.json").read_text())
    assert j["form_origin"]["m00-000a"] == {"source": str(m), "form": "m00-000"}
    assert [s["repeat"] for s in j["sources"]] == [1, 3]


def test_overlap_report_brush_like_reported_not_refused(tmp_path):
    meta = mix([Source(brush_like(tmp_path / "b"), 1), Source(iam_like(tmp_path / "m"), 2)], tmp_path / "mix")
    rep = {(r["source"].rsplit("/", 1)[-1], r["part"]): r for r in meta["overlap"]}
    assert rep[("b", "test")]["in_own_train"] == 1 and rep[("b", "test")]["text_disjoint_before"] is False
    assert rep[("m", "test")]["in_mixed_train"] == 0 and rep[("m", "test")]["text_disjoint_before"] is True


def test_refuses_to_break_a_text_disjoint_split(tmp_path):
    m = iam_like(tmp_path / "m")
    leak = make_folder(tmp_path / "x", {"train": {"x00-000": ["iam test a"]}})   # another source trains on m's test text
    with pytest.raises(MixError, match="break a text-disjoint split"):
        mix([Source(m, 1), Source(leak, 1)], tmp_path / "mix")
    assert not (tmp_path / "mix").exists()                                         # nothing written
    leak_val = make_folder(tmp_path / "y", {"train": {"y00-000": ["iam val"]}})
    with pytest.raises(MixError, match="val1 labels"):
        mix([Source(m, 1), Source(leak_val, 1)], tmp_path / "mix2")


def test_form_id_clash_refused(tmp_path):
    with pytest.raises(MixError, match="form a00-000 is in both"):
        mix([Source(brush_like(tmp_path / "b1"), 1), Source(brush_like(tmp_path / "b2"), 1)], tmp_path / "mix")
    assert not (tmp_path / "mix").exists()


def test_repeat_rules(tmp_path):
    assert copy_name("m05-000", 0) == "m05-000" and copy_name("m05-000", 1) == "m05-000a"
    with pytest.raises(MixError, match="suffix letter"):
        copy_name("a01-000u", 1)
    assert copy_name("a01-000u", 0) == "a01-000u"
    real = make_folder(tmp_path / "r", {"train": {"a01-000u": ["x"]}})
    with pytest.raises(MixError, match="suffix letter"):
        mix([Source(real, 2)], tmp_path / "o1")
    mix([Source(real, 1)], tmp_path / "o2")                                         # repeat 1 is fine
    with pytest.raises(MixError, match="repeat must be"):
        mix([Source(brush_like(tmp_path / "b"), 0)], tmp_path / "o3")


def test_label_and_file_count_mismatch_refused(tmp_path):
    b = brush_like(tmp_path / "b")
    next((b / "lineStrokes-all").rglob("a00-000-02.xml")).unlink()
    with pytest.raises(MixError, match="2 labels but 1 line files"):
        mix([Source(b, 1)], tmp_path / "mix")


def test_line_numbers_are_kept_so_labels_pair_as_in_the_source(tmp_path):
    b = make_folder(tmp_path / "b", {"train": {"a00-000": ["first", "second"]}})
    d = next((b / "lineStrokes-all").rglob("a00-000-02.xml"))
    d.rename(d.with_name("a00-000-05.xml"))            # a gap: the source pairs by number, so line 05 has no label
    src = {s.line_id: s.text for s in iamondb.iter_samples(b)}
    out = tmp_path / "mix"
    mix([Source(b, 2)], out)
    got = {s.line_id: s.text for s in iamondb.iter_samples(out)}
    assert got == {**src, **{k.replace("a00-000", "a00-000a"): v for k, v in src.items()}}
    assert got == {"a00-000-01": "first", "a00-000a-01": "first"}


def test_line_lists_refused(tmp_path):
    b = brush_like(tmp_path / "b")
    (b / "trainset.txt").write_text("a00-000-01\n", encoding="utf-8")
    with pytest.raises(MixError, match="names single lines"):
        Source(b, 1)


def test_graves_split_mixes_with_a_brush_like_folder(tmp_path):
    texts = [f"sentence {i}" for i in range(60)]
    s, t = make_graves(tmp_path / "src", texts)
    make_deepwriting(tmp_path / "dw", [(f"sentence {i}", i % 20) for i in range(60)], object_texts=True)
    g = tmp_path / "g"
    gm = convert(s, t, g, deepwriting=tmp_path / "dw", n_test=4, n_val=2)
    meta = mix([Source(brush_like(tmp_path / "b"), 1), Source(g, 3)], tmp_path / "mix")
    assert meta["lines"]["train"] == 3 + 3 * gm["lines"]["train"]
    assert meta["lines"]["val1"] == 1 + gm["lines"]["val1"]
    train, _ = _texts(tmp_path / "mix", "train")
    g_test = {x.text for x in iamondb.iter_samples(g) if x.form_id in iamondb.load_split_lists(g)["test"]}
    assert g_test and not g_test & set(train)


def test_cli(tmp_path, capsys):
    b, m = brush_like(tmp_path / "b"), iam_like(tmp_path / "m")
    out = tmp_path / "mix"
    assert main(["mix-iamondb", "--source", str(b), "--source", str(m), "3", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "train 3 lines x3 = 9" in printed and "lines:   train 12 / val1 2 / test none" in printed
    assert "already shared text with its own train" in printed and "text-disjoint, kept" in printed
    assert main(["mix-iamondb", "--source", str(b), "--out", str(out)]) == 2
    assert "is not empty" in capsys.readouterr().out
    assert main(["mix-iamondb", "--source", str(b), "three", "--out", str(tmp_path / "o2")]) == 2
    assert "whole number" in capsys.readouterr().out
