"""BRUSH reader tests on hand-made files shaped like the dataset's README (not real data)."""
import os
import pickle

import numpy as np
import pytest

from trilium_hwr import brush, doctor, evaluate
from trilium_hwr.__main__ import build_parser, main
from trilium_hwr.brush import (BrushFormatError, drawing_files, iter_drawings, load_drawing, parse_drawing,
                               safe_unpickle, strokes_from_points)


def drawing(text="hi there", strokes=3, points=4, x0=10.0, y0=60.0):
    """(x, y, eos) rows: `strokes` short strokes left to right, eos = 1 on each stroke's last point."""
    rows = []
    for s in range(strokes):
        for p in range(points):
            rows.append((x0 + 40 * s + 5 * p, y0 + (p % 2) * 20, 1.0 if p == points - 1 else 0.0))
    pts = np.array(rows, dtype=np.float64)
    label = np.zeros((len(rows), len(text)), dtype=np.float64)
    for i in range(len(rows)):
        label[i, min(len(text) - 1, i * len(text) // len(rows))] = 1.0
    return [text, pts, label]


def make_brush(root, writers=("0", "1", "12"), per_writer=2, extra=True):
    base = root / "BRUSH"
    for w in writers:
        d = base / w
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_writer):
            obj = drawing(text=f"writer {w} line {i}", strokes=2 + i)
            (d / str(i)).write_bytes(pickle.dumps(obj))
            if extra:  # the resampled copies sit beside each original and must be left out
                (d / f"{i}_resample20").write_bytes(pickle.dumps(obj))
                (d / f"{i}_resample25").write_bytes(pickle.dumps(obj))
    return base


class Evil:
    def __reduce__(self):
        return (os.getcwd, ())


def test_safe_unpickle_reads_arrays_and_refuses_everything_else():
    obj = safe_unpickle(pickle.dumps(drawing()))
    assert obj[0] == "hi there" and obj[1].shape == (12, 3) and obj[2].shape == (12, 8)
    with pytest.raises(BrushFormatError, match="refused: .*getcwd"):
        safe_unpickle(pickle.dumps(Evil()))
    with pytest.raises(BrushFormatError, match="refused"):
        safe_unpickle(pickle.dumps([1, {"a": __import__("collections").OrderedDict()}]))  # not an array part
    with pytest.raises(BrushFormatError, match="not a readable pickle"):
        safe_unpickle(b"not a pickle at all")
    with pytest.raises(BrushFormatError, match="not a readable pickle"):
        safe_unpickle(pickle.dumps(drawing())[:50])  # truncated


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_every_pickle_protocol_and_the_numpy1_module_name(protocol):
    data = pickle.dumps(drawing(), protocol=protocol)
    assert safe_unpickle(data)[1].shape == (12, 3)
    # Files written with NumPy 1 (Python 3.8.5, per the README) name numpy.core.multiarray. Protocols
    # 2-3 spell globals as plain text lines, so the old name can be put in without breaking lengths.
    # v0.30.0: the swap goes whichever way this NumPy wrote it, so both spellings are read under NumPy 1 too.
    if protocol < 4:
        new, old = b"numpy._core.multiarray", b"numpy.core.multiarray"
        other = data.replace(new, old) if new in data else data.replace(old, new)
        assert other != data and safe_unpickle(other)[1].shape == (12, 3)
    u = brush._ArraysOnly(__import__("io").BytesIO(b""))
    assert u.find_class("numpy.core.multiarray", "_reconstruct") is np._core.multiarray._reconstruct


def test_strokes_split_at_eos_and_keep_writing_order():
    s = strokes_from_points(drawing(strokes=3, points=4)[1])
    assert [len(x.points) for x in s] == [4, 4, 4]
    assert s[0].points[0] == (10.0, 60.0, brush.PRESSURE) and s[2].points[-1][0] == 10.0 + 80 + 15
    # no eos on the last point: the tail is still a stroke; non-finite rows are dropped
    rows = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 0], [np.nan, 3, 0], [4, 4, 0]], dtype=float)
    assert [len(x.points) for x in strokes_from_points(rows)] == [2, 2]


def test_parse_drawing_checks_shapes_and_notes_label_mismatches():
    d = parse_drawing(drawing("  qualms  politics ;[A "), line_id="brush-3-7", writer="3")
    assert d.text == "qualms politics ;[A" and d.writer == "3" and len(d.strokes) == 3 and d.notes == []
    text, pts, label = drawing("abc")
    d = parse_drawing(["abc", pts, label[:, :2]])
    assert d.notes == ["label width 2 != sentence length 3"]
    d = parse_drawing(["abc", pts.tolist(), label[:5]])  # lists are fine too
    assert "label has 5 rows for 12 points" in d.notes
    pts2 = pts.copy()
    pts2[0, 2] = 0.7
    assert "eos column holds values other than 0/1" in parse_drawing(["abc", pts2, label]).notes
    assert parse_drawing([b"abc", pts, label]).text == "abc"
    for bad, msg in ((["abc", pts], "expected"), (["  ", pts, label], "empty sentence"),
                     (["abc", pts[:, :2], label], "shape"), (["abc", np.zeros((0, 3)), label], "shape"),
                     (["abc", [["x", "y", "z"]], label], "not numeric"),
                     (["abc", np.full((3, 3), np.nan), label], "no finite points")):
        with pytest.raises(BrushFormatError, match=msg):
            parse_drawing(bad)


def test_files_found_sorted_numerically_without_resampled_copies(tmp_path):
    make_brush(tmp_path)
    (tmp_path / "BRUSH" / "0" / ".DS_Store").write_bytes(b"x")
    (tmp_path / "BRUSH" / "README.txt").write_text("not a writer")
    names = [f"{f.parent.name}/{f.name}" for f in drawing_files(tmp_path)]
    assert names == ["0/0", "0/1", "1/0", "1/1", "12/0", "12/1"]
    assert [f.name for f in drawing_files(tmp_path / "BRUSH")] == ["0", "1"] * 3  # root or BRUSH/ itself
    with pytest.raises(FileNotFoundError):
        drawing_files(tmp_path / "nowhere")


def test_iter_drawings_skips_unreadable_files_with_a_reason(tmp_path, monkeypatch):
    base = make_brush(tmp_path, writers=("5",), per_writer=1)
    (base / "5" / "1").write_bytes(pickle.dumps(Evil()))
    (base / "5" / "2").write_bytes(b"garbage")
    (base / "5" / "3").write_bytes(pickle.dumps(drawing()))
    monkeypatch.setattr(brush, "MAX_FILE_BYTES", 10_000)
    (base / "5" / "4").write_bytes(b"\0" * 10_001)
    skipped = []
    got = list(iter_drawings(tmp_path, skipped))
    assert [d.line_id for d in got] == ["brush-5-0", "brush-5-3"]
    assert [f for f, _ in skipped] == ["5/1", "5/2", "5/4"]
    assert "refused" in skipped[0][1] and "over the 10000 limit" in skipped[2][1]
    assert load_drawing(base / "5" / "0").text == "writer 5 line 0"


def test_brush_items_one_document_per_drawing(tmp_path):
    make_brush(tmp_path)
    (tmp_path / "BRUSH" / "1" / "9").write_bytes(b"garbage")
    items, data = evaluate.brush_items(tmp_path)
    assert len(items) == 6 and all(i.group == i.id for i in items)
    assert data["set"] == "brush" and data["part"] == "all" and data["writers"] == 3
    assert data["unreadable_files"] == 1 and data["unreadable_examples"][0].startswith("1/9: not a readable pickle")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(evaluate.DataError, match="no BRUSH drawings"):
        evaluate.brush_items(empty)


def test_brush_is_never_a_training_source():
    t = build_parser()._subparsers._group_actions[0].choices["train"]
    assert not any("--brush" in a.option_strings for a in t._actions)


def test_brush_check_cli(tmp_path, capsys):
    make_brush(tmp_path)
    cs = tmp_path / "m.charset.json"
    from trilium_hwr.charset import Charset
    cs.write_text(Charset("writer lin0").to_json(), encoding="utf-8")
    assert main(["brush-check", "--root", str(tmp_path), "--charset", str(cs), "--render", "2",
                 "--out", str(tmp_path / "png")]) == 0
    out = capsys.readouterr().out
    assert "drawings: 6  writers: 3  unreadable files: 0" in out
    assert "first stroke left of last stroke: 100.0%" in out
    assert "every label array is N x len(sentence)" in out
    assert "distinct sentences: 6" in out and "characters used:  012eilnrtw" in out
    # outside "writer lin0": digits 1 and 2 (writer 1, 12, line 1)
    assert "outside" in out and "of reference characters; most common: 1" in out
    assert (tmp_path / "png" / "brush-0-0.png").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["brush-check", "--root", str(empty)]) == 1


def test_doctor_brush_check(tmp_path):
    assert doctor.check_brush(tmp_path / "data" / "brush").status == "MISSING"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "brush.zip").write_bytes(b"PK")
    c = doctor.check_brush(tmp_path / "data" / "brush")
    assert c.status == "MISSING" and "brush.zip" in c.detail and "unzip" in c.fix
    root = tmp_path / "data" / "brush"
    root.mkdir()
    assert "no drawing files" in doctor.check_brush(root).detail
    make_brush(root)
    c = doctor.check_brush(root)
    assert c.status == "OK" and "6 drawing files by 3 writers" in c.detail
    (root / "BRUSH" / "0" / "0").write_bytes(pickle.dumps(Evil()))
    c = doctor.check_brush(root)
    assert c.status == "MISSING" and "refused" in c.detail and "paste this line back" in c.fix


def test_cli_doctor_with_brush(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(doctor, "check_tesseract", lambda: doctor.Check("OK", "tesseract", "tesseract 5 (stand-in)"))
    monkeypatch.setattr(doctor, "check_xournalpp_htr", lambda: [doctor.Check("NOTE", "xournalpp_htr", "not installed")])
    assert main(["doctor", "--brush", str(tmp_path / "none")]) == 1
    assert "MISSING BRUSH" in capsys.readouterr().out
    make_brush(tmp_path)
    assert main(["doctor", "--brush", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "OK      BRUSH: 6 drawing files" in out and "[yes] eval --baseline tesseract-line" in out


def test_eval_on_brush_with_a_model_reports_alphabet_coverage(tmp_path, capsys):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from test_recognise_onnx import toy_model
    make_brush(tmp_path / "data")
    model = toy_model(tmp_path / "toy.onnx")  # alphabet "a": every reference character is outside it
    out_file = tmp_path / "r.jsonl"
    assert main(["eval", "--brush", str(tmp_path / "data"), "--model", str(model), "--jobs", "1",
                 "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "data: set=brush  part=all  writers=3  unreadable_files=0" in out
    assert "ref_chars_outside_alphabet=" in out and "(100.00%)" in out
    assert "lines: 6  groups: 6" in out and "strict CER" in out and out_file.exists()
    assert main(["features-check", "--brush", str(tmp_path / "data")]) == 0


def test_authors_leave_out_list_matches_their_helper_py():
    # helper.py's `prohibits` at 5eeaec0: 17 entries, writer 144 four times, writer 7 three times
    assert len(brush.AUTHORS_EXCLUDED) == 17
    assert sum(w == "144" for w, _ in brush.AUTHORS_EXCLUDED) == 4
    assert sum(w == "7" for w, _ in brush.AUTHORS_EXCLUDED) == 3
    assert brush.on_authors_list("5", "118") and brush.on_authors_list("5", "118_resample20")
    assert not brush.on_authors_list("5", "11") and not brush.on_authors_list("118", "5")


def make_with_excluded(root):
    """Three writers; writer 7's drawings 14 and 58 are on the authors' list, 15 is not."""
    base = make_brush(root, writers=("0",), per_writer=2)
    d = base / "7"
    d.mkdir()
    for i, name in enumerate(("14", "15", "58")):
        (d / name).write_bytes(pickle.dumps(drawing(text=f"seven line {name}", strokes=2 + i)))
    return base


def test_brush_items_keep_and_record_the_authors_excluded_drawings(tmp_path):
    make_with_excluded(tmp_path)
    items, data = evaluate.brush_items(tmp_path)
    assert len(items) == 5  # kept: the full set stays the pre-registered one
    assert data["authors_excluded"] == 2
    assert data["authors_excluded_ids"] == ["brush-7-14", "brush-7-58"]
    assert load_drawing(tmp_path / "BRUSH" / "7" / "14").authors_excluded
    assert not load_drawing(tmp_path / "BRUSH" / "7" / "15").authors_excluded


def test_summary_prints_the_score_without_them_beside_the_full_one(tmp_path):
    make_with_excluded(tmp_path)
    items, data = evaluate.brush_items(tmp_path)
    # perfect on everything except the two excluded drawings, which come out empty
    results = [evaluate.Result(i.id, i.group, i.text, "" if i.id in data["authors_excluded_ids"] else i.text,
                               0.01, None) for i in items]
    meta = {"trilium_hwr": "x", "recogniser": "stand-in", "data": data, "unit": "line"}
    out = evaluate.summary(meta, results)
    full = evaluate.score_results(results)
    assert f"strict CER {full['cer']:.4f}" in out and full["cer"] > 0
    assert "authors_excluded=2" in out and "authors_excluded_ids" not in out
    line = next(l for l in out.splitlines() if l.startswith("beside it"))
    assert "without the 2 drawing(s)" in line and "strict CER 0.0000" in line and "hit-rate 100.0%" in line
    assert "(3 drawings)" in line and "full-set number above is the pre-registered one" in line
    # nothing on the list in this set -> no extra line; IAM-OnDB-style data never has the key
    meta["data"] = {**data, "authors_excluded_ids": []}
    assert "beside it" not in evaluate.summary(meta, results)
    # a re-score from the saved results file prints it too
    path = tmp_path / "r.jsonl"
    evaluate.write_results(path, {**meta, "data": data}, results)
    m2, r2 = evaluate.read_results(path)
    assert "beside it, without the 2" in evaluate.summary(m2, r2)


def test_brush_check_names_the_authors_excluded_drawings(tmp_path, capsys):
    make_with_excluded(tmp_path)
    assert main(["brush-check", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "leave-out list (helper.py, no reason given): 2 of 17 found: brush-7-14, brush-7-58" in out
