"""IAM-OnDB adapter tests on hand-made files shaped like the database (not real data)."""
import pytest

from trilium_hwr import iamondb
from trilium_hwr.iamondb import (assign_by_lists, assign_by_writer, check_writer_independent,
                                 form_of, iter_samples, load_split_lists, parse_csr_lines,
                                 parse_line_strokes, read_writer_map)

LINE_XML = """<?xml version="1.0" encoding="ISO-8859-1"?>
<WhiteboardCaptureSession>
  <WhiteboardDescription><SensorLocation corner="top_left"/></WhiteboardDescription>
  <StrokeSet>
    <Stroke colour="black" start_time="1.0" end_time="1.2">
      <Point x="100" y="200" time="1.0"/><Point x="110" y="190" time="1.1"/>
    </Stroke>
    <Stroke colour="black" start_time="1.3" end_time="1.3"><Point x="bad" y="1" time="1.3"/></Stroke>
    <Stroke colour="black" start_time="1.4" end_time="1.5"><Point x="130" y="205" time="1.4"/></Stroke>
  </StrokeSet>
</WhiteboardCaptureSession>"""

ASCII = """Name: a01-000u
OCR:

A MOVE to stop Mr. Gaitskell

CSR:

A MOVE to stop
Mr. Gaitskell from

"""


def make_db(root, lines=("a01-000u-01", "a01-000u-02", "a01-000u-03")):
    for lid in lines:
        form = form_of(lid)
        d = root / "lineStrokes-all" / "lineStrokes" / form[:3] / form[:7]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{lid}.xml").write_text(LINE_XML)
    a = root / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True, exist_ok=True)
    (a / "a01-000u.txt").write_text(ASCII)


def test_strokes_keep_order_drop_time_and_bad_points():
    strokes = parse_line_strokes(LINE_XML)
    assert [s.points for s in strokes] == [
        [(100.0, 200.0, 0.5), (110.0, 190.0, 0.5)],
        [(130.0, 205.0, 0.5)],
    ]
    assert all(s.at is None for s in strokes)


def test_csr_lines():
    assert parse_csr_lines(ASCII) == ["A MOVE to stop", "Mr. Gaitskell from"]
    assert parse_csr_lines("no marker") == []


def test_form_of():
    assert form_of("a01-000u-01") == "a01-000u"
    assert form_of("z01-000-07") == "z01-000"
    with pytest.raises(ValueError):
        form_of("a01-000u")


def test_iter_samples_pairs_lines_and_skips_unlabelled(tmp_path):
    make_db(tmp_path)
    skipped = []
    got = list(iter_samples(tmp_path, skipped))
    assert [(s.line_id, s.text) for s in got] == [("a01-000u-01", "A MOVE to stop"),
                                                   ("a01-000u-02", "Mr. Gaitskell from")]
    assert skipped == ["a01-000u-03"]  # only two CSR lines exist


def test_official_lists_by_form_or_line(tmp_path):
    (tmp_path / "trainset.txt").write_text("a01-000u\n# comment\n\n")
    (tmp_path / "testset_f.txt").write_text("b02-001x-03\n")
    parts = load_split_lists(tmp_path)
    assert assign_by_lists("a01-000u-02", parts) == "train"
    assert assign_by_lists("b02-001x-03", parts) == "test"
    assert assign_by_lists("b02-001x-01", parts) is None


def test_lists_overlap_is_an_error(tmp_path):
    (tmp_path / "trainset.txt").write_text("a01-000u\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-01\n")
    with pytest.raises(ValueError):
        assign_by_lists("a01-000u-01", load_split_lists(tmp_path))


def test_no_lists_no_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split_lists(tmp_path)


def test_writer_split_is_deterministic_and_independent():
    fr = {"train": 0.8, "val": 0.1, "test": 0.1}
    writers = {f"f{i:03d}": f"w{i // 3}" for i in range(300)}  # 3 forms per writer
    assignment = {f: assign_by_writer(w, fr) for f, w in writers.items()}
    assert assignment == {f: assign_by_writer(w, fr) for f, w in writers.items()}
    assert check_writer_independent(assignment, writers) == []
    shares = {p: sum(1 for v in assignment.values() if v == p) / 300 for p in fr}
    assert 0.65 < shares["train"] < 0.95 and shares["test"] > 0.02
    assignment["f000"] = "test" if assignment["f000"] != "test" else "train"
    assert check_writer_independent(assignment, writers) == ["w0"]


def test_writer_map_from_form_elements(tmp_path):
    (tmp_path / "x.xml").write_text('<WhiteboardCaptureSession><General>'
                                    '<Form id="a01-000u" writerID="10058"/></General></WhiteboardCaptureSession>')
    (tmp_path / "broken.xml").write_text("<oops")
    assert read_writer_map(tmp_path) == {"a01-000u": "10058"}


def test_pressure_is_constant():
    assert iamondb.PRESSURE == 0.5


def test_percent_separator_is_not_a_label():
    text = ASCII.replace("Mr. Gaitskell from", "%%%%%%%%%%%\nMr. Gaitskell from")
    assert parse_csr_lines(text) == ["A MOVE to stop", "Mr. Gaitskell from"]
    assert parse_csr_lines("CSR:\n\n100% sure\n") == ["100% sure"]  # a label with % in it stays


def test_writer_map_form_id_from_path(tmp_path):
    # original-xml-part shape: the Form element carries writerID; the form id is in the path
    d = tmp_path / "original" / "a01" / "a01-000"
    d.mkdir(parents=True)
    (d / "strokesu.xml").write_text('<WhiteboardCaptureSession><General><Form writerID="10058"/>'
                                    '</General></WhiteboardCaptureSession>')
    (d / "strokes.xml").write_text('<WhiteboardCaptureSession><General><Form writerID="10059"/>'
                                   '</General></WhiteboardCaptureSession>')
    (tmp_path / "other.xml").write_text('<x><Form writerID="1"/></x>')  # no id, no usable path: ignored
    assert read_writer_map(tmp_path) == {"a01-000u": "10058", "a01-000": "10059"}


def test_form_alignment_flags_forms_whose_counts_differ(tmp_path):
    make_db(tmp_path)  # 3 stroke files, 2 CSR lines
    assert iamondb.form_alignment(tmp_path) == (1, ["a01-000u: 2 labels / 3 stroke files"])
    make_db(tmp_path / "ok", lines=("a01-000u-01", "a01-000u-02"))
    assert iamondb.form_alignment(tmp_path / "ok") == (1, [])


def test_published_counts_are_the_four_parts():
    assert set(iamondb.PUBLISHED_LINES) == set(iamondb.OFFICIAL_SPLIT_FILES)
    assert sum(iamondb.PUBLISHED_LINES.values()) == 5363 + 1438 + 1518 + 3859


def test_iamondb_check_cli_prints_alignment_published_and_writers(tmp_path, capsys):
    from trilium_hwr.__main__ import main
    make_db(tmp_path, lines=("a01-000u-01", "a01-000u-02"))
    (tmp_path / "trainset.txt").write_text("a01-000u\n")
    w = tmp_path / "original-xml-part" / "original" / "a01" / "a01-000"
    w.mkdir(parents=True)
    (w / "strokesu.xml").write_text('<r><General><Form writerID="10058"/></General></r>')
    assert main(["iamondb-check", "--root", str(tmp_path), "--splits", str(tmp_path),
                 "--writers", str(tmp_path / "original-xml-part")]) == 0
    out = capsys.readouterr().out
    assert "label/stroke alignment: 1/1 forms" in out
    assert "split (official lists): train=2" in out
    assert "train=5363 (ours -5361)" in out and "test=3859 (ours -3859)" in out
    assert "1/1 listed forms have a writer; writers per part: train=1" in out
    assert "writer-independent: yes" in out
