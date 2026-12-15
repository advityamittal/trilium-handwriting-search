"""v0.44.0: the page test as a command (trilium_hwr/pages.py, `python -m trilium_hwr pages`)."""
import json
import random
import statistics
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trilium_hwr.__main__ import main  # noqa: E402
from trilium_hwr.evaluate import Item  # noqa: E402
from trilium_hwr.ink import Stroke, build_note  # noqa: E402
from trilium_hwr.intervals import Counts, paired_bootstrap  # noqa: E402
from trilium_hwr.pages import format_report, late_seed, page_note, report_json, run_page_test  # noqa: E402


class CountRec:
    """Reads a line as one 'x' per stroke: right only when the line's strokes are grouped right."""
    unit = "line"

    def recognise_line(self, strokes):
        return "x" * len(strokes)

    def describe(self):
        return "count recogniser (test)"


def letter(x, y, h=20.0):
    return Stroke(points=[(x, y + h * t / 4, 0.5) for t in range(5)] + [(x + 6, y + h, 0.5)], width=2)


def form(name, n_lines, per_line=5, rng=None):
    """A form of n_lines lines, each `per_line` letter strokes written left to right; text matches CountRec."""
    rng = rng or random.Random(0)
    items = []
    for i in range(n_lines):
        k = per_line + rng.randrange(3)
        y = 300.0 * i + rng.uniform(-5, 5)    # raw coordinates: the page builder rescales and restacks
        strokes = [letter(40.0 + 30 * j + rng.uniform(-3, 3), y + rng.uniform(-2, 2)) for j in range(k)]
        items.append(Item(f"{name}-{i:02d}", name, "x" * k, strokes))
    return items


def one_off_page(rows, pitch, late, form_name):
    """Line-for-line restatement of the one-off page script the README's table came from."""
    hs = [max(p[1] for s in it.strokes for p in s.points) - min(p[1] for s in it.strokes for p in s.points)
          for it in rows]
    k = 60.0 / statistics.median(hs)
    strokes = []
    for i, it in enumerate(rows):
        x0 = min(p[0] for s in it.strokes for p in s.points)
        y0 = min(p[1] for s in it.strokes for p in s.points)
        for s in it.strokes:
            strokes.append([((x - x0) * k, (y - y0) * k + i * pitch * 60.0, pr) for x, y, pr in s.points])
    if late:
        rng = random.Random(zlib.crc32(form_name.encode()) ^ round(pitch * 100))
        moved = sorted(rng.sample(range(len(strokes)), int(late * len(strokes))))
        gone = set(moved)
        strokes = [strokes[j] for j in range(len(strokes)) if j not in gone] + [strokes[j] for j in moved]
    return build_note(strokes)


@pytest.mark.parametrize("pitch", [1.0, 1.25, 1.5])
@pytest.mark.parametrize("late", [0.0, 0.02, 0.05, 0.3])
def test_pages_are_built_exactly_as_the_one_off_script_built_them(pitch, late):
    rows = form("m07-f3", 8, rng=random.Random(3))
    assert page_note(rows, pitch, late, "m07-f3") == one_off_page(rows, pitch, late, "m07-f3")


def test_late_seed_depends_on_form_and_pitch():
    assert late_seed("a", 1.25) == zlib.crc32(b"a") ^ 125
    assert late_seed("a", 1.0) != late_seed("a", 1.5) and late_seed("a", 1.0) != late_seed("b", 1.0)


def test_clean_pages_read_perfectly_with_the_default_grouping():
    items = form("f1", 6, rng=random.Random(1)) + form("f2", 4, rng=random.Random(2))
    rep = run_page_test(CountRec(), items, pitches=[1.25], lates=[0.0], groupings=["robust"])
    assert rep["pages"] == 2 and rep["lines"] == 10
    assert rep["known"].total().rates()["cer"] == 0.0
    late, pitch, rows = rep["conditions"][0]
    assert (late, pitch) == (0.0, 1.25)
    assert rows["robust"].right == 2 and rows["robust"].lines_found == 10
    assert rows["robust"].total().edits == 0 and rows["robust"].total().chars == sum(
        len(" ".join(i.text for i in items if i.group == g)) for g in ("f1", "f2"))


def test_every_condition_and_grouping_is_reported_in_order():
    items = form("f1", 5)
    rep = run_page_test(CountRec(), items, pitches=[1.0, 1.5], lates=[0.0, 0.05])
    assert [(l, p) for l, p, _ in rep["conditions"]] == [(0.0, 1.0), (0.0, 1.5), (0.05, 1.0), (0.05, 1.5)]
    assert all(set(rows) == {"robust", "order", "geometric"} for _, _, rows in rep["conditions"])
    js = report_json(rep)
    assert js["known_lines"]["per_page"]["f1"][1] == len(" ".join(i.text for i in items))
    assert js["conditions"][2]["late"] == 0.05 and "per_page" in js["conditions"][2]["groupings"]["order"]


def test_unknown_grouping_is_refused():
    with pytest.raises(ValueError, match="unknown grouping"):
        run_page_test(CountRec(), form("f1", 3), groupings=["robust", "spiral"])


def test_paired_interval_is_the_writer_bootstrap_on_page_counts():
    """The interval printed with --ci is intervals.paired_bootstrap over per-page counts, i.e. the same
    draws as the one-off interval script: pages resampled with replacement, 2000 draws, seed 20261213."""
    a = {f"p{i}": Counts(edits=i % 4, chars=40 + i) for i in range(21)}
    b = {f"p{i}": Counts(edits=(i * 7) % 9, chars=40 + i) for i in range(21)}
    keys = sorted(a)
    rng = random.Random(20261213)
    cer = lambda p, ks: sum(p[k].edits for k in ks) / sum(p[k].chars for k in ks)  # noqa: E731
    d = sorted(cer(a, ks) - cer(b, ks) for ks in ([keys[rng.randrange(21)] for _ in keys] for _ in range(2000)))
    got = paired_bootstrap(a, b)["cer"]
    assert got[3] == d[int(0.025 * 1999 + 0.5)] and got[4] == d[int(0.975 * 1999 + 0.5)]
    assert got[2] == cer(a, keys) - cer(b, keys)


def test_report_prints_known_lines_table_and_interval():
    rep = run_page_test(CountRec(), form("f1", 4) + form("f2", 4, rng=random.Random(5)),
                        pitches=[1.25], lates=[0.0, 0.02])
    text = "\n".join(format_report(rep, ["robust", "order", "geometric"], ci=True, unit="writer"))
    assert "known lines" in text and "robust (default)" in text and "height only" in text
    assert "(2/2)" in text and "resampling the 2 pages = writers" in text
    assert text.count("vs geometric") == 2 and text.count("vs order") == 2


@pytest.fixture
def synth_set(tmp_path):
    out = tmp_path / "synth"
    assert main(["synth", "--out", str(out), "--writers", "6", "--lines-per-writer", "4", "--notes", "0"]) == 0
    return out


def test_cli_pages_runs_and_saves(tmp_path, synth_set, capsys):
    pytest.importorskip("onnxruntime")
    from test_recognise_onnx import toy_model
    model = toy_model(tmp_path / "toy.onnx")
    capsys.readouterr()
    out = tmp_path / "p.json"
    assert main(["pages", "--model", str(model), "--iamondb", str(synth_set), "--part", "train", "--limit", "2",
                 "--pitch", "1.25", "--late", "0,0.02", "--ci", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "pages: train part of" in text and "2 pages /" in text and "known lines" in text
    assert "robust minus each other grouping" in text and f"saved: {out}" in text
    js = json.loads(out.read_text())
    assert js["pages"] == 2 and [c["late"] for c in js["conditions"]] == [0.0, 0.02]
    assert js["meta"]["limit"] == 2 and "toy.onnx" in js["meta"]["recogniser"]


@pytest.mark.parametrize("flags, message", [
    (["--late", "1.5"], "--late values in [0, 1)"),
    (["--pitch", "a,b"], "comma-separated numbers"),
    (["--grouping", "robust,spiral"], "unknown grouping"),
    (["--lexicon", "x.tsv"], "need --decoder beam"),
])
def test_cli_pages_refuses_bad_flags(tmp_path, synth_set, capsys, flags, message):
    pytest.importorskip("onnxruntime")
    from test_recognise_onnx import toy_model
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["pages", "--model", str(model), "--iamondb", str(synth_set), "--limit", "1", *flags]) == 2
    assert message in capsys.readouterr().out


def test_cli_pages_refuses_a_page_recogniser(synth_set, capsys):
    assert main(["pages", "--baseline", "tesseract-page", "--iamondb", str(synth_set)]) == 2
    out = capsys.readouterr().out
    assert "line recogniser" in out or "tesseract" in out.lower()
