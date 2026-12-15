"""v0.45.0: the Trilium-native set end to end (trilium_hwr/native.py run_native, `python -m trilium_hwr native`)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_export_native import GOLDEN, line_strokes, make_zip  # noqa: E402
from trilium_hwr.__main__ import main  # noqa: E402
from trilium_hwr.ink import build_note  # noqa: E402
from trilium_hwr.native import (Block, format_native, load_blocks, load_sentences, native_json,  # noqa: E402
                                note_counts, reference_text, run_native)
from trilium_hwr.trilium_export import iter_handwriting_notes  # noqa: E402


class CountRec:
    """Reads a line as one 'x' per stroke: right only when the line's strokes are grouped right."""
    unit = "line"

    def recognise_line(self, strokes):
        return "x" * len(strokes)

    def describe(self):
        return "count recogniser (test)"


class CountPageRec:
    unit = "page"

    def recognise_page(self, lines):
        return "\n".join("x" * len(l) for l in lines)

    def describe(self):
        return "count page recogniser (test)"


SET = """## block 1
xxxxxx
xxxxxx
xxxxxx
## block 2 (list)
xxxxxx
xxxxxx
## block 3 (corrections)
xxxxxx [xxxxxx]
"""


def rows(*counts, gap=40):
    """One row per count, `count` strokes each, top to bottom."""
    return sum((line_strokes(gap * i, n) for i, n in enumerate(counts)), [])


def notes(tmp_path, *pairs):
    return iter_handwriting_notes(make_zip(tmp_path / "set.zip", list(pairs)))


# ---- the sentence file ----

def test_real_file_blocks_and_kinds():
    blocks = load_blocks()
    assert [(n, b.kind, len(b.rows)) for n, b in sorted(blocks.items())] == (
        [(n, "sentences", 20) for n in range(1, 6)] + [(6, "list", 10), (7, "list", 10), (8, "corrections", 10)])
    corr = blocks[8].rows
    assert sum("[" in r for r in corr) == 5 and sum("~" in r for r in corr) == 5
    assert all(r.count("[") + r.count("~") // 2 == 1 for r in corr)  # one correction per row
    assert all(len(t.split()) <= 4 and len(t) <= 20 for n in (6, 7) for t in blocks[n].texts)  # short list rows
    assert load_sentences() == {n: b.texts for n, b in blocks.items()}


def test_reference_text_keeps_added_words_and_drops_struck_ones():
    assert reference_text("Send the [final] report") == "Send the final report"
    assert reference_text("Lunch with ~Dan~ Ben") == "Lunch with Ben"
    assert reference_text("Train at ~8:10~ 8:40 tomorrow") == "Train at 8:40 tomorrow"
    assert reference_text("plain row (b)") == "plain row (b)"
    for bad in ("a ~b c", "a [b c", "a b] c", "a [b [c]] d"):
        with pytest.raises(ValueError, match="unbalanced"):
            reference_text(bad)


def test_marks_only_in_corrections_blocks_and_known_kinds_only():
    with pytest.raises(ValueError, match="corrections block"):
        load_blocks("## block 1\na [b] c\n")
    with pytest.raises(ValueError, match="unknown kind"):
        load_blocks("## block 1 (poems)\na\n")
    with pytest.raises(ValueError, match="before the first"):
        load_blocks("a\n## block 1\nb\n")
    b = load_blocks("## block 4 (corrections)\nx ~y~ z\n")[4]
    assert b == Block(4, "corrections", ["x ~y~ z"]) and b.texts == ["x z"]


# ---- whole notes ----

def test_notes_read_whole_and_scored_per_note_and_kind(tmp_path):
    blocks = load_blocks(SET)
    ns = notes(tmp_path, ("hwr-set-01", build_note(rows(6, 6, 6))), ("hwr-set-02", build_note(rows(6, 6))))
    rep = run_native(CountRec(), ns, ["robust"], blocks)
    assert [s.title for s in rep["scored"]] == ["hwr-set-01", "hwr-set-02"]
    s1, s2 = rep["scored"]
    assert (s1.kind, s1.rows, s1.reference) == ("sentences", 3, "xxxxxx xxxxxx xxxxxx")
    assert s1.text["robust"] == "xxxxxx xxxxxx xxxxxx" and s1.counts["robust"].edits == 0
    assert s1.lines_found["robust"] == 3 and s2.lines_found["robust"] == 2 and s2.kind == "list"
    assert rep["missing"] == [3] and rep["skipped"] == []


def test_a_note_split_wrong_is_still_scored_never_refused(tmp_path):
    blocks = load_blocks(SET)
    # rows 10 units apart: the grouping can't separate them, so the line count is off
    ns = notes(tmp_path, ("hwr-set-01", build_note(rows(6, 6, 6, gap=4))))
    s = run_native(CountRec(), ns, ["robust", "geometric"], blocks)["scored"][0]
    for g in ("robust", "geometric"):
        assert s.lines_found[g] != 3 and s.counts[g].edits > 0 and s.counts[g].chars == len(s.reference)


def test_short_list_rows_show_up_as_lines_found_and_height_only_splits_them(tmp_path):
    """The known limit the list blocks are there to measure: rows of a word or two are too narrow to start a
    line by writing order, so the default grouping joins them; height only splits them (`--grouping geometric`)."""
    blocks = load_blocks("## block 6 (list)\nxxxx\nxxxx\nxxxx\n")
    ns = notes(tmp_path, ("hwr-set-06", build_note(rows(4, 4, 4))))
    s = run_native(CountRec(), ns, ["robust", "geometric"], blocks)["scored"][0]
    assert s.lines_found == {"robust": 1, "geometric": 3}
    assert s.counts["geometric"].edits == 0 and s.counts["robust"].edits > 0


def test_corrections_reference_and_late_strokes(tmp_path):
    blocks = load_blocks(SET)
    first, late = line_strokes(0, 6), [[(x + 400, y, p) for x, y, p in s] for s in line_strokes(0, 6)]
    ns = notes(tmp_path, ("hwr-set-03", build_note(first + late)))  # the added word written last
    s = run_native(CountRec(), ns, ["robust"], blocks)["scored"][0]
    assert s.kind == "corrections" and s.reference == "xxxxxx xxxxxx"
    assert s.counts["robust"].chars == len("xxxxxx xxxxxx")


def test_counts_match_the_page_test_scoring():
    from trilium_hwr.pages import _counts
    for ref, hyp in [("Call the dentist on Monday", "Call the dentlst on Mondy"), ("a  b", "a b"), ("abc", "")]:
        a, b = note_counts(ref, hyp), _counts(ref, hyp)
        assert (a.edits, a.chars, a.hits, a.queries) == (b.edits, b.chars, b.hits, b.queries)
    c = note_counts("milk eggs bread", "milk egs bread")
    assert (c.word_edits, c.words) == (1, 3)


def test_page_recogniser_gets_the_grouped_lines(tmp_path):
    blocks = load_blocks(SET)
    ns = notes(tmp_path, ("hwr-set-01", build_note(rows(6, 6, 6))))
    s = run_native(CountPageRec(), ns, ["robust"], blocks)["scored"][0]
    assert s.counts["robust"].edits == 0 and s.lines_found["robust"] == 3


def test_other_notes_are_skipped_with_a_reason(tmp_path):
    blocks = load_blocks(SET)
    ns = notes(tmp_path, ("hwr-set-01", build_note(rows(6, 6, 6))), ("Sketch", GOLDEN),
               ("hwr-set-09", GOLDEN), ("hwr-set-1", build_note(rows(6))), ("hwr-set-02", "{not ink"))
    rep = run_native(CountRec(), ns, ["robust"], blocks)
    assert [s.title for s in rep["scored"]] == ["hwr-set-01"]
    why = dict(rep["skipped"])
    assert why["Sketch"] == "not titled hwr-set-0N" and why["hwr-set-09"] == "there is no block 9"
    assert "second note for block 1" in why["hwr-set-1"] and "not a readable" in why["hwr-set-02"]
    assert rep["missing"] == [2, 3]


def test_unknown_grouping_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown grouping"):
        run_native(CountRec(), [], ["robust", "spiral"], load_blocks(SET))


def test_report_and_json(tmp_path):
    blocks = load_blocks(SET)
    ns = notes(tmp_path, ("hwr-set-01", build_note(rows(6, 6, 6))), ("hwr-set-02", build_note(rows(6, 6))),
               ("Sketch", GOLDEN))
    rep = run_native(CountRec(), ns, ["robust", "geometric"], blocks)
    text = "\n".join(format_native(rep, ["robust", "geometric"], show_text=True))
    assert "robust (default)" in text and "height only" in text
    assert "hwr-set-01     sentences    3     CER 0.0000  hit 100.0%  lines 3/3" in text
    assert "    robust: xxxxxx xxxxxx xxxxxx" in text
    assert "sentences (1 note, 3 rows)" in text and "list (1 note, 2 rows)" in text
    assert "all (2 notes, 5 rows)" in text and "split right 2/2" in text
    assert "not scored: 'Sketch': not titled hwr-set-0N" in text and "blocks not written yet: 3" in text
    js = native_json(rep)
    n1 = js["notes"][0]
    assert n1["title"] == "hwr-set-01" and n1["groupings"]["robust"]["counts"] == [0, 20, 0, 3, 1, 1]
    assert n1["groupings"]["geometric"]["lines_found"] == 3 and js["missing_blocks"] == [3]
    assert js["skipped"] == [{"title": "Sketch", "why": "not titled hwr-set-0N"}]
    json.dumps(js)


# ---- the command ----

def _set_zip(tmp_path):
    sentences = load_sentences()
    pairs = [(f"hwr-set-{n:02d}", build_note(sum((line_strokes(40 * k) for k in range(len(sentences[n]))), [])))
             for n in (1, 6)]
    return make_zip(tmp_path / "hwr-set.zip", pairs + [("Sketch", GOLDEN)])


def test_cli_native_runs_and_saves(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    from test_recognise_onnx import toy_model
    model = toy_model(tmp_path / "toy.onnx")
    z, out = _set_zip(tmp_path), tmp_path / "n.json"
    capsys.readouterr()
    assert main(["native", str(z), "--model", str(model), "--grouping", "robust,geometric", "--show-text",
                 "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "native" in text and "2 set note(s) scored" in text and "toy.onnx" in text
    assert "hwr-set-01     sentences    20" in text and "hwr-set-06     list         10" in text
    assert "lines 20/20" in text and "lines 10/10" in text and "    robust: aaaaa aaaaa" in text
    assert "blocks not written yet: 2, 3, 4, 5, 7, 8" in text and "not scored: 'Sketch'" in text
    js = json.loads(out.read_text())
    assert js["meta"]["data"]["set"] == "trilium-native" and [n["block"] for n in js["notes"]] == [1, 6]
    assert set(js["notes"][0]["groupings"]) == {"robust", "geometric"}


@pytest.mark.parametrize("flags, message", [
    (["--grouping", "robust,spiral"], "unknown grouping"),
    (["--lexicon", "x.tsv"], "need --decoder beam"),
])
def test_cli_native_refuses_bad_flags(tmp_path, capsys, flags, message):
    pytest.importorskip("onnxruntime")
    from test_recognise_onnx import toy_model
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["native", str(_set_zip(tmp_path)), "--model", str(model), *flags]) == 2
    assert message in capsys.readouterr().out


def test_cli_native_with_no_set_notes(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    from test_recognise_onnx import toy_model
    model = toy_model(tmp_path / "toy.onnx")
    z = make_zip(tmp_path / "e.zip", [("Sketch", GOLDEN)])
    assert main(["native", str(z), "--model", str(model)]) == 2
    out = capsys.readouterr().out
    assert "no hwr-set-0N notes" in out and "not scored: 'Sketch'" in out
    assert main(["native", str(tmp_path / "missing.zip"), "--model", str(model)]) == 2


def test_cli_native_check_explains_a_count_mismatch(tmp_path, capsys):
    z = make_zip(tmp_path / "e.zip", [("hwr-set-01", build_note(line_strokes(0)))])
    assert main(["native-check", str(z)]) == 1
    out = capsys.readouterr().out
    assert "1 lines found" in out and "`native` scores it whole" in out


def test_totals_pool_edits_and_characters_over_notes(tmp_path):
    blocks = load_blocks(SET)
    ns = notes(tmp_path, ("hwr-set-01", build_note(rows(6, 6, 6))), ("hwr-set-02", build_note(rows(6, 6, gap=4))))
    rep = run_native(CountRec(), ns, ["robust"], blocks)
    a, b = (s.counts["robust"] for s in rep["scored"])
    assert a.edits == 0 and b.edits > 0
    pooled = (a.edits + b.edits) / (a.chars + b.chars)
    all_line = next(l for l in format_native(rep, ["robust"]) if l.strip().startswith("all ("))
    assert f"CER {pooled:.4f}" in all_line and "split right 1/2" in all_line
