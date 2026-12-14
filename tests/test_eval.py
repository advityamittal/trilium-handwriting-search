"""Eval harness and Tesseract baseline. Data here is hand-made (shaped like the real sets):
these tests check plumbing, never accuracy."""
import shutil

import pytest

from test_export_native import line_strokes, make_zip
from test_iamondb import make_db

from trilium_hwr import evaluate, score
from trilium_hwr.__main__ import main
from trilium_hwr.baselines import RecogniserUnavailable, TesseractLine, get_baseline
from trilium_hwr.ink import Stroke, build_note

HAS_TESSERACT = shutil.which("tesseract") is not None


class Echo:
    """Fake recogniser: returns a fixed answer per stroke count; fails on demand."""
    name = "echo"

    def __init__(self, fail_on=None):
        self.fail_on = fail_on

    def describe(self):
        return "echo (test)"

    def recognise_line(self, strokes):
        if self.fail_on is not None and len(strokes) == self.fail_on:
            raise RuntimeError("boom")
        return f"{len(strokes)} strokes"


def block_word():
    """'HELL' in straight block strokes, 10 units tall."""
    def L(pts):
        return Stroke(points=[(x, y, 0.5) for x, y in pts], width=1.5)
    def H(o): return [L([(o, 0), (o, 10)]), L([(o + 6, 0), (o + 6, 10)]), L([(o, 5), (o + 6, 5)])]
    def E(o): return [L([(o + 6, 0), (o, 0), (o, 10), (o + 6, 10)]), L([(o, 5), (o + 5, 5)])]
    def Ll(o): return [L([(o, 0), (o, 10), (o + 6, 10)])]
    out = []
    for i, f in enumerate([H, E, Ll, Ll]):
        out += f(9 * i)
    return out


def iam_with_lists(tmp_path):
    make_db(tmp_path)  # a01-000u-01, -02 labelled; -03 unlabelled
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_f.txt").write_text("a01-000u-03\n")
    return tmp_path


def test_iamondb_items_take_one_part_and_count_the_rest(tmp_path):
    root = iam_with_lists(tmp_path)
    items, data = evaluate.iamondb_items(root, root, "train")
    assert [(i.id, i.group, i.text) for i in items] == [("a01-000u-01", "a01-000u", "A MOVE to stop")]
    assert data == {"set": "iamondb", "part": "train", "unlabelled_lines": 1, "lines_in_no_list": 1}
    with pytest.raises(evaluate.DataError, match="not found"):
        evaluate.iamondb_items(root, root, "val1")


def test_native_items_pair_or_refuse(tmp_path):
    from trilium_hwr import native
    real = native.load_sentences
    good = build_note(sum((line_strokes(40 * k) for k in range(20)), []))
    z = make_zip(tmp_path / "ok.zip", [("hwr-set-01", good)])
    items, data = evaluate.native_items(z)
    assert len(items) == 20 and items[0].id == "hwr-set-01#01" and items[0].text == real()[1][0]
    assert data == {"set": "trilium-native", "notes": 1}
    bad = make_zip(tmp_path / "bad.zip", [("hwr-set-01", good), ("hwr-set-02", build_note(line_strokes(0)))])
    with pytest.raises(evaluate.DataError, match="hwr-set-02"):
        evaluate.native_items(bad)


def test_run_keeps_order_and_counts_errors():
    items = [evaluate.Item(id=f"l{i}", group="g", text="x", strokes=[None] * i) for i in range(1, 6)]
    results = evaluate.run(Echo(fail_on=3), items, jobs=3)
    assert [r.id for r in results] == ["l1", "l2", "l3", "l4", "l5"]
    assert [r.hyp for r in results] == ["1 strokes", "2 strokes", "", "4 strokes", "5 strokes"]
    assert results[2].error == "RuntimeError: boom"


def test_results_round_trip_and_unscored_summary(tmp_path):
    items = [evaluate.Item(id="a", group="g1", text="hi there", strokes=[None])]
    rec = Echo()
    meta = evaluate.new_meta(rec, {"set": "test"}, 1, None)
    results = evaluate.run(rec, items)
    path = tmp_path / "r.jsonl"
    evaluate.write_results(path, meta, results)
    meta2, results2 = evaluate.read_results(path)
    assert meta2 == meta and results2 == results
    if not evaluate.scorer_ready():
        text = evaluate.summary(meta2, results2, str(path))
        assert "NOT SCORED" in text and "rescore" in text and "lines: 1  groups: 1" in text


def test_summary_uses_the_scorer_when_written(monkeypatch):
    # Stand-in scorer with fixed answers: checks the harness wiring, not the maths.
    monkeypatch.setattr(score, "normalise", lambda t: t)
    monkeypatch.setattr(score, "cer", lambda r, h: 0.0)
    monkeypatch.setattr(score, "wer", lambda r, h: 0.5)
    monkeypatch.setattr(score, "corpus_cer", lambda pairs: 0.25)
    results = [evaluate.Result("a", "g", "one two", "x", 0.1), evaluate.Result("b", "g", "three four", "y", 0.3)]
    s = evaluate.score_results(results)
    assert s == {"cer": 0.25, "wer": 0.5, "lines": 2, "ref_chars": 17, "ref_words": 4}
    assert "strict CER 0.2500  WER 0.5000" in evaluate.summary({"data": {}}, results)


def test_hit_rate_is_per_form_and_joins_lines_in_order():
    # Real score.py: each form is one searchable document; a word split across two forms
    # counts only where it was written.
    results = [evaluate.Result("f1-02", "f1", "budget friday", "budget fryday", 0.1),
               evaluate.Result("f1-01", "f1", "Call Dana", "call dana", 0.1),
               evaluate.Result("f2-01", "f2", "lake trip", "", 0.1, error="boom")]
    h = evaluate.hit_rate_by_group(results)
    # f1 queries: call, dana, budget, friday -> 3 hits; f2: lake, trip -> 0 hits
    assert h == {"hits": 3, "queries": 6, "groups": 2, "rate": 0.5}
    text = evaluate.summary({"data": {}}, results)
    assert "strict CER" in text and "search hit-rate 50.0%  (3/6 distinct words" in text and "2 forms/notes" in text
    assert evaluate.hit_rate_by_group([]) == {"hits": 0, "queries": 0, "groups": 0, "rate": 0.0}


def test_tesseract_line_command_and_output_cleanup():
    calls = []

    def runner(cmd, data):
        calls.append(cmd)
        return b"  HELL \n\n"
    rec = TesseractLine(runner=runner)
    assert rec.recognise_line(block_word()) == "HELL"
    assert calls[0][:3] == ["tesseract", "stdin", "stdout"] and calls[0][3:] == ["--psm", "7", "-l", "eng"]
    assert "psm 7" in rec.describe()


def test_missing_tesseract_is_reported():
    with pytest.raises(RecogniserUnavailable, match="Install Tesseract"):
        TesseractLine(binary="no-such-tesseract-binary")
    with pytest.raises(ValueError):
        get_baseline("nope")


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract not installed")
def test_real_tesseract_reads_block_letters():
    assert TesseractLine().recognise_line(block_word()).replace(" ", "").upper() == "HELL"


def test_cli_needs_official_splits(tmp_path, capsys):
    root = iam_with_lists(tmp_path)
    assert main(["eval", "--iamondb", str(root)]) == 2
    assert "--splits is required" in capsys.readouterr().out


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract not installed")
def test_cli_eval_end_to_end(tmp_path, capsys):
    root = iam_with_lists(tmp_path)
    out = tmp_path / "res.jsonl"
    assert main(["eval", "--iamondb", str(root), "--splits", str(root), "--part", "train",
                 "--out", str(out), "--jobs", "1"]) == 0
    text = capsys.readouterr().out
    assert "recogniser: tesseract-line: tesseract" in text and "lines: 1  groups: 1" in text
    meta, results = evaluate.read_results(out)
    assert results[0].ref == "A MOVE to stop" and meta["data"]["part"] == "train"
    assert main(["rescore", str(out)]) == 0


# --- page mode (tesseract-page, pairing item 3 option b; v0.8.0) -------------------------------

class PageEcho:
    """Fake page recogniser: reports how many lines it was given and their stroke counts."""
    name = "page-echo"
    unit = "page"

    def describe(self):
        return "page-echo (test)"

    def recognise_page(self, lines):
        if len(lines) == 3:
            raise RuntimeError("boom")
        return " ".join(f"{len(l)}s" for l in lines)


def test_render_page_stacks_lines_in_order():
    from trilium_hwr.render import render_page, render_strokes
    a, b = block_word(), block_word()[:2]
    page = render_page([a, b], line_height=64, gap=32, margin=24)
    ra, rb = render_strokes(a, height=64, pen_px=3), render_strokes(b, height=64, pen_px=3)
    assert page.size == (max(ra.width, rb.width) + 48, 64 + 32 + 64 + 48)
    assert page.crop((24, 24, 24 + ra.width, 24 + 64)).tobytes() == ra.tobytes()  # first line on top
    assert page.crop((24, 120, 24 + rb.width, 184)).tobytes() == rb.tobytes()
    assert render_page([]).getextrema() == (255, 255)


def test_tesseract_page_command_and_description():
    calls = []

    def runner(cmd, data):
        calls.append(cmd)
        return b"HELL\n\nHELL \n" if cmd[1] == "stdin" else b"tesseract 5.3.4\n"
    rec = get_baseline("tesseract-page", runner=runner)
    assert rec.unit == "page" and rec.recognise_page([block_word(), block_word()]) == "HELL HELL"
    assert calls[0] == ["tesseract", "stdin", "stdout", "--psm", "6", "-l", "eng"]
    assert "psm 6, lines stacked 32px apart" in rec.describe() and "tesseract 5.3.4" in rec.describe()
    assert TesseractLine(runner=runner).unit == "line"


def test_run_pages_one_result_per_group_lines_joined_in_order():
    items = [evaluate.Item(id="f2-01", group="f2", text="lake trip", strokes=[None]),
             evaluate.Item(id="f1-02", group="f1", text="budget friday", strokes=[None, None]),
             evaluate.Item(id="f1-01", group="f1", text="Call Dana", strokes=[None]),
             evaluate.Item(id="f3-01", group="f3", text="a", strokes=[]),
             evaluate.Item(id="f3-02", group="f3", text="b", strokes=[]),
             evaluate.Item(id="f3-03", group="f3", text="c", strokes=[])]
    results = evaluate.run_pages(PageEcho(), items, jobs=2)
    assert [(r.id, r.group, r.ref, r.hyp) for r in results] == [
        ("f1", "f1", "Call Dana\nbudget friday", "1s 2s"), ("f2", "f2", "lake trip", "1s"),
        ("f3", "f3", "a\nb\nc", "")]
    assert results[2].error == "RuntimeError: boom"
    meta = evaluate.new_meta(PageEcho(), {"set": "test"}, 2, None)
    text = evaluate.summary(meta, results)
    assert meta["unit"] == "page" and "pages: 3 (one per form/note; each read whole)" in text
    assert "latency per page" in text and "scored per page, lines joined in order" in text
    assert "search hit-rate 0.0%  (0/6 distinct words" in text


def test_cli_limit_counts_whole_pages_for_a_page_recogniser(tmp_path, capsys, monkeypatch):
    from trilium_hwr import __main__ as cli
    root = tmp_path
    make_db(root, lines=("a01-000u-01", "a01-000u-02", "b01-000u-01"))
    b = root / "ascii-all" / "ascii" / "b01" / "b01-000"
    b.mkdir(parents=True)
    (b / "b01-000u.txt").write_text("CSR:\n\nSecond form\n")
    (root / "trainset.txt").write_text("a01-000u\nb01-000u\n")
    monkeypatch.setattr(cli, "_recogniser", lambda args: PageEcho())
    assert main(["eval", "--iamondb", str(root), "--splits", str(root), "--part", "train",
                 "--out", str(tmp_path / "all.jsonl"), "--jobs", "1"]) == 0
    assert "pages: 2" in capsys.readouterr().out
    out = tmp_path / "res.jsonl"
    assert main(["eval", "--iamondb", str(root), "--splits", str(root), "--part", "train", "--limit", "1",
                 "--out", str(out), "--jobs", "1"]) == 0
    assert "pages: 1 (one per form/note; each read whole)  (limited to the first 1 pages by id)" in capsys.readouterr().out
    meta, results = evaluate.read_results(out)
    assert meta["unit"] == "page" and [(r.id, r.ref) for r in results] == [("a01-000u", "A MOVE to stop\nMr. Gaitskell from")]


def test_recognise_note_with_a_page_recogniser():
    from trilium_hwr.recognise import format_note, recognise_note
    rows = [[(10.0 * i, y, 0.5), (10.0 * i, y + 10, 0.5)] for y in (100, 20) for i in range(6)]
    note = recognise_note(build_note(rows), PageEcho(), title="T")
    assert note.page and note.text == "6s 6s" and len(note.lines) == 1
    assert format_note(note).startswith("== T: read as one page, 12 pen strokes")


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract not installed")
def test_real_tesseract_reads_a_stacked_page():
    from trilium_hwr.baselines import TesseractPage
    lower = [Stroke(points=[(x + 50, y, p) for x, y, p in s.points], width=s.width) for s in block_word()]
    assert TesseractPage().recognise_page([block_word(), lower]).replace(" ", "").upper() == "HELLHELL"


# --- v0.30.0: a run where every line failed is NOT a score (found on a run whose models couldn't download) ---
class AlwaysFails:
    name = "fails"

    def describe(self):
        return "fails (test)"

    def recognise_line(self, strokes):
        raise RuntimeError("ProxyError: 403 Forbidden")


def test_every_line_failed_is_not_scored_and_partial_failures_are_named():
    failed = [evaluate.Result("a", "g", "one two", "", 0.1, "ProxyError: 403"),
              evaluate.Result("b", "g", "three", "", 0.1, "ProxyError: 403")]
    text = evaluate.summary({"data": {}}, failed)
    assert evaluate.all_failed(failed) and "NOT SCORED - every line failed" in text and "ProxyError: 403" in text
    assert "strict CER" not in text and "hit-rate" not in text
    some = [failed[0], evaluate.Result("b", "g", "three", "three", 0.1)]
    text = evaluate.summary({"data": {}}, some)
    assert not evaluate.all_failed(some) and "WARNING: 1 of 2 lines failed and are scored as empty" in text
    assert not evaluate.all_failed([]) and "WARNING" not in evaluate.summary({"data": {}}, some[1:])


def test_cli_eval_exits_1_when_nothing_was_recognised(tmp_path, capsys, monkeypatch):
    import trilium_hwr.__main__ as cli
    root = iam_with_lists(tmp_path)
    monkeypatch.setattr(cli, "_recogniser", lambda args: AlwaysFails())
    out = tmp_path / "res.jsonl"
    assert main(["eval", "--iamondb", str(root), "--splits", str(root), "--part", "train", "--out", str(out),
                 "--jobs", "1"]) == 1
    assert "NOT SCORED - every line failed" in capsys.readouterr().out
    assert evaluate.read_results(out)[1][0].error   # the hypotheses file is still written, for the log
