"""v0.34.0: bootstrap intervals by writer and the paired comparison. Hand-made results: these tests check
the plumbing and the arithmetic, never accuracy."""
import json

import pytest

from trilium_hwr import evaluate, intervals
from trilium_hwr.__main__ import main
from trilium_hwr.evaluate import Result


def line(writer, form, n, ref, hyp):
    return Result(f"{writer}-{form:03d}-{n:02d}", f"{writer}-{form:03d}", ref, hyp, 0.1)


def run_of(per_writer):
    """{writer: [(ref, hyp), ...]} -> results, two forms per writer, lines in order."""
    out = []
    for w, rows in per_writer.items():
        for i, (ref, hyp) in enumerate(rows):
            out.append(line(w, i % 2, i + 1, ref, hyp))
    return out


MIXED = run_of({
    "a00": [("the quick brown fox", "the quick brown fox"), ("jumps over lazy dogs", "jumps ovar lazy dogs")],
    "a01": [("never again tomorrow", "never agian tomorow"), ("small words here", "smal words")],
    "a02": [("handwriting search works", "handwriting search works"), ("plain text", "plain text")],
})


def test_point_estimates_are_the_headline_numbers():
    counts = intervals.cluster_counts(MIXED, "writer")
    ci = intervals.bootstrap(counts, draws=200)
    s, h = evaluate.score_results(MIXED), evaluate.hit_rate_by_group(MIXED)
    assert ci["cer"][0] == pytest.approx(s["cer"])
    assert ci["wer"][0] == pytest.approx(s["wer"])
    assert ci["hit_rate"][0] == pytest.approx(h["rate"])
    for point, lo, hi in ci.values():
        assert lo <= point <= hi


def test_same_seed_same_interval_and_identical_writers_collapse_it():
    counts = intervals.cluster_counts(MIXED, "writer")
    assert intervals.bootstrap(counts, draws=300) == intervals.bootstrap(counts, draws=300)
    same = run_of({w: [("some words written", "some wards written")] for w in ("a00", "a01", "a02", "a03")})
    for point, lo, hi in intervals.bootstrap(intervals.cluster_counts(same, "writer"), draws=300).values():
        assert lo == pytest.approx(point) == pytest.approx(hi)


def test_writers_not_lines_are_resampled():
    """One writer all wrong, three all right, ten lines each. Resampling writers, a quarter of the draws
    hold no line of the bad writer (0.75**4 = 32%), so the low end is 0. Resampling the 40 lines would
    almost never draw zero bad lines, so this fails if the unit slips back to lines."""
    rows = {"a00": [("abcd efgh", "zzzz zzzz")] * 10}
    rows.update({w: [("abcd efgh", "abcd efgh")] * 10 for w in ("a01", "a02", "a03")})
    res = [Result(f"{w}-000-{i:02d}", f"{w}-000", ref, hyp, 0.1)
           for w, rs in rows.items() for i, (ref, hyp) in enumerate(rs, 1)]
    counts = intervals.cluster_counts(res, "writer")
    assert sorted(counts) == ["a00", "a01", "a02", "a03"]
    point, lo, hi = intervals.bootstrap(counts)["cer"]
    assert point == pytest.approx(8 / 36) and lo == 0.0 and hi >= 0.4   # 8 edits per bad line (the space matches)


def test_cluster_units():
    r = Result("b17-003-02", "b17-003", "x", "x", 0.1)
    assert intervals.cluster_of(r, "writer") == "b17"
    assert intervals.cluster_of(r, "form/note") == "b17-003"
    with pytest.raises(ValueError, match="writer code"):
        intervals.cluster_of(Result("note one#01", "note one", "x", "x", 0.1), "writer")


def test_unit_is_writer_only_on_a_brush_as_iamondb_folder(tmp_path):
    assert intervals.cluster_unit(None) == "form/note"
    assert intervals.cluster_unit(tmp_path) == "form/note"          # plain IAM-OnDB: the prefix isn't a writer
    (tmp_path / "BRUSH-AS-IAMONDB.json").write_text("{}")
    assert intervals.cluster_unit(tmp_path) == "writer"


def test_paired_comparison_finds_a_clear_winner_and_a_tie():
    good = run_of({w: [("reading handwritten notes", "reading handwritten notes")] for w in ("a00", "a01", "a02", "a03")})
    bad = run_of({w: [("reading handwritten notes", "raeding handwriten nots")] for w in ("a00", "a01", "a02", "a03")})
    text = "\n".join(intervals.compare_lines({"recogniser": "model"}, good, {"recogniser": "tess"}, bad, "writer",
                                             draws=300))
    assert "resampling the 4 writers" in text and "only 4 writers, so the interval is rough" in text
    assert "strict CER: A 0.0000" in text and "A better in 100% of draws  -> A better (interval excludes 0: yes)" in text
    assert "search hit-rate: A 100.0%  B 0.0%" in text
    tie = "\n".join(intervals.compare_lines({}, good, {}, good, "writer", draws=300))
    assert tie.count("no clear difference") == 3 and "A-B +0.0000 [+0.0000, +0.0000]" in tie


def test_paired_draws_take_the_same_writers_for_both_runs():
    """Writers of very different difficulty, A one character better than B on every writer. Drawn in pairs,
    every draw says A is better and a run against itself differs by exactly 0; drawn independently, the
    writer-to-writer spread would swamp both."""
    ref = "abcdefghijklmnopqrst"
    a_rows, b_rows = {}, {}
    for i, w in enumerate(("a00", "a01", "a02", "a03", "a04", "a05")):
        errs = 2 * i + 2
        b_rows[w] = [(ref, "z" * errs + ref[errs:])]
        a_rows[w] = [(ref, "z" * (errs - 1) + ref[errs - 1:])]
    a, b = run_of(a_rows), run_of(b_rows)
    cer = intervals.paired_bootstrap(intervals.cluster_counts(a, "writer"), intervals.cluster_counts(b, "writer"))["cer"]
    assert cer[2] == pytest.approx(-0.05) and cer[4] < 0 and cer[5] == 1.0
    self_cmp = intervals.paired_bootstrap(intervals.cluster_counts(MIXED, "writer"), intervals.cluster_counts(MIXED, "writer"))
    assert all(v[3] == v[4] == 0.0 for v in self_cmp.values())


def test_paired_comparison_refuses_different_lines():
    with pytest.raises(ValueError, match="same lines"):
        intervals.compare_lines({}, MIXED, {}, MIXED[:-1], "writer")


def save(path, results, unit="line", recogniser="r"):
    evaluate.write_results(path, {"unit": unit, "recogniser": recogniser}, results)
    return str(path)


def test_rescore_ci_prints_after_the_summary(tmp_path, capsys):
    p = save(tmp_path / "m.jsonl", MIXED)
    assert main(["rescore", p, "--ci"]) == 0
    out = capsys.readouterr().out
    assert out.index("strict CER") < out.index("interval (all lines): 95% bootstrap interval, resampling the 6 form/notes")
    assert "give --iamondb with a brush-as-iamondb folder" in out


def test_compare_cli(tmp_path, capsys):
    (tmp_path / "BRUSH-AS-IAMONDB.json").write_text("{}")
    a = save(tmp_path / "a.jsonl", MIXED, recogniser="model")
    b = save(tmp_path / "b.jsonl", [Result(r.id, r.group, r.ref, "", 0.1) for r in MIXED], recogniser="tess")
    assert main(["compare", a, b, "--iamondb", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "resampling the 3 writers" in out and "A = model" in out and "B = tess" in out
    page = save(tmp_path / "p.jsonl", MIXED, unit="page")
    assert main(["compare", a, page]) == 2
    assert "page run" in capsys.readouterr().out
    short = save(tmp_path / "s.jsonl", MIXED[:3])
    assert main(["compare", a, short]) == 2
    assert "can't compare" in capsys.readouterr().out
    assert main(["compare", a, b, "--novel-text-only"]) == 2
    assert "needs --iamondb" in capsys.readouterr().out
