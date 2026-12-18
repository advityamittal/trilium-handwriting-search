"""v0.33.0: the unseen-text subset (lines whose exact text is in no train line). Hand-made data and
results: these tests check the plumbing and the arithmetic, never accuracy."""
from argparse import Namespace

import pytest

from test_brush import make_brush
from trilium_hwr import evaluate, iamondb, macrun
from trilium_hwr.__main__ import main
from trilium_hwr.brush_train import convert
from trilium_hwr.evaluate import Result


def ascii_form(root, form, texts):
    d = root / "ascii-all" / "ascii" / form[:3] / form[:7]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{form}.txt").write_text("Name: x\n\nCSR:\n\n" + "\n".join(texts) + "\n")


@pytest.fixture
def tiny(tmp_path):
    """Two train forms (one listed whole, one listed by a single line) and one test form."""
    ascii_form(tmp_path, "a01-000u", ["the quick fox", "jumps over"])
    ascii_form(tmp_path, "a02-000", ["lazy dogs", "never listed"])
    ascii_form(tmp_path, "b01-000", ["the quick fox", "a new sentence"])
    (tmp_path / "trainset.txt").write_text("a01-000u\na02-000-01\n")
    (tmp_path / "testset_f.txt").write_text("b01-000\n")
    return tmp_path


def test_part_texts_reads_whole_forms_and_single_listed_lines(tiny):
    assert evaluate.part_texts(tiny, tiny, "train") == {"the quick fox", "jumps over", "lazy dogs"}
    assert evaluate.part_texts(tiny, tiny, "test") == {"the quick fox", "a new sentence"}
    with pytest.raises(evaluate.DataError, match="not found"):
        evaluate.part_texts(tiny, tiny, "val1")


def results():
    return [Result("b01-000-01", "b01-000", "the quick fox", "the quick fox", 0.1),
            Result("b01-000-02", "b01-000", "a new sentence", "a new sentance", 0.1),
            Result("b01-000-03", "b01-000", " lazy dogs ", "xx", 0.1)]


def test_subset_keeps_only_lines_whose_text_is_unseen_and_scores_only_them(tiny):
    seen = evaluate.part_texts(tiny, tiny, "train")
    keep = evaluate.novel_text_subset(results(), seen)
    assert [r.id for r in keep] == ["b01-000-02"]          # exact text after a strip; " lazy dogs " is seen
    text = evaluate.novel_text_summary({"unit": "line"}, results(), seen)
    assert "1 of 3 lines have a text that is in no train line (2 share their exact text with a train line)" in text
    # one substitution in 14 reference characters: the subset's CER is that line's alone
    assert "strict CER 0.0714" in text and "(14 reference chars, 3 words, 1 lines)" in text
    assert "search hit-rate 0.0%  (0/1 distinct words" in text   # the one word of >= 4 letters, "sentence", is missed
    assert "always give the line count (1)" in text


def test_subset_is_refused_for_page_runs_and_failed_runs(tiny):
    seen = {"x"}
    assert "not available for a page recogniser" in evaluate.novel_text_summary({"unit": "page"}, results(), seen)
    failed = [Result("b01-000-01", "b01-000", "a", "", 0.1, error="boom")]
    assert "NOT SCORED" in evaluate.novel_text_summary({"unit": "line"}, failed, seen)
    assert "no line left to score" in evaluate.novel_text_summary({"unit": "line"}, results()[:1], {"the quick fox"})


def test_rescore_prints_the_full_score_then_the_subset(tiny, tmp_path, capsys):
    out = tmp_path / "res.jsonl"
    evaluate.write_results(out, {"unit": "line", "data": {"set": "iamondb", "part": "test"}}, results())
    assert main(["rescore", str(out), "--novel-text-only"]) == 2
    assert "needs --iamondb" in capsys.readouterr().out
    assert main(["rescore", str(out), "--novel-text-only", "--iamondb", str(tiny)]) == 0
    text = capsys.readouterr().out
    full, subset = text.index("strict CER"), text.index("unseen writers AND unseen text")
    assert full < subset                                     # the pre-registered all-lines number comes first
    assert "1 of 3 lines" in text
    assert main(["rescore", str(out)]) == 0 and "unseen" not in capsys.readouterr().out


def test_eval_needs_iamondb_for_the_subset(tmp_path, capsys):
    make_brush(tmp_path / "b", writers=("0",), per_writer=1)
    assert main(["eval", "--brush", str(tmp_path / "b"), "--novel-text-only"]) == 2
    assert "--novel-text-only needs --iamondb" in capsys.readouterr().out


def test_eval_flag_mistake_is_reported_before_any_recogniser_is_loaded(tmp_path, capsys, monkeypatch):
    # The check above failed on a machine without tesseract: the default recogniser was looked up first.
    import trilium_hwr.__main__ as cli

    def no_recogniser(args):
        raise AssertionError("recogniser loaded before the flags were checked")

    monkeypatch.setattr(cli, "_recogniser", no_recogniser)
    make_brush(tmp_path / "b", writers=("0",), per_writer=1)
    assert main(["eval", "--brush", str(tmp_path / "b"), "--novel-text-only"]) == 2
    assert "--novel-text-only needs --iamondb" in capsys.readouterr().out
    assert main(["eval", "--brush", str(tmp_path / "b"), "--novel-text-only", "--model", "nope.onnx"]) == 2
    assert "--novel-text-only needs --iamondb" in capsys.readouterr().out


def test_converted_brush_train_texts_and_the_mac_run_flags(tmp_path):
    make_brush(tmp_path / "b", writers=tuple(str(i) for i in range(10)), per_writer=3)
    out = tmp_path / "o"
    meta = convert(tmp_path / "b", out)
    train = evaluate.part_texts(out, out, "train")
    parts = iamondb.load_split_lists(out)
    expect = {s.text for s in iamondb.iter_samples(out) if iamondb.assign_by_lists(s.line_id, parts) == "train"}
    assert train == expect and len(train) == meta["lines"]["train"]
    base = dict(splits=None, out=str(tmp_path / "run"), device="cpu", epochs=1, model_module="trilium_hwr.model:build",
                jobs=1, brush=None, pretrain=False, stride4=False, resume=False, dry_run=True)
    have = macrun.Have(torch=True, xhtr=False, node=False, js_modules=False, device="cpu")
    by = {s.name: s for s in macrun.plan(Namespace(iamondb=str(out), **base), have)}
    for name in ("eval-tesseract-line", "eval-model", "eval-model-int8"):
        assert "--novel-text-only" in by[name].argv, name
    assert "--novel-text-only" not in by["eval-tesseract-page"].argv   # a page run can't be split into lines
    plain = tmp_path / "plain"
    plain.mkdir()
    by = {s.name: s for s in macrun.plan(Namespace(iamondb=str(plain), **base), have)}
    assert all("--novel-text-only" not in s.argv for s in by.values() if s.argv)
