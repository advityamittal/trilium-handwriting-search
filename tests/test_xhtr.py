"""The xournalpp-htr baseline adapter, run against stand-ins shaped like xournalpp_htr's own API
(models.py, documents.py and inference_models.py, read at commit 7af3212). Plumbing only: the
real package and its models are not installed here, so nothing in this file measures accuracy."""
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_iamondb import make_db

from trilium_hwr import evaluate
from trilium_hwr.__main__ import main
from trilium_hwr.baselines import (XHTR_CAVEAT, XHTR_PIPELINE, RecogniserUnavailable,
                                   XournalppHtrLine, get_baseline, use_headless_matplotlib)
from trilium_hwr.ink import Stroke

GREEDY = "2026-11-03_online_word_detector_hub_simple_htr_ondb"
IMAGE = "2026-09-02_yolo_detector"


def bar(x, y0=100.0, y1=150.0):
    return Stroke(points=[(x, y0, 0.5), (x, y1, 0.5)], width=1.0)


class Detector:
    loads = 0

    @classmethod
    def from_pretrained(cls):
        cls.loads += 1
        return cls()

    def group_strokes(self, strokes):
        # Stand-in rule: strokes less than 20 points apart (left edges) are one word. Groups are
        # returned right to left, to check that the adapter sorts words left to right.
        groups, current = [], [0]
        for i in range(1, len(strokes)):
            if strokes[i][0].min() - strokes[i - 1][0].min() < 20:
                current.append(i)
            else:
                groups.append(frozenset(current))
                current = [i]
        groups.append(frozenset(current))
        return list(reversed(groups))


class Recogniser:
    loads = 0
    decoders: list = []

    def __init__(self):
        self.lexicon = None

    @classmethod
    def from_pretrained(cls):
        cls.loads += 1
        return cls()

    @classmethod
    def load_vocabulary(cls):
        return ["word", "list"]

    def use_lexicon(self, words):
        self.lexicon = words

    def recognize(self, crop, decoder="greedy"):
        Recogniser.decoders.append(decoder)
        return f"w{crop.shape[1]}"  # the crop's width stands for what was read


def fake_modules(compute=None, active=None):
    """(models, documents, inference_models) shaped like xournalpp_htr's."""
    Detector.loads = Recogniser.loads = 0
    Recogniser.decoders = []
    renders = []

    def render(word, box, dpi):
        if active is not None:
            active.append(1)
            time.sleep(0.005)
            assert len(active) == 1, "two lines rendered at once"
            active.pop()
        renders.append((len(word), box, dpi))
        xmin, _, xmax, _ = box
        return np.zeros((4, int(round(xmax - xmin))), dtype=np.uint8)

    models = SimpleNamespace(
        PIPELINE_MODELS={XHTR_PIPELINE: ((Detector, Recogniser), True), GREEDY: ((Detector, Recogniser), False),
                         IMAGE: ((Detector, Recogniser), False)},
        ONLINE_DETECTOR_PIPELINES={XHTR_PIPELINE, GREEDY},
        ONLINE_DETECTOR_BEAM_VOCAB_PIPELINES={XHTR_PIPELINE},
        ONLINE_DETECTOR_CROP_PADDING=3.0,
        _render_isolated_strokes=render,
        WordPrediction=lambda **kw: SimpleNamespace(**kw),
        compute_predictions=compute,
        pipeline_files=lambda name: [("PellelNitram/xournalpp-htr-word-detector-online", "model.npz"),
                                     ("PellelNitram/xournalpp-htr-word-detector-online", "config.json"),
                                     ("PellelNitram/xournalpp-htr-simple-htr", "vocabulary.txt"),
                                     ("PellelNitram/xournalpp-htr-simple-htr", "vocabulary.txt")],
        renders=renders,
    )
    documents = SimpleNamespace(StrokesDocument=lambda strokes, w, h: SimpleNamespace(strokes=strokes, w=w, h=h))
    return models, documents, SimpleNamespace()


def test_not_installed_says_how_to_install(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_xhtr(name, *a, **kw):
        if name.startswith("xournalpp_htr"):
            raise ImportError(name)
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_xhtr)
    with pytest.raises(RecogniserUnavailable, match="requirements-xhtr.txt"):
        XournalppHtrLine()


def test_headless_matplotlib_sets_agg_and_switches_an_imported_matplotlib(monkeypatch):
    # v0.34.1: on macOS the default "macosx" backend refused figures in eval's worker threads.
    env = {"MPLBACKEND": "macosx"}
    use_headless_matplotlib(env)
    assert env["MPLBACKEND"] == "Agg"
    calls = []
    monkeypatch.setitem(sys.modules, "matplotlib", SimpleNamespace(use=lambda *a, **kw: calls.append((a, kw))))
    use_headless_matplotlib({})
    assert calls == [(("Agg",), {"force": True})]


def test_matplotlib_is_headless_before_xournalpp_htr_is_imported(monkeypatch):
    import builtins
    real = builtins.__import__
    seen = []
    models, documents, inference = fake_modules()
    package = SimpleNamespace(models=models, documents=documents, inference_models=inference)

    def spy(name, *a, **kw):
        if name == "xournalpp_htr":
            seen.append(os.environ.get("MPLBACKEND"))
            return package
        return real(name, *a, **kw)
    monkeypatch.setenv("MPLBACKEND", "macosx")   # what a Mac user's shell may carry; restored after the test
    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)
    monkeypatch.setattr(builtins, "__import__", spy)
    rec = XournalppHtrLine()
    monkeypatch.undo()
    assert seen == ["Agg"]
    assert len(rec.recognise_line([bar(10), bar(15), bar(60)]).split()) == 2   # it still reads


def test_pipeline_and_size_are_checked():
    mods = fake_modules()
    with pytest.raises(ValueError, match="unknown"):
        XournalppHtrLine(pipeline="nope", modules=mods)
    with pytest.raises(ValueError, match="--xhtr-exact"):
        XournalppHtrLine(pipeline=IMAGE, modules=mods)  # an image pipeline needs their own loop
    XournalppHtrLine(pipeline=IMAGE, exact=True, modules=mods)
    with pytest.raises(ValueError, match="positive"):
        XournalppHtrLine(line_pt=0, modules=mods)


def test_line_is_scaled_to_line_pt_and_moved_to_the_margin():
    rec = XournalppHtrLine(line_pt=28, modules=fake_modules())
    arrays, width, height = rec.to_points([bar(1000), bar(1100, 120, 200)])  # 100 units tall, 100 wide
    assert height == pytest.approx(48) and width == pytest.approx(48)
    ys = np.concatenate([y for _, y in arrays])
    xs = np.concatenate([x for x, _ in arrays])
    assert ys.min() == pytest.approx(10) and ys.max() == pytest.approx(38)  # 28 pt tall, y still down
    assert xs.min() == pytest.approx(10) and xs.max() == pytest.approx(38)
    assert arrays[0][1].tolist() == pytest.approx([10, 24])  # the first bar: 100..150 -> top half


def test_words_left_to_right_beam_with_word_list_models_loaded_once():
    mods = fake_modules()
    rec = XournalppHtrLine(modules=mods)
    # three words: bars at 0,5 | 300 | 600,610 (units); line height 50 -> 28 pt, 0.56 pt per unit
    line = [bar(0), bar(5), bar(300), bar(600), bar(610)]
    first = rec.recognise_line(line)
    second = rec.recognise_line(line)
    assert first == second and len(first.split()) == 3
    widths = [int(w[1:]) for w in first.split()]
    assert widths == [9, 6, 12]  # 5/5.6 units wide + 2 x 3 pt padding, in their left-to-right order
    assert Detector.loads == 1 and Recogniser.loads == 1  # loaded once, not per line
    assert set(Recogniser.decoders) == {"beam"} and rec._loaded[1].lexicon == ["word", "list"]
    assert {dpi for _, _, dpi in mods[0].renders} == {150}
    assert rec.recognise_line([]) == "" and rec.recognise_line([Stroke(points=[], width=1)]) == ""


def test_greedy_pipeline_has_no_word_list():
    rec = XournalppHtrLine(pipeline=GREEDY, modules=fake_modules())
    assert rec.recognise_line([bar(0), bar(300)]).count("w") == 2
    assert set(Recogniser.decoders) == {"greedy"} and rec._loaded[1].lexicon is None


def test_exact_mode_hands_their_function_one_page_and_joins_its_words():
    calls = []

    def compute(pipeline, document):
        calls.append((pipeline, document))
        words = [SimpleNamespace(text="world", xmin=30.0, ymin=10.0), SimpleNamespace(text=" ", xmin=20.0, ymin=10.0),
                 SimpleNamespace(text="hello", xmin=10.0, ymin=10.0)]
        return {0: words}
    rec = XournalppHtrLine(exact=True, modules=fake_modules(compute))
    assert rec.recognise_line([bar(0), bar(300)]) == "hello world"
    pipeline, doc = calls[0]
    assert pipeline == XHTR_PIPELINE and doc.h == pytest.approx(48) and len(doc.strokes) == 2
    assert Detector.loads == 0  # their function loads its own models
    assert "their compute_predictions per line" in rec.describe()


def test_lines_are_read_one_at_a_time_under_parallel_jobs():
    rec = XournalppHtrLine(modules=fake_modules(active=[]))
    items = [evaluate.Item(id=f"l{i}", group="g", text="x", strokes=[bar(0), bar(300)]) for i in range(8)]
    results = evaluate.run(rec, items, jobs=4)
    assert [r.error for r in results] == [None] * 8 and all(r.hyp for r in results)


def test_describe_and_caveat_reach_the_printed_summary(tmp_path, capsys, monkeypatch):
    import trilium_hwr.baselines as b
    made = {}

    class Patched(XournalppHtrLine):
        def __init__(self, **kw):
            made.update(kw)
            super().__init__(modules=fake_modules(), **kw)
    monkeypatch.setitem(b.BASELINES, "xournalpp-htr", Patched)
    make_db(tmp_path)
    (tmp_path / "trainset.txt").write_text("a01-000u\n")
    out = tmp_path / "r.jsonl"
    assert main(["eval", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--part", "train",
                 "--baseline", "xournalpp-htr", "--xhtr-line-pt", "24", "--out", str(out), "--jobs", "2"]) == 0
    text = capsys.readouterr().out
    assert made == {"line_pt": 24.0, "exact": False}
    assert "recogniser: xournalpp-htr: xournalpp_htr" in text and "line scaled to 24 pt" in text
    assert f"CAVEAT: {XHTR_CAVEAT}" in text
    meta, results = evaluate.read_results(out)
    assert meta["caveat"] == XHTR_CAVEAT and len(results) == 2
    assert main(["rescore", str(out)]) == 0 and "CAVEAT" in capsys.readouterr().out


def test_tesseract_runs_carry_no_caveat():
    rec = get_baseline("tesseract-line", runner=lambda cmd, data: b"x")
    assert evaluate.new_meta(rec, {}, 1, None)["caveat"] is None


# --- which model files a run used (v0.14.0) ----------------------------------------------------

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def hf_cache(root, files):
    """A cache laid out like huggingface_hub's: models--<org>--<name>/refs/main + snapshots/<commit>/."""
    for repo, name, data in files:
        d = root / ("models--" + repo.replace("/", "--"))
        (d / "refs").mkdir(parents=True, exist_ok=True)
        (d / "refs" / "main").write_text(COMMIT)
        (d / "snapshots" / COMMIT).mkdir(parents=True, exist_ok=True)
        (d / "snapshots" / COMMIT / name).write_bytes(data)
    return root


def test_model_files_reads_commit_and_hash_from_the_hf_cache(tmp_path):
    pytest.importorskip("huggingface_hub")
    import hashlib
    online = "PellelNitram/xournalpp-htr-word-detector-online"
    cache = hf_cache(tmp_path, [(online, "model.npz", b"weights"), (online, "config.json", b"{}")])
    rows = XournalppHtrLine(modules=fake_modules()).model_files(cache_dir=cache)
    assert [(r["repo"], r["file"]) for r in rows] == [(online, "model.npz"), (online, "config.json"),
                                                      ("PellelNitram/xournalpp-htr-simple-htr", "vocabulary.txt")]
    assert rows[0]["commit"] == COMMIT and rows[0]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert rows[2]["commit"] is None and rows[2]["sha256"] is None  # not downloaded: listed, not invented
    from trilium_hwr.baselines import format_model_files
    printed = format_model_files(rows)
    assert printed[0] == (f"model file: {online}/model.npz @ 0123456789ab  sha256 "
                          + hashlib.sha256(b"weights").hexdigest()[:16])
    assert printed[2].endswith("vocabulary.txt NOT IN THE CACHE")


def test_model_files_never_raises(monkeypatch):
    import builtins
    rec = XournalppHtrLine(modules=fake_modules())
    real = builtins.__import__

    def no_hub(name, *a, **kw):
        if name.startswith("huggingface_hub"):
            raise ImportError(name)
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_hub)
    assert "huggingface_hub is not installed" in rec.model_files()[0]["error"]
    monkeypatch.undo()
    del rec._models.pipeline_files
    rows = rec.model_files()
    assert len(rows) == 1 and rows[0]["error"].startswith("cannot list the pipeline\'s files")
    from trilium_hwr.baselines import format_model_files
    assert format_model_files(rows)[0].startswith("model files: cannot list")


def test_snapshot_commit_from_a_cache_path():
    from trilium_hwr.baselines import _hf_snapshot_commit
    assert _hf_snapshot_commit(f"/c/models--a--b/snapshots/{COMMIT}/model.onnx") == COMMIT
    assert _hf_snapshot_commit(f"/c/models--a--b/snapshots/{COMMIT}/sub/model.onnx") == COMMIT
    assert _hf_snapshot_commit("/somewhere/model.onnx") is None


def test_eval_saves_and_prints_the_model_files(tmp_path, capsys, monkeypatch):
    import trilium_hwr.baselines as b
    rows = [{"repo": "org/detector", "file": "model.npz", "commit": COMMIT, "sha256": "ab" * 32},
            {"repo": "org/htr", "file": "vocabulary.txt", "commit": None, "sha256": None}]
    calls = []

    class Patched(XournalppHtrLine):
        def __init__(self, **kw):
            super().__init__(modules=fake_modules(), **kw)

        def model_files(self, cache_dir=None):
            calls.append(len(Recogniser.decoders))  # how many words had been read when it was asked
            return rows
    monkeypatch.setitem(b.BASELINES, "xournalpp-htr", Patched)
    make_db(tmp_path)
    (tmp_path / "trainset.txt").write_text("a01-000u\n")
    out = tmp_path / "r.jsonl"
    assert main(["eval", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--part", "train",
                 "--baseline", "xournalpp-htr", "--out", str(out), "--jobs", "1"]) == 0
    text = capsys.readouterr().out
    assert calls and calls[0] > 0  # asked after the run, once the models were in use
    assert f"model file: org/detector/model.npz @ {COMMIT[:12]}  sha256 {'ab' * 8}" in text
    assert "model file: org/htr/vocabulary.txt NOT IN THE CACHE" in text
    meta, _ = evaluate.read_results(out)
    assert meta["models"] == rows
    assert main(["rescore", str(out)]) == 0 and "model file: org/detector/model.npz" in capsys.readouterr().out


def test_tesseract_runs_record_no_model_files(tmp_path, capsys, monkeypatch):
    from trilium_hwr import __main__ as cli
    monkeypatch.setattr(cli, "_recogniser", lambda args: get_baseline("tesseract-line", runner=lambda c, d: b"x"))
    make_db(tmp_path)
    (tmp_path / "trainset.txt").write_text("a01-000u\n")
    out = tmp_path / "t.jsonl"
    assert main(["eval", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--part", "train",
                 "--out", str(out), "--jobs", "1"]) == 0
    assert "model file" not in capsys.readouterr().out
    assert "models" not in evaluate.read_results(out)[0]


def test_recognise_prints_the_model_files(tmp_path, capsys, monkeypatch):
    from trilium_hwr import __main__ as cli
    from trilium_hwr.ink import build_note
    rec = XournalppHtrLine(modules=fake_modules())
    monkeypatch.setattr(rec, "model_files", lambda cache_dir=None: [{"repo": "org/d", "file": "m", "commit": COMMIT,
                                                                     "sha256": "cd" * 32}])
    monkeypatch.setattr(cli, "_recogniser", lambda args: rec)
    note = tmp_path / "n.json"
    note.write_text(build_note([[(0.0, 0.0, 0.5), (0.0, 10.0, 0.5)], [(300.0, 0.0, 0.5), (300.0, 10.0, 0.5)]]))
    assert main(["recognise", str(note), "--baseline", "xournalpp-htr"]) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith(f"model file: org/d/m @ {COMMIT[:12]}  sha256 {'cd' * 8}")
