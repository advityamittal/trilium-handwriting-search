"""v0.46.0: a confidence number per line and per note (onnx_model.line_confidence, recognise_note,
js/recognise.mjs lineConfidence, js/note.mjs recogniseNote), the same in Python and JavaScript."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from trilium_hwr.ink import build_note
from trilium_hwr.recognise import format_note, recognise_note

REPO = Path(__file__).resolve().parent.parent
JS = REPO / "js"
HAS_NODE = shutil.which("node") is not None
HAS_NODE_RT = HAS_NODE and (JS / "node_modules" / "onnxruntime-node").exists() \
    and (JS / "node_modules" / "onnxruntime-web").exists()
needs_node = pytest.mark.skipif(not HAS_NODE, reason="node not available")
needs_node_rt = pytest.mark.skipif(not HAS_NODE_RT, reason="node + js/node_modules (cd js && npm ci) not available")


def row(y, n):
    return [[(10.0 * i, y, 0.5), (10.0 * i, y + 10, 0.5)] for i in range(n)]


class Plain:
    """A line recogniser without confidence (like the baselines)."""
    def recognise_line(self, strokes):
        return f"{len(strokes)} strokes"


class Scored(Plain):
    """Confidence 0.5 for 5-stroke lines over 10 frames, 0.9 for others over 30 frames; fails on 7."""
    def recognise_line_with_confidence(self, strokes):
        if len(strokes) == 7:
            raise RuntimeError("boom")
        return (f" {len(strokes)}  strokes ", 0.5, 10) if len(strokes) == 5 else (f"{len(strokes)} strokes", 0.9, 30)


def test_line_confidence_is_the_mean_best_class_probability():
    from trilium_hwr.onnx_model import line_confidence
    assert line_confidence(np.zeros((4, 5))) == pytest.approx(0.2)                 # guessing: 1 / C
    assert line_confidence(np.array([[0.0, 50.0, 0.0]] * 3)) == pytest.approx(1.0)  # certain
    two = np.array([[0.0, math.log(3.0)], [math.log(4.0), 0.0]])                   # p = 3/4, then 4/5
    assert line_confidence(two) == pytest.approx((0.75 + 0.8) / 2)
    logp = two - np.log(np.exp(two).sum(axis=1, keepdims=True))                    # log-probabilities: same
    assert line_confidence(logp) == pytest.approx(line_confidence(two))
    assert line_confidence(two + 1000.0) == pytest.approx(line_confidence(two))     # no overflow
    assert line_confidence(np.zeros((0, 5))) is None and line_confidence(np.zeros(5)) is None


def test_note_confidence_weights_lines_by_their_frames_and_skips_failed_lines():
    note = recognise_note(build_note(row(100, 6) + row(20, 5) + row(200, 7)), Scored(), title="T")
    assert note.text == "5 strokes\n6 strokes" and note.errors == ["RuntimeError: boom"]
    assert [(l.confidence, l.frames) for l in note.lines] == [(0.5, 10), (0.9, 30), (None, 0)]
    assert note.confidence == pytest.approx((0.5 * 10 + 0.9 * 30) / 40)
    assert format_note(note).startswith("== T: 3 line(s), 18 pen strokes, ") and ", confidence 0.80\n" in format_note(note)


def test_no_confidence_without_a_scoring_recogniser_or_ink():
    note = recognise_note(build_note(row(100, 6)), Plain())
    assert note.text == "6 strokes" and note.lines[0].confidence is None and note.confidence is None
    assert "confidence" not in format_note(note)
    assert recognise_note(build_note([]), Scored()).confidence is None


onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from test_jscheck import make_decoder, write_lexicon  # noqa: E402
from test_recognise_onnx import toy_model  # noqa: E402


def test_onnx_line_gives_text_confidence_and_frames(tmp_path):
    from trilium_hwr.features import line_features
    from trilium_hwr.ink import parse_ink
    from trilium_hwr.onnx_model import OnnxCtcLine, line_confidence
    rec = OnnxCtcLine(toy_model(tmp_path / "toy.onnx"))
    strokes = parse_ink(build_note(row(0, 3))).strokes
    text, conf, frames = rec.recognise_line_with_confidence(strokes)
    scores = rec.scores(line_features(strokes))
    assert text == rec.recognise_line(strokes) == "aa"
    assert frames == len(scores) and conf == line_confidence(scores) and 0.5 < conf < 1.0
    assert rec.recognise_line_with_confidence([]) == ("", None, 0)
    note = recognise_note(build_note(row(0, 6) + row(100, 5)), rec)
    assert note.confidence is not None and [l.frames > 0 for l in note.lines] == [True, True]


def test_confidence_does_not_depend_on_the_decoder(tmp_path):
    from test_js_note import small_model

    from trilium_hwr.features import line_features
    from trilium_hwr.ink import parse_ink
    from trilium_hwr.onnx_model import OnnxCtcLine
    rec = OnnxCtcLine(small_model(tmp_path / "m.onnx"))
    strokes = parse_ink(build_note(row(0, 8))).strokes
    _, greedy, frames = rec.recognise_line_with_confidence(strokes)
    assert frames == len(rec.scores(line_features(strokes))) < len(line_features(strokes))   # stride 2: model frames
    rec.decoder = make_decoder(rec.charset, write_lexicon(tmp_path / "words.tsv"))
    _, beam, frames2 = rec.recognise_line_with_confidence(strokes)
    assert beam == greedy and frames2 == frames > 0


def test_fixtures_hold_pythons_confidence(tmp_path):
    from trilium_hwr.__main__ import main
    from trilium_hwr.onnx_model import OnnxCtcLine
    from trilium_hwr.recognise import GROUPINGS
    from trilium_hwr.ink import Stroke
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--int8", "--out", str(out), "--notes", "--limit", "3"]) == 0
    rec = OnnxCtcLine(out / "toy.int8.onnx")
    for l in json.loads((out / "lines.fixture.json").read_text())["lines"]:
        strokes = [Stroke(points=[tuple(p) for p in s], width=1.0) for s in l["strokes"]]
        assert (l["py"], l["conf"], l["frames"]) == rec.recognise_line_with_confidence(strokes)
    nf = json.loads((out / "notes.fixture.json").read_text())
    note = nf["notes"][1]
    for name, group in GROUPINGS.items():
        assert note["conf"][name] == recognise_note(note["content"], rec, group=group).confidence is not None


def _node(code):
    r = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=120, cwd=JS)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


@needs_node
def test_js_line_and_note_confidence_match_python_by_hand():
    from trilium_hwr.onnx_model import line_confidence
    rng = np.random.default_rng(3)
    scores = rng.normal(0, 3, size=(37, 9))
    got = _node(f"""
        import {{ lineConfidence }} from "./recognise.mjs";
        import {{ noteConfidence, recogniseNote }} from "./note.mjs";
        const s = Float32Array.from({json.dumps(scores.astype(np.float32).ravel().tolist())});
        const scored = {{ recogniseLineWithConfidence(st) {{
          if (st.length === 7) throw new Error("boom");
          return st.length === 5 ? {{ text: " 5  strokes ", confidence: 0.5, frames: 10 }}
                                 : {{ text: `${{st.length}} strokes`, confidence: 0.9, frames: 30 }}; }} }};
        const plain = {{ recogniseLine: (st) => `${{st.length}} strokes` }};
        const a = await recogniseNote({json.dumps(build_note(row(100, 6) + row(20, 5) + row(200, 7)))}, scored);
        const b = await recogniseNote({json.dumps(build_note(row(100, 6)))}, plain);
        console.log(JSON.stringify({{ line: lineConfidence(s, 37, 9), empty: lineConfidence(s, 0, 9),
          a: [a.text, a.confidence, a.lines.map((l) => [l.confidence, l.frames])], b: [b.text, b.confidence],
          none: noteConfidence([]) }}));""")
    assert got["line"] == pytest.approx(line_confidence(scores.astype(np.float32)), abs=1e-12)
    assert got["empty"] is None and got["none"] is None
    assert got["a"] == ["5 strokes\n6 strokes", pytest.approx(0.8), [[0.5, 10], [0.9, 30], [None, 0]]]
    assert got["b"] == ["6 strokes", None]


def _run(script, *args):
    return subprocess.run(["node", str(JS / script), *map(str, args)], capture_output=True, text=True, timeout=600)


@needs_node_rt
def test_js_confidence_matches_python_on_a_real_graph(tmp_path):
    from test_js_note import small_model

    from trilium_hwr.__main__ import main
    model = small_model(tmp_path / "m.onnx")
    assert main(["js-fixture", str(model), "--int8", "--out", str(tmp_path / "jsc"), "--notes", "--limit", "0"]) == 0
    for extra in ([], ["--web"]):
        r = _run("e2e-check.mjs", tmp_path / "jsc", *extra)
        assert "confidence within 0.0001 of Python: 40/40 lines" in r.stdout, r.stdout + r.stderr
        r = _run("note-check.mjs", tmp_path / "jsc", *extra)
        for g in ("robust", "order", "geometric"):
            assert f"confidence within 0.0001: 8/8 notes" in r.stdout.split(g.ljust(9), 1)[1].split("\n", 1)[0], r.stdout


@needs_node_rt
def test_js_checks_say_when_a_fixture_has_no_confidence(tmp_path):
    from trilium_hwr.__main__ import main
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--out", str(out), "--notes", "--limit", "2"]) == 0
    for name in ("lines.fixture.json", "notes.fixture.json"):     # as a v0.45.0 fixture: no confidence
        fx = json.loads((out / name).read_text())
        for row_ in fx.get("lines", []) + fx.get("notes", []):
            row_.pop("conf", None)
        (out / name).write_text(json.dumps(fx))
    r = _run("e2e-check.mjs", out)
    assert r.returncode == 0 and "confidence: not in this fixture (made before v0.46.0)" in r.stdout, r.stdout
    r = _run("note-check.mjs", out)
    assert r.returncode == 0 and "confidence within" not in r.stdout, r.stdout
