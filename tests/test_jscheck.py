"""js-fixture and js/ort-check.mjs: does the exported recogniser give the same scores in
onnxruntime-node / onnxruntime-web as in Python? The Node tests run only where `node` and
js/node_modules (cd js && npm ci) exist; elsewhere they skip."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from trilium_hwr.__main__ import main
from trilium_hwr.evaluate import Item
from trilium_hwr.ink import Stroke
from trilium_hwr.jscheck import b64, compare, item_inputs, random_inputs, read_fixture, unb64

REPO = Path(__file__).resolve().parent.parent
CHECK = REPO / "js" / "ort-check.mjs"
HAS_NODE_RT = shutil.which("node") is not None and (REPO / "js" / "node_modules" / "onnxruntime-node").exists() \
    and (REPO / "js" / "node_modules" / "onnxruntime-web").exists()
needs_node = pytest.mark.skipif(not HAS_NODE_RT, reason="node + js/node_modules (cd js && npm ci) not available")


def test_b64_round_trip_is_exact():
    a = np.array([[0.1, -2.5e-8, 3.0e30], [np.pi, 0.0, -0.0]], dtype=np.float32)
    back = unb64(b64(a), a.shape)
    assert back.dtype == np.dtype("<f4") and np.array_equal(back, a)


def test_random_inputs_are_shaped_like_features():
    xs = random_inputs(lengths=(2, 7))
    assert [x.shape for _, x in xs] == [(2, 3), (7, 3)]
    assert set(np.unique(xs[1][1][:, 2])) <= {0.0, 1.0}
    assert [i for i, _ in xs] == ["random-2", "random-7"]


def test_item_inputs_skip_lines_too_short_and_stop_at_limit():
    def item(i, n):
        return Item(id=i, group="g", text="x", strokes=[Stroke([(10.0 * k, 0.0, 0.5), (10.0 * k, 10.0, 0.5)], 1.0)
                                                         for k in range(n)])
    one_dot = Item(id="dot", group="g", text="x", strokes=[Stroke([(0.0, 0.0, 0.5)], 1.0)])
    got = item_inputs([one_dot, item("a", 3), item("b", 4), item("c", 5)], limit=2)
    assert [i for i, _ in got] == ["a", "b"]
    assert all(x.dtype == np.float32 and x.shape[1] == 3 and len(x) >= 2 for _, x in got)


def _fx(scores):
    return {"cases": [{"id": "c", "scores_shape": list(scores.shape), "scores": b64(scores)}]}


def test_compare_counts_real_flips_not_near_ties():
    ref = np.array([[[0.0, 5.0, 1.0], [2.0, 2.0005, 0.0], [3.0, 0.0, 0.0]]], dtype=np.float32)
    assert compare(_fx(ref), {"c": ref.copy()})["ok"]
    tie = ref.copy()
    tie[0, 1] = [2.0005, 2.0, 0.0]          # a near-tie (margin 5e-4 <= atol) swaps: not a flip
    r = compare(_fx(ref), {"c": tie})
    assert r["argmax_flips"] == 0 and r["ok"]
    flip = ref.copy()
    flip[0, 0] = [0.0, 1.0, 5.0]            # a clear best class changes: a flip, and a big diff
    r = compare(_fx(ref), {"c": flip})
    assert r["argmax_flips"] == 1 and not r["ok"] and r["max_abs_diff"] == pytest.approx(4.0)
    drift = ref + np.array([0.0, 0.0, 0.01], dtype=np.float32)   # scores move, no best class changes
    r = compare(_fx(ref), {"c": drift})
    assert r["ok"] and not r["scores_within_atol"] and r["max_abs_diff"] == pytest.approx(0.01)
    r = compare(_fx(ref), {"c": ref[:, :2]})
    assert r["bad_shapes"] == ["c"] and not r["ok"]


onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from test_recognise_onnx import toy_model  # noqa: E402


def test_cli_writes_fixtures_python_agrees_with_itself(tmp_path, capsys):
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "6 inputs (random feature rows" in text and "ort-check.mjs" in text
    fx = read_fixture(out / "toy.fixture.json")
    assert (out / "toy.onnx").exists() and (out / "toy.charset.json").exists()
    assert fx["model"] == "toy.onnx" and fx["input"] == "x" and fx["output"] == "logits"
    assert [c["x_shape"][1] for c in fx["cases"]] == [2, 3, 101, 400, 1000, 1600]
    # Re-run the copied model in Python: the fixture's scores are what onnxruntime gives.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out / "toy.onnx"), providers=["CPUExecutionProvider"])
    got = {c["id"]: sess.run(None, {"x": unb64(c["x"], c["x_shape"])})[0] for c in fx["cases"]}
    r = compare(fx, got)
    assert r["ok"] and r["max_abs_diff"] == 0.0 and r["frames"] == 2 + 3 + 101 + 400 + 1000 + 1600


def test_cli_int8_and_real_lines_and_refusals(tmp_path, capsys):
    from test_eval import iam_with_lists
    model = toy_model(tmp_path / "toy.onnx")
    root = iam_with_lists(tmp_path / "db")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--int8", "--out", str(out), "--iamondb", str(root), "--part", "train"]) == 0
    assert "1 inputs (train part of" in capsys.readouterr().out
    assert (out / "toy.int8.onnx").exists() and (out / "toy.int8.fixture.json").exists()
    assert read_fixture(out / "toy.int8.fixture.json")["cases"][0]["id"] == "a01-000u-01"
    assert main(["js-fixture", str(tmp_path / "missing.onnx"), "--out", str(out)]) == 2
    assert main(["js-fixture", str(model), "--out", str(out), "--iamondb", str(root), "--part", "val1"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError, match="not a trilium-hwr-js-fixture"):
        read_fixture(bad)


def _node(dir_, *extra):
    return subprocess.run(["node", str(CHECK), str(dir_), "--runs", "1", *extra], capture_output=True, text=True,
                          timeout=300)


@needs_node
def test_node_and_web_runtimes_match_python_on_the_toy_model(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["js-fixture", str(model), "--int8", "--out", str(tmp_path / "jsc")]) == 0
    r = _node(tmp_path / "jsc")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("onnxruntime-node 1.31.1: MATCH") == 2 and r.stdout.count("onnxruntime-web 1.31.1: MATCH") == 2
    assert "ALL MATCH" in r.stdout and "install size" in r.stdout


@needs_node
def test_node_check_fails_on_a_tampered_fixture(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--out", str(out)]) == 0
    fx = json.loads((out / "toy.fixture.json").read_text())
    c = fx["cases"][2]
    s = unb64(c["scores"], c["scores_shape"]).copy()
    s[0, 0, :] = s[0, 0, ::-1] + 10.0           # a different best class, far outside atol
    c["scores"] = b64(s)
    (out / "toy.fixture.json").write_text(json.dumps(fx))
    r = _node(out, "--backends", "node")
    assert r.returncode == 1 and "MISMATCH" in r.stdout and "best-class flips 1/" in r.stdout
    assert _node(out, "--backends", "gpu").returncode == 2
    assert _node(tmp_path / "empty-dir-that-is-missing").returncode == 2


@needs_node
def test_node_check_passes_score_drift_that_keeps_every_best_class(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--out", str(out)]) == 0
    fx = json.loads((out / "toy.fixture.json").read_text())
    c = fx["cases"][3]
    c["scores"] = b64(unb64(c["scores"], c["scores_shape"]) + np.float32(0.01))   # every class moves alike
    (out / "toy.fixture.json").write_text(json.dumps(fx))
    r = _node(out, "--backends", "node")
    assert r.returncode == 0 and ": MATCH  max |diff| 1.00e-2" in r.stdout and "NOTE: scores differ" in r.stdout


@needs_node
def test_the_real_recogniser_shape_runs_in_both_js_runtimes_fp32_and_int8(tmp_path):
    """The BiLSTM + CTC graph as exported (opset 18, LSTM ops) and its int8 copy (DynamicQuantizeLSTM,
    MatMulInteger) load and match in onnxruntime-node and onnxruntime-web. Untrained small copy:
    this checks the operators and the numbers, not accuracy."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    from trilium_hwr.charset import Charset
    from trilium_hwr.model import build_small
    from trilium_hwr.train import export_onnx
    torch.manual_seed(0)
    cs = Charset("abc .")
    path = export_onnx(build_small(cs.num_classes).eval(), cs, tmp_path / "m.onnx")
    assert main(["js-fixture", str(path), "--int8", "--out", str(tmp_path / "jsc")]) == 0
    r = _node(tmp_path / "jsc")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count(": MATCH") == 4
