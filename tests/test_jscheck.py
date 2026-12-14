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


# --- v0.41.0: the word-list decoder in JavaScript (js/decode.mjs, js/decode-check.mjs) ---------------
DECODE_CHECK = REPO / "js" / "decode-check.mjs"
HAS_NODE = shutil.which("node") is not None
needs_plain_node = pytest.mark.skipif(not HAS_NODE, reason="node not available")
WORDS = {"the": 900, "tea": 40, "ten": 60, "net": 30, "into": 80, "listen": 20, "silent": 15, "stone": 25,
         "notes": 70, "list": 50, "late": 45, "tale": 10, "real": 35, "steel": 12, "sea": 33, "ease": 9,
         "one": 300, "on": 400, "no": 350, "is": 500, "it": 450, "so": 200, "to": 800, "a": 700, "end": 90}
ALPHABET = " aeilnorst'-,dh"


def write_lexicon(path):
    path.write_text("# test list\n" + "".join(f"{w}\t{f}\n" for w, f in WORDS.items()), encoding="utf-8")
    return path


def peaky_scores(rng, n_lines=40):
    """Frame scores that spell a text (words from the list, some not, a hyphen, an 's, a comma) with
    noise: some frames are unclear between two letters, so the word list and the beam both matter."""
    from trilium_hwr.charset import Charset
    cs = Charset(ALPHABET)
    extra = ["silent-stone", "tea's", "senor", "lid", "notes,", "to-do"]
    out = []
    for i in range(n_lines):
        words = [str(rng.choice(list(WORDS) + extra)) for _ in range(int(rng.integers(1, 6)))]
        text = " ".join(words)
        frames = []
        for ch in text:
            k = cs.chars.index(ch) + 1
            for _ in range(int(rng.integers(1, 4))):
                row = rng.normal(0, 1.0, cs.num_classes)
                row[k] += float(rng.uniform(2.0, 7.0))
                if rng.random() < 0.25:                      # an unclear frame: a second letter close behind
                    row[int(rng.integers(1, cs.num_classes))] += float(rng.uniform(2.0, 7.0))
                frames.append(row)
            blank = rng.normal(0, 1.0, cs.num_classes)
            blank[0] += 6.0
            frames.append(blank)
        out.append((f"line-{i:02d}", np.array(frames, dtype=np.float32)))
    out.append(("empty", np.zeros((0, cs.num_classes), dtype=np.float32)))
    return cs, out


def make_decoder(cs, lexicon=None, **kw):
    from trilium_hwr.decode import BeamConfig, BeamDecoder, load_lexicon
    cfg = BeamConfig(**{"beam_width": 8, "alpha": 0.35, "beta": 3.0, "oov_penalty": 2.5, "prune": -10.0, **kw})
    return BeamDecoder(cs, load_lexicon(lexicon) if lexicon else None, cfg)


def test_decoder_fixture_holds_scores_setting_list_and_python_text(tmp_path):
    from trilium_hwr.jscheck import DECODER_FORMAT, write_decoder_fixture
    cs, cases = peaky_scores(np.random.default_rng(1), n_lines=5)
    lex = write_lexicon(tmp_path / "words.tsv")
    dec = make_decoder(cs, lex)
    path = write_decoder_fixture(cases, dec, tmp_path / "out", "m.int8.onnx", "test")
    fx = json.loads(path.read_text())
    assert fx["format"] == DECODER_FORMAT and fx["model"] == "m.int8.onnx" and fx["chars"] == ALPHABET
    assert fx["C"] == len(ALPHABET) + 1 and fx["config"] == {"beam_width": 8, "alpha": 0.35, "beta": 3.0,
                                                             "oov_penalty": 2.5, "prune": -10.0}
    assert [l["id"] for l in fx["lines"]] == [c for c, _ in cases] and fx["lines"][-1] == {"id": "empty", "T": 0, "py": ""}
    assert [l["py"] for l in fx["lines"]] == [dec.decode(s) for _, s in cases]
    flat = np.fromfile(tmp_path / "out" / "decoder.scores.f32", dtype="<f4")
    assert np.array_equal(flat, np.concatenate([s for _, s in cases]).ravel())
    assert (tmp_path / "out" / "decoder.lexicon.tsv").read_bytes() == lex.read_bytes()
    assert fx["lexicon"] == "decoder.lexicon.tsv" and fx["lexicon_sha256"] == dec.lexicon.sha256
    with pytest.raises(ValueError, match="scores must be"):
        write_decoder_fixture([("bad", np.zeros((3, 2)))], dec, tmp_path / "bad", "m", "test")


def test_cli_decoder_fixture_uses_the_last_models_scores_and_refuses_bad_flags(tmp_path, capsys):
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--int8", "--out", str(out), "--decoder", "beam", "--beam-width", "4"]) == 0
    text = capsys.readouterr().out
    assert "decode-check.mjs" in text and "scores of toy.int8.onnx" in text
    fx = json.loads((out / "decoder.fixture.json").read_text())
    assert fx["model"] == "toy.int8.onnx" and fx["lexicon"] is None and fx["config"]["beam_width"] == 4
    assert [l["T"] for l in fx["lines"]] == [c["scores_shape"][1] for c in read_fixture(out / "toy.int8.fixture.json")["cases"]]
    assert main(["js-fixture", str(model), "--out", str(out), "--lexicon", str(write_lexicon(tmp_path / "w.tsv"))]) == 2
    assert "need --decoder beam" in capsys.readouterr().out
    assert main(["js-fixture", str(model), "--out", str(out), "--decoder", "beam", "--lexicon", str(tmp_path / "w.tsv"),
                 "--lm-weight", "0.3"]) == 2
    assert "space character" in capsys.readouterr().out   # the toy alphabet has no space: no word list


def _decode_check(dir_):
    return subprocess.run(["node", str(DECODE_CHECK), str(dir_)], capture_output=True, text=True, timeout=300)


@needs_plain_node
def test_js_decoder_gives_pythons_text_with_and_without_a_word_list(tmp_path):
    from trilium_hwr.jscheck import write_decoder_fixture
    cs, cases = peaky_scores(np.random.default_rng(7))
    lex = write_lexicon(tmp_path / "words.tsv")
    # exact ties: two letters with equal scores in every frame, beam width 1 (which one survives is the
    # tie-break rule: the first one inserted, as heapq.nlargest keeps it)
    tie = np.full((6, cs.num_classes), -5.0, dtype=np.float32)
    tie[:, cs.chars.index("a") + 1] = tie[:, cs.chars.index("e") + 1] = 2.0
    tie[1::2, 0] = 3.0
    cases = cases + [("tie", tie)]
    for name, dec in (("lex", make_decoder(cs, lex)), ("plain", make_decoder(cs, None, alpha=0.0, oov_penalty=0.0)),
                      ("narrow", make_decoder(cs, lex, beam_width=1, prune=-3.0)),
                      ("tight-prune", make_decoder(cs, lex, beam_width=4, prune=-0.3)),
                      ("tie", make_decoder(cs, None, beam_width=1, alpha=0.0, beta=0.0, oov_penalty=0.0))):
        write_decoder_fixture(cases, dec, tmp_path / name, "synthetic scores", "test")
        r = _decode_check(tmp_path / name)
        assert r.returncode == 0, r.stdout + r.stderr
        assert f"text identical to Python: {len(cases)}/{len(cases)} lines" in r.stdout and "ALL MATCH" in r.stdout
    texts = {l["py"] for l in json.loads((tmp_path / "lex" / "decoder.fixture.json").read_text())["lines"]}
    assert len(texts) > 30   # the fixture really varies


@needs_plain_node
def test_js_decoder_check_fails_on_a_changed_text_and_a_bad_folder(tmp_path):
    from trilium_hwr.jscheck import write_decoder_fixture
    cs, cases = peaky_scores(np.random.default_rng(3), n_lines=6)
    write_decoder_fixture(cases, make_decoder(cs, write_lexicon(tmp_path / "w.tsv")), tmp_path / "d", "m", "test")
    fx = json.loads((tmp_path / "d" / "decoder.fixture.json").read_text())
    fx["lines"][2]["py"] += "x"
    (tmp_path / "d" / "decoder.fixture.json").write_text(json.dumps(fx))
    r = _decode_check(tmp_path / "d")
    assert r.returncode == 1 and "MISMATCH" in r.stdout and "DIFF line-02" in r.stdout and "5/7 lines" not in r.stdout
    assert "6/7 lines" in r.stdout
    assert _decode_check(tmp_path / "missing").returncode == 2
    (tmp_path / "d" / "decoder.scores.f32").write_bytes(b"\0" * 8)
    r = _decode_check(tmp_path / "d")
    assert r.returncode == 2 and "expects" in r.stdout


@needs_plain_node
def test_js_decoder_on_the_cli_fixture_of_a_model(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["js-fixture", str(model), "--out", str(tmp_path / "jsc"), "--decoder", "beam"]) == 0
    r = _decode_check(tmp_path / "jsc")
    assert r.returncode == 0 and "6/6 lines" in r.stdout and "ALL MATCH" in r.stdout, r.stdout + r.stderr


@needs_plain_node
def test_js_word_matching_gives_pythons_log_probabilities(tmp_path):
    from trilium_hwr.decode import load_lexicon, word_logp
    lex_path = write_lexicon(tmp_path / "w.tsv")
    lex = load_lexicon(lex_path)
    tokens = ["the", "The", "Said,", "'tis", "tea's", "TEA'S", "silent-stone", "to/do", "notes,", "(one)",
              "123", "", "--", "senor", "a-b-c", "it's-the", "ease-123", "x"]
    script = (f"import {{ loadLexicon, wordLogp }} from {json.dumps((REPO / 'js' / 'decode.mjs').as_uri())};"
              f"import {{ readFileSync }} from 'node:fs';"
              f"const lex = loadLexicon(readFileSync({json.dumps(str(lex_path))}, 'utf8'));"
              f"console.log(JSON.stringify({json.dumps(tokens)}.map((t) => wordLogp(lex, t, 2.5))));")
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    py = [word_logp(lex, t, 2.5) for t in tokens]
    assert [v is None for v in js] == [v is None for v in py]
    assert all(a is None or a == pytest.approx(b, abs=1e-12) for a, b in zip(js, py))
