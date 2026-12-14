"""Word-list CTC beam decoding (v0.38.0): decode.py, tune.py and the eval flags. Hand-made numbers only."""
import json
import math
import sys
import types

import numpy as np
import pytest

from trilium_hwr.charset import Charset
from trilium_hwr.decode import (BeamConfig, BeamDecoder, Lexicon, LexiconError, load_lexicon, log_softmax,
                                make_lexicon, word_logp)
from trilium_hwr.tune import pick_setting, pick_width


def frames(charset, rows):
    """rows: [{char or '_' (blank): probability}] -> (T, C) log-probabilities (the rest share 1e-6)."""
    out = []
    for d in rows:
        v = np.full(charset.num_classes, 1e-6)
        for k, p in d.items():
            v[0 if k == "_" else charset.chars.index(k) + 1] = p
        out.append(v / v.sum())
    return np.log(np.array(out))


def lex(words, oov=1e-7):
    return Lexicon({w: math.log(p) for w, p in words.items()}, math.log(oov), "0" * 64, [], "toy.tsv")


# ---- the search itself

def test_beam_sums_paths_where_greedy_takes_one():
    # 2 frames, blank 0.6 / 'a' 0.4 each. Greedy: blank, blank -> "".
    # P("") = 0.36; P("a") = aa + a_ + _a = 0.16 + 0.24 + 0.24 = 0.64, so the beam says "a".
    cs = Charset("a")
    p = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert cs.decode_greedy(p.argmax(-1).tolist()) == ""
    best = BeamDecoder(cs).search(p)
    assert best[0][0] == "a" and best[0][1] == pytest.approx(math.log(0.64))
    assert best[1][0] == "" and best[1][1] == pytest.approx(math.log(0.36))


def test_a_repeated_letter_needs_a_blank_between():
    # a, a, a with no blank collapses to "a"; "aa" needs a blank in between: a _ a
    cs = Charset("a")
    p = frames(cs, [{"a": 1}, {"_": 1}, {"a": 1}])
    assert BeamDecoder(cs).decode(p) == "aa"
    p = frames(cs, [{"a": 1}, {"a": 1}, {"a": 1}])
    assert BeamDecoder(cs).decode(p) == "a"


def test_plain_beam_matches_greedy_when_one_path_dominates():
    rng = np.random.default_rng(0)
    cs = Charset("abc ")
    for _ in range(30):
        ids = rng.integers(0, cs.num_classes, size=12)
        p = np.full((12, cs.num_classes), -12.0)
        p[np.arange(12), ids] = 0.0
        assert BeamDecoder(cs).decode(p) == cs.decode_greedy(ids.tolist())


def test_log_softmax_makes_logits_into_log_probabilities_and_leaves_them_alone():
    x = np.array([[2.0, 0.0, -1.0]])
    y = log_softmax(x)
    assert np.exp(y).sum() == pytest.approx(1.0)
    assert np.allclose(log_softmax(y), y)


# ---- the word list at work

def test_word_list_puts_back_a_lost_space():
    # the space is less likely than the blank in frame 3, so greedy merges the words
    cs = Charset("ofthe ")
    p = frames(cs, [{"o": 1}, {"f": 1}, {"_": 0.6, " ": 0.4}, {"t": 1}, {"h": 1}, {"e": 1}])
    assert cs.decode_greedy(p.argmax(-1).tolist()) == "ofthe"
    assert BeamDecoder(cs).decode(p) == "ofthe"
    words = lex({"of": 0.03, "the": 0.05, "ofthe": 1e-7})
    assert BeamDecoder(cs, words, BeamConfig(alpha=0.3, beta=1.0)).decode(p) == "of the"


def test_word_list_fixes_an_unclear_letter():
    cs = Charset("abct ")
    p = frames(cs, [{"c": 1}, {"a": 0.45, "b": 0.55}, {"t": 1}])
    assert cs.decode_greedy(p.argmax(-1).tolist()) == "cbt"
    assert BeamDecoder(cs, lex({"cat": 1e-3}), BeamConfig(alpha=0.5)).decode(p) == "cat"


def test_words_not_in_the_list_still_come_out():
    cs = Charset("xyz ")
    p = frames(cs, [{"x": 1}, {"_": 1}, {"x": 1}, {"_": 1}, {"x": 1}])
    words = lex({"the": 0.05})
    assert BeamDecoder(cs, words, BeamConfig(alpha=1.0, beta=1.0, oov_penalty=2.5)).decode(p) == "xxx"


def test_word_score_terms():
    cs = Charset("ab ")
    words = lex({"ab": 0.01}, oov=1e-6)
    d = BeamDecoder(cs, words, BeamConfig(alpha=0.5, beta=2.0, oov_penalty=1.0))
    assert d.word_score("") == 0.0
    assert d.word_score("AB,") == pytest.approx(2.0 + 0.5 * math.log(0.01))
    assert d.word_score("ba") == pytest.approx(2.0 + 0.5 * (math.log(1e-6) - 1.0))


def test_word_matching():
    words = lex({"said": 0.01, "don't": 0.002, "john": 0.001, "well": 0.003, "known": 0.004})
    assert word_logp(words, "Said,") == words.logp["said"]
    assert word_logp(words, "\"Don't") == words.logp["don't"]
    assert word_logp(words, "John's") == words.logp["john"]
    assert word_logp(words, "well-known") == pytest.approx(words.logp["well"] + words.logp["known"])
    assert word_logp(words, "12:30") is None and word_logp(words, "&") is None
    assert word_logp(words, "zzz", oov_penalty=2.0) == pytest.approx(words.oov_logp - 2.0)


def test_decoder_settings_are_checked():
    cs = Charset("ab ")
    with pytest.raises(ValueError, match="needs a word list"):
        BeamDecoder(cs, None, BeamConfig(alpha=0.5))
    with pytest.raises(ValueError, match="space"):
        BeamDecoder(Charset("ab"), lex({"ab": 0.1}))
    with pytest.raises(ValueError, match="beam width"):
        BeamDecoder(cs, None, BeamConfig(beam_width=0))
    with pytest.raises(ValueError, match="prune"):
        BeamDecoder(cs, None, BeamConfig(prune=1.0))


# ---- word-list files

def test_load_lexicon(tmp_path):
    f = tmp_path / "w.tsv"
    f.write_bytes("# made by hand\n# licence: none\nthe\t3\nThe\t1\nof\t4\nalone\n".encode())
    words = load_lexicon(f)
    assert words.header == ["made by hand", "licence: none"]
    assert set(words.logp) == {"the", "of", "alone"}
    assert words.logp["the"] == pytest.approx(math.log(4 / 9))      # "The" and "the" add up
    assert sum(math.exp(v) for v in words.logp.values()) == pytest.approx(1.0)
    assert words.oov_logp == pytest.approx(math.log(1 / 9))
    import hashlib
    assert words.sha256 == hashlib.sha256(f.read_bytes()).hexdigest()


@pytest.mark.parametrize("body,msg", [("# only a header\n", "no words"), ("the\t0\n", "positive"),
                                      ("the\tlots\n", "not a number"), ("the\t-2\n", "positive")])
def test_bad_lexicon_files_are_refused(tmp_path, body, msg):
    f = tmp_path / "w.tsv"
    f.write_text(body)
    with pytest.raises(LexiconError, match=msg):
        load_lexicon(f)


def fake_wordfreq(monkeypatch):
    m = types.ModuleType("wordfreq")
    m.__version__ = "9.9.9"
    pool = ["the", "2024", "of", "don't", "#tag", "o'", "and", "a"]
    freq = {"the": 0.05, "of": 0.03, "don't": 0.001, "and": 0.02, "a": 0.02}
    m.top_n_list = lambda lang, n: pool[:n]
    m.word_frequency = lambda w, lang: freq[w]
    monkeypatch.setitem(sys.modules, "wordfreq", m)


def test_make_lexicon_keeps_plain_words_and_records_its_source(tmp_path, monkeypatch):
    fake_wordfreq(monkeypatch)
    info = make_lexicon(tmp_path / "w.tsv", size=4)
    text = (tmp_path / "w.tsv").read_text()
    body = [l for l in text.splitlines() if not l.startswith("#")]
    assert body == ["the\t0.05", "of\t0.03", "don't\t0.001", "and\t0.02"]
    assert "wordfreq 9.9.9" in text and "CC-BY-SA 4.0" in text and "never built from any validation" in text
    assert info["words"] == 4 and info["skipped"] == 3
    assert len(load_lexicon(tmp_path / "w.tsv")) == 4
    with pytest.raises(LexiconError, match="already exists"):
        make_lexicon(tmp_path / "w.tsv", size=4)


# ---- choosing a setting (tune.py's rule)

def row(cer, hit, a=0.5, b=1.0, o=0.0, w=16):
    return {"cer": cer, "hit_rate": hit, "alpha": a, "beta": b, "oov_penalty": o, "beam_width": w}


def test_pick_setting_lowest_cer_then_hit_rate_then_weakest_prior():
    rows = [row(0.0700, 0.70, a=0.2), row(0.0702, 0.75, a=0.5), row(0.0690, 0.60, a=1.0), row(0.0800, 0.90, a=0.1)]
    # 0.0690 is lowest; 0.0700 and 0.0702 are not within 0.0005 of it -> 0.0690 wins despite its hit-rate
    assert pick_setting(rows)["alpha"] == 1.0
    rows = [row(0.0690, 0.60, a=1.0), row(0.0694, 0.75, a=0.5), row(0.0694, 0.75, a=0.2, b=0.0)]
    assert pick_setting(rows)["alpha"] == 0.2      # same CER band and hit-rate -> smaller weight


def test_pick_width_takes_the_smallest_within_the_tie():
    rows = [row(0.0700, 0.7, w=4), row(0.0693, 0.7, w=8), row(0.0690, 0.7, w=16), row(0.0689, 0.7, w=32)]
    assert pick_width(rows)["beam_width"] == 8
    rows = [row(0.0800, 0.7, w=4), row(0.0689, 0.7, w=32)]
    assert pick_width(rows)["beam_width"] == 32


# ---- command line (toy ONNX model)

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

from trilium_hwr.__main__ import main  # noqa: E402
from trilium_hwr.onnx_model import OnnxCtcLine, charset_path  # noqa: E402

from test_mix import make_folder  # noqa: E402


def toy_model(path):
    """3 classes (blank, 'a', ' '): a pen lift reads as 'a', every other frame is a confident blank
    (peaky, like a trained CTC model; a flat toy would make long texts the most probable)."""
    w = np.zeros((3, 3), dtype=np.float32)
    w[2, 1] = 20.0
    b = np.array([8.0, 0.0, -8.0], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["xw"]), helper.make_node("Add", ["xw", "b"], ["logits"])],
        "toy", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "T", 3])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "T", 3])],
        initializer=[helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten()),
                     helper.make_tensor("b", TensorProto.FLOAT, b.shape, b)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    charset_path(path).write_text(Charset("a ").to_json(), encoding="utf-8")
    return path


def toy_setup(tmp_path):
    folder = make_folder(tmp_path / "data", {"train": {"x00-000": ["a"]},
                                             "val1": {"x01-000": ["a", "a"], "x02-000": ["a"]},
                                             "test": {"x03-000": ["a"]}})
    words = tmp_path / "w.tsv"
    words.write_text("# toy\nthe\t3\na\t5\n")
    return toy_model(tmp_path / "toy.onnx"), folder, words


def test_decode_tune_refuses_a_test_part(tmp_path, capsys):
    model, folder, words = toy_setup(tmp_path)
    assert main(["decode-tune", "--model", str(model), "--iamondb", str(folder), "--part", "test",
                 "--lexicon", str(words)]) == 2
    assert "only runs on a validation part" in capsys.readouterr().out


def test_decode_tune_runs_the_grid_and_prints_the_test_command(tmp_path, capsys):
    model, folder, words = toy_setup(tmp_path)
    out = tmp_path / "tune.json"
    assert main(["decode-tune", "--model", str(model), "--iamondb", str(folder), "--lexicon", str(words),
                 "--alphas", "0.1,0.5", "--betas", "0,1", "--oov-penalties", "0", "--widths", "2,4",
                 "--jobs", "1", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "VALIDATION numbers" in text and "3 lines, 2 forms" in text
    assert "eval --model" in text and "--decoder beam" in text and "--part test" in text
    saved = json.loads(out.read_text())
    assert len(saved["grid"]) == 4 and len(saved["widths"]) == 2
    assert saved["reference"][0]["decoder"] == "greedy" and saved["reference"][0]["cer"] == 0.0
    assert saved["chosen"]["beam_width"] == 2          # every width ties at CER 0 -> the smallest
    assert saved["lexicon_sha256"] == load_lexicon(words).sha256


def test_decode_tune_spreads_work_over_processes_with_the_same_answer(tmp_path, capsys):
    model, folder, words = toy_setup(tmp_path)
    args = ["decode-tune", "--model", str(model), "--iamondb", str(folder), "--lexicon", str(words),
            "--alphas", "0.5", "--betas", "1", "--oov-penalties", "0", "--widths", "4"]
    assert main(args + ["--jobs", "1", "--out", str(tmp_path / "one.json")]) == 0
    assert main(args + ["--jobs", "2", "--out", str(tmp_path / "two.json")]) == 0
    one, two = (json.loads((tmp_path / n).read_text()) for n in ("one.json", "two.json"))
    for k in ("cer", "wer", "hit_rate"):
        assert one["grid"][0][k] == two["grid"][0][k]


def test_eval_with_the_beam_decoder(tmp_path, capsys):
    model, folder, words = toy_setup(tmp_path)
    out = tmp_path / "r.jsonl"
    assert main(["eval", "--model", str(model), "--iamondb", str(folder), "--splits", str(folder), "--part", "test",
                 "--decoder", "beam", "--lexicon", str(words), "--lm-weight", "0.5", "--word-bonus", "1",
                 "--beam-width", "4", "--jobs", "1", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "beam decoding (width 4" in text and "lm-weight 0.5" in text and "strict CER 0.0000" in text
    meta = json.loads(out.read_text().splitlines()[0])
    meta = meta.get("meta", meta)
    assert meta["decoder"]["alpha"] == 0.5 and meta["decoder"]["lexicon_sha256"] == load_lexicon(words).sha256


@pytest.mark.parametrize("extra,msg", [
    (["--lexicon", "W"], "need --decoder beam"),
    (["--decoder", "beam", "--lm-weight", "0.5"], "need --lexicon"),
])
def test_eval_refuses_beam_flags_that_would_be_ignored(tmp_path, capsys, extra, msg):
    model, folder, words = toy_setup(tmp_path)
    extra = [str(words) if x == "W" else x for x in extra]
    assert main(["eval", "--model", str(model), "--iamondb", str(folder), "--splits", str(folder),
                 "--jobs", "1"] + extra) == 2
    assert msg in capsys.readouterr().out


def test_eval_refuses_the_beam_decoder_on_a_baseline(tmp_path, capsys):
    _, folder, _ = toy_setup(tmp_path)
    assert main(["eval", "--baseline", "tesseract-line", "--iamondb", str(folder), "--splits", str(folder),
                 "--decoder", "beam"]) == 2
    assert "need --model" in capsys.readouterr().out


def test_greedy_is_still_the_default(tmp_path):
    model, _, _ = toy_setup(tmp_path)
    rec = OnnxCtcLine(model)
    assert rec.decoder is None and "greedy decoding" in rec.describe()
