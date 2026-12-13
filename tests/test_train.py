"""Training loop and ONNX export with a toy model (one linear layer: a pen lift -> 'a') on
hand-made lines. Checks the plumbing — batches, loss going down, checkpoints, early stopping,
the exported file meeting the contract — never accuracy."""
import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from trilium_hwr import score  # noqa: E402
from trilium_hwr.charset import Charset  # noqa: E402
from trilium_hwr.dataset import make_examples  # noqa: E402
from trilium_hwr.ink import Stroke  # noqa: E402
from trilium_hwr.onnx_model import OnnxCtcLine  # noqa: E402
from trilium_hwr.train import TrainConfig, export_onnx, fit, load_factory  # noqa: E402


class Toy(torch.nn.Module):
    def __init__(self, num_classes, num_features=3, bad_classes=False):
        super().__init__()
        self.lin = torch.nn.Linear(num_features, num_classes + (1 if bad_classes else 0))

    def forward(self, x, x_len):
        return torch.log_softmax(self.lin(x), dim=-1), x_len


def build(num_classes, num_features=3):
    return Toy(num_classes, num_features)


def bars(n, x0=0.0):
    """n vertical bars, one line: n - 1 pen lifts."""
    return [Stroke(points=[(x0 + 5.0 * i, 0.0, 0.5), (x0 + 5.0 * i, 10.0, 0.5)], width=1.0) for i in range(n)]


def lines(count, offset=0):
    out = []
    for k in range(count):
        n = 2 + (k + offset) % 3  # 2..4 bars -> "a".."aaa"
        out.append((f"l{k + offset}", "a" * (n - 1), bars(n, x0=k)))
    return out


@pytest.fixture
def data():
    cs = Charset("a")
    train, _ = make_examples(lines(24), cs)
    val, _ = make_examples(lines(6, offset=100), cs)
    return cs, train, val


def test_fit_lowers_the_loss_and_writes_its_files(tmp_path, data):
    cs, train, val = data
    model = build(cs.num_classes)
    msgs = []
    history = fit(model, train, val, cs, tmp_path, TrainConfig(epochs=8, batch_size=8, lr=0.05, patience=8), log=msgs.append)
    assert len(history) == 8
    assert history[-1].train_loss < history[0].train_loss
    assert history[0].selected_by == ("val_cer" if history[0].val_cer is not None else "val_loss")
    assert (tmp_path / "best.pt").exists() and (tmp_path / "model.charset.json").exists()
    rows = [json.loads(l) for l in (tmp_path / "train-log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == list(range(1, 9)) and sum(r["best"] for r in rows) >= 1
    assert msgs[0].startswith("training on 24 lines, validating on 6")


def test_early_stopping_and_best_weights_restored(tmp_path, data):
    cs, train, val = data
    model = build(cs.num_classes)
    history = fit(model, train, val, cs, tmp_path, TrainConfig(epochs=20, batch_size=8, lr=0.0, patience=2), log=lambda m: None)
    assert len(history) == 3  # epoch 1 is best; 2 and 3 do not improve with lr = 0
    best = torch.load(tmp_path / "best.pt")
    assert all(torch.equal(best[k], v) for k, v in model.state_dict().items())


def test_train_and_val_loss_are_on_the_same_scale(tmp_path, data):
    # v0.6.0: val loss used to be summed per line while train loss is per character, so the two
    # log columns could not be compared. Same data, no learning: they must agree.
    cs, train, _ = data
    history = fit(build(cs.num_classes), train, train, cs, tmp_path, TrainConfig(epochs=1, batch_size=8, lr=0.0), log=lambda m: None)
    assert history[0].val_loss == pytest.approx(history[0].train_loss, rel=1e-4)


def test_best_epoch_by_cer_once_the_scorer_exists(tmp_path, data, monkeypatch):
    monkeypatch.setattr(score, "normalise", lambda t: t)
    monkeypatch.setattr(score, "cer", lambda r, h: 0.0)
    monkeypatch.setattr(score, "corpus_cer", lambda pairs: 0.5)  # stand-in: wiring, not maths
    cs, train, val = data
    history = fit(build(cs.num_classes), train, val, cs, tmp_path, TrainConfig(epochs=3, batch_size=8, patience=1), log=lambda m: None)
    assert [h.selected_by for h in history] == ["val_cer", "val_cer"] and history[0].val_cer == 0.5


def test_model_breaking_the_contract_is_caught(tmp_path, data):
    cs, train, val = data
    with pytest.raises(ValueError, match="expected \\(B, T', 2\\)"):
        fit(Toy(cs.num_classes, bad_classes=True), train, val, cs, tmp_path, TrainConfig(epochs=1), log=lambda m: None)
    with pytest.raises(ValueError, match="need training"):
        fit(build(cs.num_classes), [], val, cs, tmp_path)


def test_export_meets_the_contract_and_matches_torch(tmp_path, data):
    cs, train, val = data
    model = build(cs.num_classes)
    fit(model, train, val, cs, tmp_path, TrainConfig(epochs=15, batch_size=8, lr=0.05, patience=15), log=lambda m: None)
    path = export_onnx(model, cs, tmp_path / "toy.onnx")
    rec = OnnxCtcLine(path)
    for e, (_, _, strokes) in zip(val, lines(6, offset=100)):
        with torch.no_grad():
            lp, n = model(torch.from_numpy(e.x)[None], torch.tensor([len(e.x)]))
        assert rec.recognise_line(strokes) == cs.decode_greedy(lp.argmax(-1)[0, : int(n[0])].tolist())


def _zigzag_xml(teeth):
    pts = "".join(f'<Point x="{10 * i}" y="{0 if i % 2 else 100}" time="0"/>' for i in range(2 * teeth))
    return (f'<WhiteboardCaptureSession><StrokeSet><Stroke>{pts}</Stroke>'
            f'<Stroke><Point x="0" y="150" time="0"/><Point x="300" y="150" time="0"/></Stroke></StrokeSet></WhiteboardCaptureSession>')


def test_cli_train_end_to_end_on_a_hand_made_database(tmp_path, capsys):
    from trilium_hwr.__main__ import main
    d = tmp_path / "lineStrokes-all" / "lineStrokes" / "a01" / "a01-000"
    d.mkdir(parents=True)
    for n in (1, 2):
        (d / f"a01-000u-0{n}.xml").write_text(_zigzag_xml(20 + n))
    a = tmp_path / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True)
    (a / "a01-000u.txt").write_text("CSR:\n\nab ba\nba ab\n")
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-02\n")
    out = tmp_path / "run"
    args = ["train", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--model-module", "test_train:build",
            "--out", str(out), "--epochs", "2", "--batch-size", "1"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "train lines: 1 (skipped 0)  val1 lines: 1 (skipped 0)  alphabet: 3 + blank" in text
    assert "best epoch" in text and (out / "model.onnx").exists() and (out / "model.charset.json").exists()
    assert main(args[:-4] + ["--model-module", "nope"]) == 2
    (tmp_path / "trainset.txt").write_text("a01-000u-09\n")
    assert main(args) == 2
    assert "no usable lines" in capsys.readouterr().out


def test_load_factory():
    assert load_factory("test_train:build") is build
    with pytest.raises(ValueError):
        load_factory("no_colon")


class StridedLstm(torch.nn.Module):
    """A test-only stand-in with the shapes a real recogniser is likely to have (a recurrent layer
    and a frame stride of 2), to check the export, not to propose a design (pairing item 2)."""
    frame_stride = 2

    def __init__(self, num_classes, num_features=3):
        super().__init__()
        self.rnn = torch.nn.LSTM(num_features, 8, batch_first=True, bidirectional=True)
        self.out = torch.nn.Linear(16, num_classes)

    def forward(self, x, x_len):
        h, _ = self.rnn(x)
        return torch.log_softmax(self.out(h[:, ::2]), dim=-1), (x_len + 1) // 2


def test_export_uses_the_torch_export_exporter_and_keeps_length_dynamic(tmp_path):
    # v0.9.0: torch.export-based exporter (the TorchScript one is deprecated). A recurrent model
    # with a frame stride must export with T dynamic and match PyTorch at very different lengths.
    import warnings

    import numpy as np
    import onnx
    cs = Charset("ab")
    model = StridedLstm(cs.num_classes).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)  # no legacy-exporter warning
        warnings.filterwarnings("ignore", message=".*_check_is_size.*")
        path = export_onnx(model, cs, tmp_path / "lstm.onnx")
    graph = onnx.load(str(path)).graph
    assert [d.dim_param or d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] == [1, "T", 3]
    assert not list(tmp_path.glob("*.data"))  # one self-contained file: bench measures its size
    rec = OnnxCtcLine(path)
    for t in (5, 333):
        x = np.random.default_rng(t).normal(size=(t, 3)).astype(np.float32)
        with torch.no_grad():
            want = model(torch.from_numpy(x)[None], torch.tensor([t]))[0][0].numpy()
        got = rec.scores(x)
        assert got.shape == (math.ceil(t / 2), cs.num_classes)
        assert np.allclose(got, want, atol=1e-5)
    with pytest.raises(ValueError, match="opset 18"):
        export_onnx(model, cs, tmp_path / "old.onnx", opset=17)


# --- augmentation (v0.10.0; off by default, its use is pairing item 2) -------------------------

def test_augmentation_changes_training_batches_only(tmp_path, data, monkeypatch):
    from trilium_hwr import train as train_mod
    from trilium_hwr.augment import AugmentConfig
    cs, train, val = data
    torch.manual_seed(0)
    plain = build(cs.num_classes)
    torch.manual_seed(0)
    augmented = build(cs.num_classes)
    seen = []
    real = train_mod.augment_batch

    def spy(x, x_len, cfg, rng):
        seen.append(x.shape[0])
        return real(x, x_len, cfg, rng)
    monkeypatch.setattr(train_mod, "augment_batch", spy)
    msgs_a, msgs_b = [], []
    a = fit(plain, train, val, cs, tmp_path / "a", TrainConfig(epochs=1, batch_size=8, lr=0.0), log=msgs_a.append)
    assert seen == [] and "augmentation: off" in msgs_a
    b = fit(augmented, train, val, cs, tmp_path / "b",
            TrainConfig(epochs=1, batch_size=8, lr=0.0, augment=AugmentConfig(slant=0.4, stretch=0.3, rotate=0.2)),
            log=msgs_b.append)
    assert sum(seen) == len(train)  # every training line, once per epoch; never a validation line
    assert b[0].train_loss != pytest.approx(a[0].train_loss, rel=1e-6)  # the training lines changed
    assert b[0].val_loss == pytest.approx(a[0].val_loss, rel=1e-6)  # validation did not
    assert any(m.startswith("augmentation: on, training batches only (slant +/-0.4") for m in msgs_b)
    assert json.loads((tmp_path / "b" / "config.json").read_text())["augment"]["slant"] == 0.4


def test_cli_train_augment_flag(tmp_path, capsys):
    from trilium_hwr.__main__ import main
    d = tmp_path / "lineStrokes-all" / "lineStrokes" / "a01" / "a01-000"
    d.mkdir(parents=True)
    for n in (1, 2):
        (d / f"a01-000u-0{n}.xml").write_text(_zigzag_xml(20 + n))
    a = tmp_path / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True)
    (a / "a01-000u.txt").write_text("CSR:\n\nab ba\nba ab\n")
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-02\n")
    args = ["train", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--model-module", "test_train:build",
            "--epochs", "1", "--batch-size", "1"]
    assert main(args + ["--out", str(tmp_path / "off")]) == 0
    assert "augmentation: off" in capsys.readouterr().out
    assert main(args + ["--out", str(tmp_path / "on"), "--augment", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "augmentation: on, training batches only (slant +/-0.2, stretch +/-0.15, rotate +/-0.05 rad, jitter 0.0, seed 3)" in out


def test_cli_train_range_flags_reach_the_config(tmp_path, capsys):
    # v0.12.0: ranges picked with features-check --augment-preview go straight into train.
    from trilium_hwr.__main__ import main
    d = tmp_path / "lineStrokes-all" / "lineStrokes" / "a01" / "a01-000"
    d.mkdir(parents=True)
    for n in (1, 2):
        (d / f"a01-000u-0{n}.xml").write_text(_zigzag_xml(20 + n))
    a = tmp_path / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True)
    (a / "a01-000u.txt").write_text("CSR:\n\nab ba\nba ab\n")
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-02\n")
    out = tmp_path / "run"
    assert main(["train", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--model-module", "test_train:build",
                 "--epochs", "1", "--batch-size", "1", "--out", str(out), "--augment", "--seed", "2",
                 "--aug-slant", "0.3", "--aug-stretch", "0.1", "--aug-jitter", "0.01"]) == 0
    text = capsys.readouterr().out
    assert "augmentation: on, training batches only (slant +/-0.3, stretch +/-0.1, rotate +/-0.05 rad, jitter 0.01, seed 2)" in text
    saved = json.loads((out / "config.json").read_text())["augment"]
    assert saved == {"slant": 0.3, "stretch": 0.1, "rotate": 0.05, "jitter": 0.01, "seed": 2}


def test_lr_and_patience_defaults_are_the_same_in_the_cli_and_train_config():
    # v0.18.0: 3e-3 (left the CTC all-blank plateau sooner on the synthetic check; eval.md).
    # The CLI and TrainConfig must not drift apart, or `train` and `fit` would train differently.
    from trilium_hwr.__main__ import build_parser
    args = build_parser().parse_args(["train", "--iamondb", "x", "--splits", "x"])
    assert args.lr == TrainConfig().lr == 3e-3
    assert TrainConfig().clip == 5.0
    # v0.18.0: patience 10 (was 5). On the synthetic check val CER stayed flat for 3 epochs in a row
    # on the CTC plateau before the model started reading; 5 left too little room on real data.
    assert args.patience == TrainConfig().patience == 10


def test_warm_start_copies_weights_and_remaps_output_rows_by_character():
    from trilium_hwr.model import build_small
    from trilium_hwr.train import warm_start
    old, new = Charset("abc"), Charset("cbxa")          # reordered, one new ('x'), none dropped
    src, dst = build_small(old.num_classes), build_small(new.num_classes)
    ws = warm_start(dst, src.state_dict(), old, new)
    s, d = src.state_dict(), dst.state_dict()
    assert (ws.remapped, ws.carried_chars, ws.new_chars) == (2, 3, "x")   # out.weight + out.bias
    assert ws.copied == len(d) - 2
    assert torch.equal(d["rnn.weight_ih_l0"], s["rnn.weight_ih_l0"])
    for name in ("out.weight", "out.bias"):
        assert torch.equal(d[name][0], s[name][0])                        # blank -> blank
        for c in "abc":
            assert torch.equal(d[name][new.encode(c)[0]], s[name][old.encode(c)[0]])


def test_warm_start_same_alphabet_is_a_plain_copy_and_other_architectures_are_refused():
    from trilium_hwr.model import build, build_small
    from trilium_hwr.train import warm_start
    cs = Charset("ab")
    src, dst = build_small(cs.num_classes), build_small(cs.num_classes)
    ws = warm_start(dst, src.state_dict(), cs, cs)
    assert (ws.remapped, ws.new_chars) == (0, "")
    assert all(torch.equal(v, src.state_dict()[k]) for k, v in dst.state_dict().items())
    with pytest.raises(ValueError, match="does not match"):
        warm_start(build(cs.num_classes), src.state_dict(), cs, cs)


def test_cli_train_init_from_an_earlier_run(tmp_path, capsys):
    from trilium_hwr.__main__ import main
    d = tmp_path / "lineStrokes-all" / "lineStrokes" / "a01" / "a01-000"
    d.mkdir(parents=True)
    for n in (1, 2):
        (d / f"a01-000u-0{n}.xml").write_text(_zigzag_xml(20 + n))
    a = tmp_path / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True)
    (a / "a01-000u.txt").write_text("CSR:\n\nab ba\nba ab\n")
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-02\n")
    base = ["train", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--model-module", "test_train:build",
            "--epochs", "1", "--batch-size", "1"]
    assert main(base + ["--out", str(tmp_path / "first")]) == 0
    capsys.readouterr()
    assert main(base + ["--out", str(tmp_path / "second"), "--init", str(tmp_path / "first")]) == 0
    assert "2 tensors copied, 0 output tensors remapped by character; 3 of 3 characters known to the checkpoint" \
        in capsys.readouterr().out
    first = json.loads((tmp_path / "first" / "config.json").read_text())
    second = json.loads((tmp_path / "second" / "config.json").read_text())
    assert first["model_module"] == second["model_module"] == "test_train:build"  # v0.20.0: doctor --init reads it
    assert first["init"] is None and second["init"] == str(tmp_path / "first") and second["version"]
    assert main(base + ["--out", str(tmp_path / "third"), "--init", str(tmp_path / "nowhere")]) == 2
    assert "--init" in capsys.readouterr().out


# --- v0.27.0: resume training from last.pt after a stop -----------------------------------------

class ToyDrop(torch.nn.Module):
    """Toy with dropout, so the random state matters: a resume that lost it would train differently."""
    def __init__(self, num_classes, num_features=3):
        super().__init__()
        self.drop = torch.nn.Dropout(0.3)
        self.lin = torch.nn.Linear(num_features, num_classes)

    def forward(self, x, x_len):
        return torch.log_softmax(self.lin(self.drop(x)), dim=-1), x_len


class Crash(Exception):
    pass


def crash_after(epoch):
    def log(msg):
        if msg.startswith(f"epoch {epoch}:"):
            raise Crash(msg)
    return log


def _no_seconds(history):
    return [{k: v for k, v in vars(h).items() if k != "seconds"} for h in history]


def test_resume_after_a_crash_gives_the_same_weights_as_an_uninterrupted_run(tmp_path, data):
    from trilium_hwr.augment import AugmentConfig
    cs, train, val = data
    cfg = TrainConfig(epochs=5, batch_size=8, lr=0.05, patience=10, augment=AugmentConfig(slant=0.3, jitter=0.01))
    torch.manual_seed(1)
    straight = ToyDrop(cs.num_classes)
    full = fit(straight, train, val, cs, tmp_path / "a", cfg, log=lambda m: None)

    torch.manual_seed(1)
    with pytest.raises(Crash):
        fit(ToyDrop(cs.num_classes), train, val, cs, tmp_path / "b", cfg, log=crash_after(2))
    assert (tmp_path / "b" / "last.pt").exists() and not (tmp_path / "b" / "last.pt.tmp").exists()
    msgs = []
    torch.manual_seed(99)  # a fresh process: other initial weights, other random state
    resumed_model = ToyDrop(cs.num_classes)
    resumed = fit(resumed_model, train, val, cs, tmp_path / "b", cfg, log=msgs.append, resume=True)
    assert any(m.startswith("resuming from") and "epochs 1-2 kept" in m and "continuing at epoch 3" in m for m in msgs)
    assert not any(m.startswith(("epoch 1:", "epoch 2:")) for m in msgs)  # finished epochs are not trained again
    assert _no_seconds(resumed) == _no_seconds(full)
    for k, v in straight.state_dict().items():
        assert torch.equal(resumed_model.state_dict()[k], v), k
    rows = [json.loads(l) for l in (tmp_path / "b" / "train-log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4, 5]
    assert torch.equal(torch.load(tmp_path / "b" / "best.pt")["lin.weight"], torch.load(tmp_path / "a" / "best.pt")["lin.weight"])


def test_resume_refuses_a_checkpoint_from_another_run(tmp_path, data):
    cs, train, val = data
    cfg = TrainConfig(epochs=2, batch_size=8, lr=0.05)
    fit(build(cs.num_classes), train, val, cs, tmp_path, cfg, log=lambda m: None, meta={"model_module": "m:a", "version": "1"})
    with pytest.raises(ValueError, match="cannot resume .*lr was 0.05, now 0.01"):
        fit(build(cs.num_classes), train, val, cs, tmp_path, TrainConfig(epochs=4, batch_size=8, lr=0.01),
            log=lambda m: None, meta={"model_module": "m:a"}, resume=True)
    with pytest.raises(ValueError, match="cannot resume .*val was"):
        fit(build(cs.num_classes), train, val[:3], cs, tmp_path, cfg, log=lambda m: None,
            meta={"model_module": "m:a"}, resume=True)
    with pytest.raises(ValueError, match="cannot resume .*model_module was 'm:a', now 'm:b'"):
        fit(build(cs.num_classes), train, val, cs, tmp_path, cfg, log=lambda m: None,
            meta={"model_module": "m:b"}, resume=True)
    # more epochs and another version are the same run: allowed
    msgs = []
    h = fit(build(cs.num_classes), train, val, cs, tmp_path, TrainConfig(epochs=3, batch_size=8, lr=0.05),
            log=msgs.append, meta={"model_module": "m:a", "version": "2"}, resume=True)
    assert [r.epoch for r in h] == [1, 2, 3] and any("continuing at epoch 3" in m for m in msgs)


def test_resume_without_a_checkpoint_starts_from_epoch_1_and_says_so(tmp_path, data):
    cs, train, val = data
    msgs = []
    h = fit(build(cs.num_classes), train, val, cs, tmp_path / "new", TrainConfig(epochs=2, batch_size=8),
            log=msgs.append, resume=True)
    assert [r.epoch for r in h] == [1, 2] and any(m.startswith("nothing to resume in") for m in msgs)


def test_resume_after_early_stopping_trains_nothing_more(tmp_path, data):
    cs, train, val = data
    cfg = TrainConfig(epochs=20, batch_size=8, lr=0.0, patience=2)
    first = fit(build(cs.num_classes), train, val, cs, tmp_path, cfg, log=lambda m: None)
    msgs = []
    again = fit(build(cs.num_classes), train, val, cs, tmp_path, cfg, log=msgs.append, resume=True)
    assert len(first) == len(again) == 3
    assert any("already stopped early" in m for m in msgs) and not any(m.startswith("epoch ") for m in msgs)


def test_resume_drops_a_log_row_written_after_the_last_checkpoint(tmp_path, data):
    cs, train, val = data
    cfg = TrainConfig(epochs=3, batch_size=8, lr=0.05)
    with pytest.raises(Crash):
        fit(build(cs.num_classes), train, val, cs, tmp_path, cfg, log=crash_after(1))
    log = tmp_path / "train-log.jsonl"
    log.write_text(log.read_text() + json.dumps({"epoch": 2, "stray": True}) + "\n")  # a crash between the two writes
    fit(build(cs.num_classes), train, val, cs, tmp_path, cfg, log=lambda m: None, resume=True)
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3] and not any("stray" in r for r in rows)


def test_cli_train_resume(tmp_path, capsys):
    from trilium_hwr.__main__ import main
    d = tmp_path / "lineStrokes-all" / "lineStrokes" / "a01" / "a01-000"
    d.mkdir(parents=True)
    for n in (1, 2):
        (d / f"a01-000u-0{n}.xml").write_text(_zigzag_xml(20 + n))
    a = tmp_path / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True)
    (a / "a01-000u.txt").write_text("CSR:\n\nab ba\nba ab\n")
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-02\n")
    out = tmp_path / "run"
    base = ["train", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--model-module", "test_train:build",
            "--out", str(out), "--batch-size", "1"]
    assert main(base + ["--epochs", "1"]) == 0
    capsys.readouterr()
    assert main(base + ["--epochs", "2", "--resume"]) == 0
    text = capsys.readouterr().out
    assert "continuing at epoch 2" in text and "epoch 1:" not in text and "epoch 2:" in text
    assert (out / "model.onnx").exists()
    assert main(base + ["--epochs", "3", "--resume", "--lr", "0.1"]) == 2
    assert "cannot resume" in capsys.readouterr().out


def test_cli_train_seed_fixes_the_initial_weights(tmp_path, capsys):
    # v0.27.0: the model was built before fit() seeded PyTorch, so two runs with the same --seed differed
    from trilium_hwr.__main__ import main
    d = tmp_path / "lineStrokes-all" / "lineStrokes" / "a01" / "a01-000"
    d.mkdir(parents=True)
    for n in (1, 2):
        (d / f"a01-000u-0{n}.xml").write_text(_zigzag_xml(20 + n))
    a = tmp_path / "ascii-all" / "ascii" / "a01" / "a01-000"
    a.mkdir(parents=True)
    (a / "a01-000u.txt").write_text("CSR:\n\nab ba\nba ab\n")
    (tmp_path / "trainset.txt").write_text("a01-000u-01\n")
    (tmp_path / "testset_v.txt").write_text("a01-000u-02\n")
    base = ["train", "--iamondb", str(tmp_path), "--splits", str(tmp_path), "--model-module", "test_train:build",
            "--epochs", "1", "--batch-size", "1", "--lr", "0"]
    torch.manual_seed(1)
    assert main(base + ["--out", str(tmp_path / "x")]) == 0
    torch.manual_seed(2)  # whatever state the process is in
    assert main(base + ["--out", str(tmp_path / "y")]) == 0
    assert main(base + ["--out", str(tmp_path / "z"), "--seed", "5"]) == 0
    x, y, z = (torch.load(tmp_path / n / "best.pt") for n in "xyz")
    assert torch.equal(x["lin.weight"], y["lin.weight"]) and not torch.equal(x["lin.weight"], z["lin.weight"])
