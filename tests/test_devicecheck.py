"""device-check (v0.28.0): training works on the device, same numbers as the CPU packed reference, time
per step and per epoch. Runs on the CPU here (no mps in the cloud); the mps answer comes from the Mac."""
import pytest

torch = pytest.importorskip("torch")

from trilium_hwr import devicecheck, model as model_module  # noqa: E402
from trilium_hwr.__main__ import main  # noqa: E402

SMALL = ["--model-module", "trilium_hwr.model:build_small", "--batch-size", "8", "--steps", "1"]


def test_random_lines_say_their_lengths_are_assumed(capsys):
    assert main(["device-check", "--device", "cpu", *SMALL]) == 0
    out = capsys.readouterr().out
    assert "ASSUMED IAM-OnDB-like lengths" in out
    assert "same numbers as the CPU reference" in out and ": OK" in out
    assert "s per training step" in out and "device-check: OK" in out
    assert "estimate:" not in out          # no data, no epoch estimate


def test_with_data_it_estimates_an_epoch(tmp_path, capsys):
    assert main(["synth", "--out", str(tmp_path / "s"), "--writers", "6", "--lines-per-writer", "6", "--notes", "0"]) == 0
    capsys.readouterr()
    assert main(["device-check", "--device", "cpu", "--iamondb", str(tmp_path / "s"), *SMALL, "--with-packed"]) == 0
    out = capsys.readouterr().out
    assert "train part of" in out and "timed on the median and the largest batch" in out
    assert "estimate: ~" in out and "per epoch on cpu" in out
    assert "the v0.27.0 packed path on cpu" in out


def test_a_device_that_computes_other_numbers_is_refused(monkeypatch, capsys):
    real = model_module._bilstm_padded

    def off_by_a_bit(rnn, h, lengths):
        return real(rnn, h, lengths) * 1.05      # e.g. a broken kernel on the device
    monkeypatch.setattr(model_module, "_bilstm_padded", off_by_a_bit)
    assert main(["device-check", "--device", "cpu", *SMALL]) == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out and "--device cpu" in out


def test_an_op_missing_on_the_device_is_reported_not_raised(monkeypatch, capsys):
    def boom(*a, **k):
        raise NotImplementedError("The operator 'aten::something' is not currently implemented for the MPS device.")
    monkeypatch.setattr(devicecheck, "compare", boom)
    assert main(["device-check", "--device", "cpu", *SMALL]) == 1
    out = capsys.readouterr().out
    assert "FAILED on cpu: NotImplementedError" in out and "train on the CPU instead" in out


def test_compare_reports_exact_agreement_for_the_same_device():
    torch.manual_seed(0)
    m = model_module.build_small(20)
    lines = devicecheck.random_batches(20, 4, 1)[0]
    c = devicecheck.compare(torch, m, lines, "cpu")
    assert c["ok"] and c["loss_rel"] < 1e-5 and c["grad_rel"] < 1e-3
    assert m.rnn_impl == "padded"                # the caller's model is untouched


def test_auto_picks_mps_only_when_available():
    want = "mps" if torch.backends.mps.is_available() else "cpu"
    assert devicecheck.resolve_device(torch, "auto") == want
    assert devicecheck.resolve_device(torch, "cpu") == "cpu"


def test_no_torch_model_module_is_a_clean_refusal(capsys):
    assert main(["device-check", "--device", "cpu", "--model-module", "nope"]) == 2
    assert "cannot start" in capsys.readouterr().out
