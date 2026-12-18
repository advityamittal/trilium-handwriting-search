"""`run` (v0.26.0; train resume v0.27.0): the Mac session as one command. Plumbing tests on a fake runner, plus one real run
end to end on a tiny synthetic set (a pipeline check, never a result)."""
import json
import shutil
from argparse import Namespace
from pathlib import Path

import pytest

from trilium_hwr import evaluate, macrun
from trilium_hwr.__main__ import main
from trilium_hwr.evaluate import Result

ALL = macrun.Have(torch=True, xhtr=True, node=True, js_modules=True, device="mps")
BARE = macrun.Have(torch=True, xhtr=False, node=False, js_modules=False, device="cpu")


def args(tmp_path, **kw):
    data = tmp_path / "iamondb"
    data.mkdir(exist_ok=True)
    base = dict(iamondb=str(data), splits=None, out=str(tmp_path / "run"), device="auto", epochs=50,
                model_module="trilium_hwr.model:build", jobs=4, brush=None, pretrain=False, stride4=False, resume=False,
                dry_run=False)
    base.update(kw)
    return Namespace(**base)


def names(steps):
    return [s.name for s in steps]


def test_plan_follows_ship_order_and_skips_what_is_not_installed(tmp_path):
    steps = macrun.plan(args(tmp_path), BARE)
    assert names(steps) == ["doctor", "iamondb-check", "features-check", "device-check", "eval-tesseract-line", "eval-tesseract-page",
                            "xhtr-exact-20", "xhtr-20", "xhtr-parity", "eval-xhtr", "train", "eval-model", "compare-model-tesseract", "bench",
                            "eval-model-int8", "js-fixture", "ort-check", "bundle-check"]
    by = {s.name: s for s in steps}
    assert all("xournalpp_htr not installed" in by[n].skip for n in ("xhtr-exact-20", "xhtr-20", "xhtr-parity", "eval-xhtr"))
    assert "node not found" in by["js-fixture"].skip
    assert all(not s.skip for s in steps if s.required)  # nothing required is ever skipped
    train = by["train"].argv
    assert train[train.index("--device") + 1] == "cpu" and "--init" not in train
    dc = by["device-check"].argv   # v0.28.0: same device and model as train, real data, required
    assert dc[dc.index("--device") + 1] == "cpu" and dc[dc.index("--model-module") + 1] == args(tmp_path).model_module
    assert dc[dc.index("--iamondb") + 1] == train[train.index("--iamondb") + 1] and by["device-check"].required
    assert train[train.index("--out") + 1] == str(tmp_path / "run" / "models" / "run1")
    assert by["eval-model-int8"].argv[by["eval-model-int8"].argv.index("--model") + 1].endswith("model.int8.onnx")
    for s in steps:  # every eval writes into the run folder, with the official lists
        if s.results:
            assert s.results.parent == tmp_path / "run" / "results"
            assert "--splits" in s.argv or "--brush" in s.argv


def test_plan_with_pretrain_and_brush(tmp_path):
    (tmp_path / "iamondb" / "original-xml-part").mkdir(parents=True)
    steps = macrun.plan(args(tmp_path, pretrain=True, brush="/data/brush"), ALL)
    n = names(steps)
    assert n.index("synth") < n.index("train-synth") < n.index("doctor-init") < n.index("train")
    by = {s.name: s for s in steps}
    synth_model = str(tmp_path / "run" / "models" / "synth")
    assert by["train"].argv[by["train"].argv.index("--init") + 1] == synth_model
    assert synth_model in by["doctor-init"].argv
    assert "--writers" in by["iamondb-check"].argv  # writer-independence check when the XML folder is there
    assert n[-3:] == ["brush-check", "eval-model-brush", "eval-tesseract-brush"]
    assert not any(by[x].required for x in n[-3:])
    assert by["ort-check"].cwd == macrun.JS_DIR and not by["ort-check"].skip


def test_missing_torch_blocks_train_with_the_install_line(tmp_path):
    no_torch = macrun.Have(torch=False, xhtr=False, node=False, js_modules=False, device="cpu")
    by = {s.name: s for s in macrun.plan(args(tmp_path), no_torch)}
    assert by["train"].blocked == "PyTorch is not installed: pip install -r requirements-train.txt"
    assert by["device-check"].blocked == by["train"].blocked


class FakeRunner:
    """Prints a line per command; fails the steps named in `fail`."""
    def __init__(self, fail=()):
        self.fail, self.ran = set(fail), []

    def __call__(self, step, log):
        self.ran.append(step.name)
        log.write(f"{step.name} printed this\n")
        return 1 if step.name in self.fail else 0


def run_cmd(a, runner, have=BARE):
    return macrun.cmd_run(a, have=have, runner=runner)


def test_required_failure_stops_and_resume_picks_up_after_it(tmp_path, capsys):
    a = args(tmp_path)
    first = FakeRunner(fail={"eval-tesseract-page"})
    assert run_cmd(a, first) == 1
    assert first.ran == ["doctor", "iamondb-check", "features-check", "device-check", "eval-tesseract-line", "eval-tesseract-page"]
    out = Path(a.out)
    state = json.loads((out / "state.json").read_text())
    assert state["steps"]["eval-tesseract-page"]["status"] == "failed" and "stopped" in state
    summary = (out / "SUMMARY.txt").read_text()
    assert "STOPPED at eval-tesseract-page" in summary and "train                  not reached" in summary
    assert "eval-tesseract-page printed this" in summary
    assert "--resume" in capsys.readouterr().out

    assert run_cmd(a, FakeRunner()) == 2  # same folder without --resume: refused, never mixed
    a.resume = True
    second = FakeRunner()
    assert run_cmd(a, second) == 0
    assert second.ran[0] == "eval-tesseract-page" and "doctor" not in second.ran
    state = json.loads((out / "state.json").read_text())
    assert state["steps"]["xhtr-20"]["status"] == "skipped" and "finished" in state


def test_optional_failure_does_not_stop_and_dependents_skip(tmp_path):
    a = args(tmp_path)
    runner = FakeRunner(fail={"js-fixture"})
    assert run_cmd(a, runner, have=ALL) == 0
    assert "ort-check" not in runner.ran and "bundle-check" not in runner.ran
    st = json.loads((Path(a.out) / "state.json").read_text())["steps"]
    assert st["js-fixture"]["status"] == "failed"
    assert st["ort-check"] == {"status": "skipped", "why": "needs js-fixture to finish OK first"}
    assert st["xhtr-parity"]["status"] == "failed"  # the fake runner wrote no hypotheses files


def test_resume_refuses_other_data_or_model(tmp_path, capsys):
    a = args(tmp_path)
    run_cmd(a, FakeRunner(fail={"doctor"}))
    a.resume, a.model_module = True, "trilium_hwr.model:build_small"
    assert run_cmd(a, FakeRunner()) == 2
    assert "model_module was" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path):
    a = args(tmp_path, dry_run=True)
    assert run_cmd(a, FakeRunner()) == 0
    assert not Path(a.out).exists()


def test_no_data_folder(tmp_path):
    a = args(tmp_path)
    a.iamondb = str(tmp_path / "nowhere")
    assert run_cmd(a, FakeRunner()) == 2


def write(path, hyps):
    evaluate.write_results(path, {"data": {"set": "iamondb", "part": "test"}, "unit": "line"},
                           [Result(i, "f", "ref text", h, 0.1, None) for i, h in hyps])


def test_parity(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(a, [("l1", "hello"), ("l2", "world")])
    write(b, [("l1", "hello"), ("l2", "world")])
    code, text = macrun.parity(a, b)
    assert code == 0 and "2/2 lines give the same hypothesis" in text
    write(b, [("l1", "hello"), ("l2", "word")])
    code, text = macrun.parity(a, b)
    assert code == 1 and "1/2" in text and "differs l2" in text


def test_glance_reads_back_saved_hypotheses(tmp_path):
    p = tmp_path / "r.jsonl"
    write(p, [("l1", "ref text"), ("l2", "ref tex")])
    step = macrun.Step("eval-x", ["x"], results=p)
    rows = macrun.glance([step], {"eval-x": {"status": "ok"}})
    assert len(rows) == 1 and "iamondb test" in rows[0] and "lines     2" in rows[0]
    if evaluate.scorer_ready():
        assert "CER 0.0625" in rows[0]  # 1 deleted character of 16
    assert macrun.glance([step], {"eval-x": {"status": "failed"}}) == []


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs tesseract")
def test_real_run_end_to_end_on_tiny_synthetic_set(tmp_path, monkeypatch):
    monkeypatch.setattr(macrun, "XHTR_VENV", tmp_path / "no-venv-xhtr")   # v0.30.0: never a dev's own .venv-xhtr
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    pytest.importorskip("HersheyFonts")
    synth = tmp_path / "synth"
    assert main(["synth", "--out", str(synth), "--writers", "4", "--lines-per-writer", "4", "--notes", "0"]) == 0
    out = tmp_path / "run"
    code = main(["run", "--iamondb", str(synth), "--out", str(out), "--model-module", "trilium_hwr.model:build_small",
                 "--epochs", "1", "--jobs", "1"])
    summary = (out / "SUMMARY.txt").read_text()
    assert code == 0, summary
    assert "SYNTHETIC DATA" in summary and "results at a glance" in summary
    for row in ("eval-tesseract-line", "eval-tesseract-page", "eval-model ", "eval-model-int8"):
        assert any(l.startswith(f"  {row}") for l in summary.split("== end ==")[0].split("\n")), row
    assert (out / "models" / "run1" / "model.int8.onnx").exists()
    assert "_check_is_size" not in summary  # PyTorch's export noise stays in the log


class ArgvRunner(FakeRunner):
    def __init__(self, fail=()):
        super().__init__(fail)
        self.argv = {}

    def __call__(self, step, log):
        self.argv[step.name] = list(step.argv)
        return super().__call__(step, log)


def test_auto_device_is_the_cpu_on_macos_below_15(monkeypatch):
    """v0.46.2: on macOS 14.6 `run` picked mps (reported available), and device-check stopped on the crash."""
    torch = pytest.importorskip("torch")
    import platform
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: ("14.6", ("", "", ""), "arm64"))
    assert macrun.Have.detect("auto").device == "cpu"
    monkeypatch.setattr(platform, "mac_ver", lambda: ("15.2", ("", "", ""), "arm64"))
    assert macrun.Have.detect("auto").device == "mps"
    assert macrun.Have.detect("cpu").device == "cpu"


def test_resume_passes_train_resume_so_training_continues_from_its_last_epoch(tmp_path, capsys):
    # v0.27.0: a stop inside train used to restart training from epoch 1
    a = args(tmp_path, pretrain=True)
    first = ArgvRunner(fail={"train"})
    assert run_cmd(a, first, have=ALL) == 1
    assert "--resume" not in first.argv["train"] and "--resume" not in first.argv["train-synth"]
    a.resume = True
    second = ArgvRunner()
    assert run_cmd(a, second, have=ALL) == 0
    assert second.ran[0] == "train" and second.argv["train"][-1] == "--resume"
    assert "train-synth" not in second.ran  # finished OK before: not run again
    assert "--resume" not in second.argv["eval-model"]


def test_train_summary_keeps_resume_and_early_stop_lines():
    for line in ("resuming from runs/mac1/models/run1/last.pt: epochs 1-7 kept", "stopped early: no better val_cer",
                 "cannot resume from x", "nothing to resume in x"):
        assert line.startswith(macrun.TRAIN_LINES)


def test_resumed_train_appends_to_its_log_so_summary_keeps_the_earlier_epochs(tmp_path):
    a = args(tmp_path)

    class EpochRunner(ArgvRunner):
        def __call__(self, step, log):
            if step.name == "train":
                log.write("epoch 3: resumed\n" if "--resume" in step.argv else "epoch 1: first\n")
            return super().__call__(step, log)
    assert run_cmd(a, EpochRunner(fail={"train"})) == 1
    a.resume = True
    assert run_cmd(a, EpochRunner()) == 0
    log = (Path(a.out) / "logs" / "11-train.log").read_text()
    assert log.index("epoch 1: first") < log.index("# --- resumed") < log.index("epoch 3: resumed")
    summary = (Path(a.out) / "SUMMARY.txt").read_text()
    assert "epoch 1: first" in summary and "epoch 3: resumed" in summary


def test_stride4_trains_the_stride4_recogniser_last_with_trains_settings(tmp_path):
    # v0.29.0: stride 2 vs 4 is chosen on val1 at the Mac; --stride4 adds one optional training, last
    steps = macrun.plan(args(tmp_path, stride4=True, epochs=40), ALL)
    n = names(steps)
    assert n[-3:] == ["train-stride4", "eval-model-val1", "eval-stride4-val1"] and n.count("train-stride4") == 1
    by = {s.name: s for s in steps}
    s4, main_train = by["train-stride4"], by["train"].argv
    assert not s4.required and s4.pick == macrun.TRAIN_LINES
    argv = s4.argv
    assert argv[argv.index("--model-module") + 1] == "trilium_hwr.model:build_stride4"
    assert argv[argv.index("--out") + 1] == str(tmp_path / "run" / "models" / "stride4")
    for flag in ("--iamondb", "--splits", "--device", "--epochs"):   # same data, device, epochs as train
        assert argv[argv.index(flag) + 1] == main_train[main_train.index(flag) + 1]
    assert "--init" not in argv and "--part" not in argv   # from scratch; trains on train, selects on val1
    # both trained models scored on the same val1 lines by eval (which never skips a line), not by
    # train's own val CER (which leaves out lines too short for CTC at its stride)
    for name, model in (("eval-model-val1", by["eval-model"].argv), ("eval-stride4-val1", None)):
        e = by[name].argv
        assert e[e.index("--part") + 1] == "val1" and not by[name].required and by[name].results
        if model:
            assert e[e.index("--model") + 1] == model[model.index("--model") + 1]
    e4 = by["eval-stride4-val1"]
    assert e4.argv[e4.argv.index("--model") + 1] == str(tmp_path / "run" / "models" / "stride4" / "model.onnx")
    assert e4.after == ("train-stride4",)
    assert not {"train-stride4", "eval-model-val1", "eval-stride4-val1"} & set(names(macrun.plan(args(tmp_path), ALL)))
    no_torch = macrun.Have(torch=False, xhtr=False, node=False, js_modules=False, device="cpu")
    assert {s.name: s for s in macrun.plan(args(tmp_path, stride4=True), no_torch)}["train-stride4"].blocked


def test_stride4_is_refused_with_pretrain_or_another_model(tmp_path, capsys):
    assert run_cmd(args(tmp_path, stride4=True, pretrain=True), FakeRunner()) == 2
    assert "can't be combined" in capsys.readouterr().out
    assert run_cmd(args(tmp_path, stride4=True, model_module="trilium_hwr.model:build_small"), FakeRunner()) == 2
    assert "can't be combined" in capsys.readouterr().out
    assert not (tmp_path / "run").exists()


def test_stride4_run_summary_and_resume(tmp_path, capsys):
    a = args(tmp_path, stride4=True)
    first = ArgvRunner(fail={"train-stride4"})
    assert run_cmd(a, first) == 0             # optional: a failed stride-4 training doesn't fail the run
    summary = (Path(a.out) / "SUMMARY.txt").read_text()
    assert "stride 2 vs 4: compare" in summary and "train-stride4" in summary
    a.resume = True
    second = ArgvRunner()
    assert run_cmd(a, second) == 0
    assert second.ran == ["train-stride4", "eval-stride4-val1"] and second.argv["train-stride4"][-1] == "--resume"
    a.stride4 = False                          # the flag is pinned: a resume without it would mix two runs
    assert run_cmd(a, ArgvRunner()) == 2
    assert "stride4 was True" in capsys.readouterr().out


def test_cli_has_stride4():
    from trilium_hwr.__main__ import build_parser
    p = build_parser()
    assert p.parse_args(["run", "--iamondb", "x", "--stride4"]).stride4 is True
    assert p.parse_args(["run", "--iamondb", "x"]).stride4 is False


# v0.30.0: xournalpp-htr needs numpy<2 (pyctcdecode), so it lives in its own environment on Python 3.11/3.12
XPY = "/somewhere/.venv-xhtr/bin/python"


def test_xhtr_steps_run_with_their_own_python_and_nothing_else_does(tmp_path):
    have = macrun.Have(torch=True, xhtr=True, node=True, js_modules=True, device="mps", xhtr_python=XPY)
    steps = macrun.plan(args(tmp_path, stride4=True, brush="/data/brush"), have)
    xhtr = {"xhtr-exact-20", "xhtr-20", "eval-xhtr"}
    for s in steps:
        if s.argv is None or s.argv[0] == "node":
            continue
        if s.name in xhtr:
            assert s.argv[:3] == [XPY, "-m", "trilium_hwr"] and "--baseline" in s.argv and not s.skip
        else:
            assert s.argv[:3] == macrun.PY, s.name
    assert {s.name for s in steps if s.argv and s.argv[0] == XPY} == xhtr
    # without one: same as before (this Python), so a single Python 3.11/3.12 environment still works
    steps = macrun.plan(args(tmp_path), ALL)
    assert all(s.argv[:3] == macrun.PY for s in steps if s.name in xhtr)


def test_xhtr_missing_in_its_environment_is_skipped_with_the_setup_command(tmp_path):
    have = macrun.Have(torch=True, xhtr=False, node=False, js_modules=False, device="cpu", xhtr_python=XPY)
    by = {s.name: s for s in macrun.plan(args(tmp_path), have)}
    assert all(XPY in by[n].skip and "requirements-xhtr.txt" in by[n].skip for n in ("xhtr-20", "eval-xhtr", "xhtr-parity"))
    by = {s.name: s for s in macrun.plan(args(tmp_path), BARE)}
    assert "Python 3.11/3.12" in by["xhtr-20"].skip and "python3.12 -m venv .venv-xhtr" in by["xhtr-20"].skip


def test_detect_finds_the_venv_without_following_its_symlink(tmp_path, monkeypatch):
    import os
    import sys
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(macrun, "xhtr_installed_in", lambda py: seen.append(py) or True)
    assert macrun.Have.detect("cpu").xhtr_python is None and seen == []   # no .venv-xhtr: this Python, in-process check
    link = tmp_path / ".venv-xhtr" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(sys.executable)
    have = macrun.Have.detect("cpu")
    # the venv's own path: resolving the link would land on the base interpreter, outside the venv
    assert have.xhtr_python == str(link) and have.xhtr and seen == [str(link)]
    assert os.path.realpath(have.xhtr_python) != have.xhtr_python
    other = macrun.Have.detect("cpu", xhtr_python="elsewhere/python")
    assert other.xhtr_python == str(tmp_path / "elsewhere" / "python")


def test_xhtr_installed_in_asks_that_interpreter(tmp_path):
    import sys
    assert macrun.xhtr_installed_in(sys.executable) == bool(__import__("importlib.util").util.find_spec("xournalpp_htr"))
    assert macrun.xhtr_installed_in(str(tmp_path / "no-such-python")) is False
    calls = []

    class Done:
        returncode = 0
    assert macrun.xhtr_installed_in("/p/python", runner=lambda argv, **kw: calls.append(argv) or Done())
    assert calls[0][0] == "/p/python" and "xournalpp_htr" in calls[0][-1]


def test_run_records_the_xhtr_python_but_does_not_pin_it(tmp_path):
    have = macrun.Have(torch=True, xhtr=True, node=False, js_modules=False, device="cpu", xhtr_python=XPY)
    a = args(tmp_path)
    seen = []
    assert macrun.cmd_run(a, have=have, runner=lambda step, log: seen.append(step.argv[0]) or 0) == 0
    state = json.loads((tmp_path / "run" / macrun.STATE).read_text())
    assert state["args"]["xhtr_python"] == XPY and "xhtr_python" not in macrun.PINNED
    assert seen.count(XPY) == 3
    # --resume with the environment moved is allowed (it decides where xournalpp-htr runs, not what it scores)
    moved = macrun.Have(torch=True, xhtr=True, node=False, js_modules=False, device="cpu", xhtr_python="/new/python")
    assert macrun.cmd_run(args(tmp_path, resume=True), have=moved, runner=lambda step, log: 0) == 0


def test_cli_passes_xhtr_python(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(macrun.Have, "detect", classmethod(lambda cls, device, xhtr_python=None: got.update(
        device=device, xhtr_python=xhtr_python) or BARE))
    (tmp_path / "iamondb").mkdir()
    assert main(["run", "--iamondb", str(tmp_path / "iamondb"), "--out", str(tmp_path / "r"), "--dry-run",
                 "--xhtr-python", XPY]) == 0
    assert got == {"device": "auto", "xhtr_python": XPY}


def test_failed_lines_are_never_a_score_in_the_summary_or_parity(tmp_path):
    # v0.30.0: on a run whose xournalpp-htr models couldn't download, every line failed; SUMMARY showed
    # CER 1.0000 and parity said 4/4 the same (two empty outputs). Neither may happen again.
    def failed(path, ids, err="ProxyError: 403 Forbidden"):
        evaluate.write_results(path, {"data": {"set": "iamondb", "part": "test"}, "unit": "line"},
                               [Result(i, "f", "ref text", "", 0.1, err) for i in ids])
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    failed(a, ["l1", "l2"])
    failed(b, ["l1", "l2"])
    code, text = macrun.parity(a, b)
    assert code == 1 and "0/2 lines give the same hypothesis" in text and "; 2 failed on a side, not compared" in text
    step = macrun.Step("eval-x", ["x"], results=a)
    row, = macrun.glance([step], {"eval-x": {"status": "ok"}})
    assert "EVERY LINE FAILED, not a score (ProxyError: 403 Forbidden)" in row and "CER" not in row
    evaluate.write_results(a, {"data": {"set": "iamondb", "part": "test"}, "unit": "line"},
                           [Result("l1", "f", "ref text", "ref text", 0.1, None),
                            Result("l2", "f", "ref text", "", 0.1, "boom")])
    row, = macrun.glance([step], {"eval-x": {"status": "ok"}})
    assert "(1 failed, scored as empty)" in row
