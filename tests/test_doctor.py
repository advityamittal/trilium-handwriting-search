"""`doctor` (v0.15.0): each check on stand-ins, so the tests don't depend on what this machine has
installed. Plumbing only: it reads files and versions, it measures nothing."""
from types import SimpleNamespace

import pytest

from test_export_native import line_strokes, make_zip
from test_iamondb import make_db
from test_xhtr import fake_modules

from trilium_hwr import doctor
from trilium_hwr.__main__ import main
from trilium_hwr.baselines import XHTR_COMMIT
from trilium_hwr.ink import build_note


def importer_without(*missing):
    import importlib

    def imp(name):
        if name.split(".")[0] in missing:
            raise ImportError(name)
        return importlib.import_module(name)
    return imp


def test_missing_packages_name_the_requirements_file_that_brings_them():
    checks = {c.what: c for c in doctor.check_packages(importer_without("torch", "onnxruntime", "numpy"))}
    assert checks["torch"].status == "NOTE" and checks["torch"].fix == "pip install -r requirements-train.txt"
    assert checks["onnxruntime"].fix == "pip install -r requirements-onnx.txt"
    assert checks["numpy"].status == "MISSING"  # everything needs it
    assert checks["pillow"].status == "OK"


def test_mps_check():
    def torch_with(available, built):
        mps = SimpleNamespace(is_available=lambda: available, is_built=lambda: built)
        return lambda name: SimpleNamespace(backends=SimpleNamespace(mps=mps))
    linux = lambda: "Linux"  # noqa: E731 -- not the machine running the test: on macOS below 15 "available" is a NOTE
    assert doctor.check_mps(torch_with(True, True), system=linux).status == "OK"
    c = doctor.check_mps(torch_with(False, False), system=linux)
    assert c.status == "NOTE" and "built without it" in c.detail and "--device cpu" in c.detail
    assert doctor.check_mps(importer_without("torch")) is None


def test_mps_on_macos_below_15_says_use_the_cpu():
    """v0.32.1: torch 2.15's MPS crashed on macOS 14.6 (the author's Mac) although it reported 'available' (2026-12-13)."""
    mps = SimpleNamespace(is_available=lambda: True, is_built=lambda: True)
    torch = lambda name: SimpleNamespace(backends=SimpleNamespace(mps=mps))  # noqa: E731
    darwin = lambda: "Darwin"  # noqa: E731
    c = doctor.check_mps(torch, system=darwin, mac_ver=lambda: ("14.6", ("", "", ""), "arm64"))
    assert c.status == "NOTE" and "crashed" in c.detail and c.fix.startswith("add --device cpu")
    assert doctor.check_mps(torch, system=darwin, mac_ver=lambda: ("15.1", ("", "", ""), "arm64")).status == "OK"
    assert doctor.check_mps(torch, system=lambda: "Linux", mac_ver=lambda: ("", ("", "", ""), "")).status == "OK"


def test_macos_too_old_for_mps():
    darwin = lambda: "Darwin"  # noqa: E731

    def mac(release):
        return lambda: (release, ("", "", ""), "arm64")
    assert doctor.macos_too_old_for_mps(darwin, mac("14.6")) == "14.6"
    assert doctor.macos_too_old_for_mps(darwin, mac("")) == "?"
    assert doctor.macos_too_old_for_mps(darwin, mac("15.0")) is None
    assert doctor.macos_too_old_for_mps(lambda: "Linux", mac("")) is None
    mps = SimpleNamespace(is_available=lambda: True, is_built=lambda: True)
    torch = lambda name: SimpleNamespace(backends=SimpleNamespace(mps=mps))  # noqa: E731
    assert "--device auto` already picks the CPU" in doctor.check_mps(torch, system=darwin, mac_ver=mac("14.6")).fix


def test_tesseract_missing_without_english_data_and_ready(tmp_path):
    assert doctor.check_tesseract(which=lambda b: None).status == "MISSING"

    def runner_for(tessdata):
        def run(cmd, data):
            if cmd[1] == "--version":
                return b"tesseract 5.5.1\n leptonica-1.85.0\n"
            return f'List of available languages in "{tessdata}/" (1):\nosd\n'.encode()
        return run
    no_eng = doctor.check_tesseract(which=lambda b: "/x/tesseract", runner=runner_for(tmp_path))
    assert no_eng.status == "MISSING" and "English language data not found" in no_eng.detail
    (tmp_path / "eng.traineddata").write_bytes(b"model")
    ready = doctor.check_tesseract(which=lambda b: "/x/tesseract", runner=runner_for(tmp_path))
    assert ready.status == "OK" and "tesseract 5.5.1" in ready.detail and "sha256:" in ready.detail


def xhtr_importer(mods):
    models, documents, inference = mods
    table = {"xournalpp_htr.models": models, "xournalpp_htr.documents": documents,
             "xournalpp_htr.inference_models": inference}
    return lambda name: table[name]


def test_xournalpp_htr_not_installed_is_only_a_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # v0.30.0: the advice depends on whether ./.venv-xhtr exists
    (c,) = doctor.check_xournalpp_htr(importer_without("xournalpp_htr"))
    assert c.status == "NOTE" and "not installed" in c.detail and "requirements-xhtr.txt" in c.fix


def test_xournalpp_htr_commit_and_model_files(monkeypatch):
    rows = [{"repo": "org/det", "file": "model.npz", "commit": "c" * 40, "sha256": "a" * 64},
            {"repo": "org/htr", "file": "vocabulary.txt", "commit": None, "sha256": None}]
    from trilium_hwr import baselines
    monkeypatch.setattr(baselines.XournalppHtrLine, "model_files", lambda self, cache_dir=None: rows)
    pinned, models = doctor.check_xournalpp_htr(xhtr_importer(fake_modules()), commit=XHTR_COMMIT)
    assert pinned.status == "OK" and "the pinned commit" in pinned.detail
    assert models.status == "NOTE" and "1 of 2 files not downloaded yet" in models.detail
    assert "model file: org/htr/vocabulary.txt NOT IN THE CACHE" in models.detail
    other, _ = doctor.check_xournalpp_htr(xhtr_importer(fake_modules()), commit="1234567" + "0" * 33)
    assert other.status == "NOTE" and "another baseline" in other.detail and "--force-reinstall" in other.fix
    rows[1].update(commit="c" * 40, sha256="b" * 64)
    _, cached = doctor.check_xournalpp_htr(xhtr_importer(fake_modules()), commit=XHTR_COMMIT)
    assert cached.status == "OK" and "all 2 files" in cached.detail


def test_iamondb_ready(tmp_path):
    make_db(tmp_path)
    for name in ("trainset.txt", "testset_v.txt", "testset_t.txt", "testset_f.txt"):
        (tmp_path / name).write_text("a01-000u\n# comment\n\n")
    data, lists = doctor.check_iamondb(tmp_path, None)
    assert data.status == "OK" and "3 line-stroke files, 1 form texts" in data.detail
    assert lists.status == "OK" and "train=1" in lists.detail


def test_iamondb_still_packed_says_how_to_unpack(tmp_path):
    (tmp_path / "lineStrokes-all.tar.gz").write_bytes(b"")
    (tmp_path / "ascii-all.tar.gz").write_bytes(b"")
    data, lists = doctor.check_iamondb(tmp_path, None)
    assert data.status == "MISSING" and "archives still packed" in data.detail
    assert data.fix == f"cd {tmp_path} && tar xzf ascii-all.tar.gz; tar xzf lineStrokes-all.tar.gz"
    assert lists.status == "MISSING"
    assert doctor.check_iamondb(tmp_path / "nope", None)[0].status == "MISSING"


def test_task_lists_under_other_names_are_listed(tmp_path):
    make_db(tmp_path)
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "trainset.txt").write_text("a01-000u\n")
    (tasks / "testset_f.txt").write_text("a01-000u\n")
    # differs from testset_v.txt by more than case, so a case-insensitive filesystem (macOS) doesn't find it either
    (tasks / "TestSet-V.TXT").write_text("x\n")
    _, lists = doctor.check_iamondb(tmp_path, tasks)
    assert lists.status == "NOTE"  # train and test exist: the eval can run, the val lists can't
    assert "not in" in lists.detail and "testset_v.txt, testset_t.txt" in lists.detail
    assert "TestSet-V.TXT" in lists.detail and "OFFICIAL_SPLIT_FILES" in lists.fix


def test_native_set(tmp_path):
    good = build_note(sum((line_strokes(40 * k) for k in range(20)), []))
    assert doctor.check_native(make_zip(tmp_path / "ok.zip", [("hwr-set-01", good)])).status == "OK"
    bad = doctor.check_native(make_zip(tmp_path / "bad.zip", [("hwr-set-01", build_note(line_strokes(0)))]))
    # v0.45.0: a row-count mismatch is a NOTE, not MISSING: `native` scores such a note whole
    assert bad.status == "NOTE" and "1 lines found" in bad.detail and "`native`" in bad.fix and "native-check" in bad.fix
    mixed = doctor.check_native(make_zip(tmp_path / "mixed.zip", [("hwr-set-01", good),
                                                                   ("hwr-set-02", build_note(line_strokes(0)))]))
    assert mixed.status == "NOTE" and "20 lines paired" in mixed.detail
    assert doctor.check_native(make_zip(tmp_path / "none.zip", [("Sketch", good)])).status == "MISSING"
    assert doctor.check_native(tmp_path / "missing.zip").status == "MISSING"


def test_cli_doctor_block_and_exit_code(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(doctor, "check_tesseract", lambda: doctor.Check("OK", "tesseract", "tesseract 5 (stand-in)"))
    monkeypatch.setattr(doctor, "check_xournalpp_htr", lambda: [doctor.Check("NOTE", "xournalpp_htr", "not installed")])
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("trilium_hwr ") and "no data checked" in out
    assert "[yes] eval --baseline tesseract-line / tesseract-page" in out and "[no] eval --baseline xournalpp-htr" in out
    assert main(["doctor", "--iamondb", str(tmp_path)]) == 1  # empty folder: not ready
    out = capsys.readouterr().out
    assert "MISSING IAM-OnDB" in out and "[no] eval --baseline tesseract-line" in out
    make_db(tmp_path)
    for name in ("trainset.txt", "testset_v.txt", "testset_t.txt", "testset_f.txt"):
        (tmp_path / name).write_text("a01-000u\n")
    assert main(["doctor", "--iamondb", str(tmp_path)]) == 0
    assert "[yes] eval --baseline tesseract-line" in capsys.readouterr().out
    monkeypatch.setattr(doctor, "check_tesseract", lambda: doctor.Check("MISSING", "tesseract", "not found"))
    assert main(["doctor", "--iamondb", str(tmp_path)]) == 1


def test_doctor_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_db(tmp_path / "db")
    before = sorted(p for p in tmp_path.rglob("*"))
    main(["doctor", "--iamondb", str(tmp_path / "db")])
    assert sorted(p for p in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("version, status", [((3, 9), "MISSING"), ((3, 10), "MISSING"), ((3, 11), "OK"), ((3, 12), "OK")])
def test_python_version(monkeypatch, version, status):
    monkeypatch.setattr(doctor.sys, "version_info", version)
    assert doctor.check_python().status == status


def _run_folder(path, factory="trilium_hwr.model:build_small", chars="ab", record=True):
    """A finished-looking `train` run folder: best.pt from a fresh model, its alphabet, config, log."""
    import json
    torch = pytest.importorskip("torch")
    from trilium_hwr.charset import Charset
    from trilium_hwr.train import load_factory
    cs = Charset(chars)
    path.mkdir(parents=True)
    torch.save(load_factory(factory)(cs.num_classes, 3).state_dict(), path / "best.pt")
    (path / "model.charset.json").write_text(cs.to_json())
    (path / "config.json").write_text(json.dumps({"epochs": 2, **({"model_module": factory} if record else {})}))
    (path / "train-log.jsonl").write_text(
        json.dumps({"epoch": 1, "val_cer": 0.5, "best": True}) + "\n" + json.dumps({"epoch": 2, "val_cer": 0.6, "best": False}) + "\n")
    return path


def test_init_folder_without_a_checkpoint_is_missing(tmp_path):
    c = doctor.check_init(tmp_path / "nowhere")
    assert c.status == "MISSING" and "best.pt or model.charset.json" in c.detail and "--out folder" in c.fix
    (tmp_path / "half").mkdir()
    (tmp_path / "half" / "best.pt").write_bytes(b"")
    assert "no model.charset.json" in doctor.check_init(tmp_path / "half").detail


def test_init_without_torch_is_only_a_note(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "best.pt").write_bytes(b"")
    (tmp_path / "run" / "model.charset.json").write_text('{"blank": 0, "chars": "abc"}')
    c = doctor.check_init(tmp_path / "run", importer=importer_without("torch"))
    assert c.status == "NOTE" and "3-character alphabet" in c.detail and "requirements-train.txt" in c.fix


def test_init_checkpoint_fits_its_recorded_model_and_not_another(tmp_path):
    run = _run_folder(tmp_path / "small")
    ok = doctor.check_init(run)  # module taken from config.json
    assert ok.status == "OK", ok.line()
    assert "fits trilium_hwr.model:build_small" in ok.detail and "best val CER 0.5000 at epoch 1 of 2" in ok.detail
    assert "pass --model-module trilium_hwr.model:build_small" in ok.detail
    bad = doctor.check_init(run, "trilium_hwr.model:build")  # the shipped model: other shapes
    assert bad.status == "MISSING" and "does not fit trilium_hwr.model:build" in bad.detail
    assert "config.json says trilium_hwr.model:build_small" in bad.fix
    old = _run_folder(tmp_path / "old", record=False)  # a run from before v0.20.0: default module assumed
    c = doctor.check_init(old)
    assert c.status == "MISSING" and "don't record it" in c.fix


def test_cli_doctor_init_line_and_exit_code(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(doctor, "check_tesseract", lambda: doctor.Check("OK", "tesseract", "tesseract 5 (stand-in)"))
    monkeypatch.setattr(doctor, "check_xournalpp_htr", lambda: [doctor.Check("NOTE", "xournalpp_htr", "not installed")])
    run = _run_folder(tmp_path / "small")
    assert main(["doctor", "--init", str(run)]) == 0
    out = capsys.readouterr().out
    assert "OK      train --init:" in out and "[yes] train --init" in out
    assert main(["doctor", "--init", str(run), "--model-module", "trilium_hwr.model:build"]) == 1
    assert "MISSING train --init" in capsys.readouterr().out


def test_node_check_is_only_ok_or_note(tmp_path):
    """v0.24.0: Node 18+ and js/node_modules for the optional JavaScript-runtime check."""
    absent = doctor.check_node(which=lambda b: None, js_dir=tmp_path)
    assert absent.status == "NOTE" and "not found" in absent.detail and "npm ci" in absent.fix
    old = doctor.check_node(which=lambda b: "/x/node", runner=lambda: b"v16.20.2\n", js_dir=tmp_path)
    assert old.status == "NOTE" and "older than 18" in old.detail
    broken = doctor.check_node(which=lambda b: "/x/node", runner=lambda: b"", js_dir=tmp_path)
    assert broken.status == "NOTE" and "version" in broken.detail
    no_modules = doctor.check_node(which=lambda b: "/x/node", runner=lambda: b"v22.1.0\n", js_dir=tmp_path)
    assert no_modules.status == "NOTE" and "onnxruntime-node, onnxruntime-web" in no_modules.detail
    for pkg in doctor.JS_PACKAGES:
        (tmp_path / "node_modules" / pkg).mkdir(parents=True)
        (tmp_path / "node_modules" / pkg / "package.json").write_text("{}")
    ready = doctor.check_node(which=lambda b: "/x/node", runner=lambda: b"v22.1.0\n", js_dir=tmp_path)
    assert ready.status == "OK" and ready.detail.startswith("v22.1.0") and not ready.fix


def test_node_never_changes_the_exit_code(capsys, monkeypatch):
    monkeypatch.setattr(doctor, "check_tesseract", lambda: doctor.Check("OK", "tesseract", "tesseract 5 (stand-in)"))
    monkeypatch.setattr(doctor, "check_xournalpp_htr", lambda: [doctor.Check("NOTE", "xournalpp_htr", "not installed")])
    monkeypatch.setattr(doctor, "check_node", lambda: doctor.Check("NOTE", "node", "not found"))
    assert main(["doctor"]) == 0
    assert "[no] js-fixture + node js/ort-check.mjs" in capsys.readouterr().out
    monkeypatch.setattr(doctor, "check_node", lambda: doctor.Check("OK", "node", "v22.1.0; js/node_modules has both"))
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "OK      node: v22.1.0" in out


def test_ready_data_points_at_run_as_the_next_command():
    from trilium_hwr.doctor import Check, report
    names = ("python", "pillow", "numpy", "tesseract", "IAM-OnDB", "task lists", "torch", "onnxscript", "onnx",
             "onnxruntime", "node")
    checks = [Check("OK", n) for n in names] + [Check("NOTE", "xournalpp_htr", "not installed")]
    text = report(checks, "./data/iamondb", None)
    # v0.31.1: the Mac command fixed on 2026-12-11 (--stride4 yes, --pretrain no)
    assert text.splitlines()[-1].startswith("next: python -m trilium_hwr run --iamondb ./data/iamondb --stride4 --dry-run")
    assert "--pretrain" not in text
    checks[names.index("torch")] = Check("MISSING", "torch")
    assert "next:" not in report(checks, "./data/iamondb", None)
    assert "next:" not in report([Check("OK", n) for n in names] + [Check("NOTE", "xournalpp_htr", "not installed")], None, None)
    # v0.32.1: on a macOS where torch's MPS is known to crash, the suggested command trains on the CPU
    checks[names.index("torch")] = Check("OK", "torch")
    crashed = checks + [Check("NOTE", "torch device mps", "reported available, but torch 2.15's MPS crashed on macOS 14.6")]
    assert "--stride4 --device cpu --dry-run" in report(crashed, "./data/brush-iamondb", None).splitlines()[-1]


# v0.30.0: torch 2.15.0 / onnxruntime 1.32.0 have Mac wheels only for Apple silicon on macOS 14+ (PyPI, 2026-12-11)
@pytest.mark.parametrize("system, release, arch, status", [
    ("Darwin", "14.0", "arm64", "OK"), ("Darwin", "15.6.1", "arm64", "OK"), ("Darwin", "26.1", "arm64", "OK"),
    ("Darwin", "13.6.9", "arm64", "NOTE"), ("Darwin", "15.1", "x86_64", "NOTE"), ("Darwin", "", "arm64", "NOTE"),
    ("Linux", "", "x86_64", None)])
def test_macos_wheels(system, release, arch, status):
    c = doctor.check_macos(system=lambda: system, mac_ver=lambda: (release, ("", "", ""), ""), machine=lambda: arch)
    assert (c.status if c else None) == status
    if status == "NOTE":
        assert "torch 2.15.0" in c.detail and "Tesseract baselines still run" in c.detail and c.fix


def test_xournalpp_htr_missing_points_at_its_own_environment(tmp_path, monkeypatch):
    def no(_name):
        raise ImportError("no xournalpp_htr")
    monkeypatch.chdir(tmp_path)
    c, = doctor.check_xournalpp_htr(importer=no, commit="")
    assert c.status == "NOTE" and "own environment" in c.detail and ".venv-xhtr" in c.fix and "numpy<2" in c.detail
    (tmp_path / ".venv-xhtr").mkdir()
    c, = doctor.check_xournalpp_htr(importer=no, commit="")
    assert ".venv-xhtr exists" in c.detail and c.fix.startswith(".venv-xhtr/bin/python -m trilium_hwr doctor")
