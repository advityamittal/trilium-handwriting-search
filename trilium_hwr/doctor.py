"""`doctor`: check this computer before the first real run (no network, no downloads, nothing written).

The first real numbers come from one session at the author's Mac (IAM-OnDB download, `brew install
tesseract`, xournalpp-htr in its own environment (requirements-xhtr.txt), then `run`). Each of
those steps can fail in a way that only shows up halfway through a long command: the archives not
unpacked, the task lists under other names than the ones iamondb.py expects (UNCHECKED until the
download is in hand), Tesseract without its English data, xournalpp_htr at another commit than the
adapter was written against, PyTorch without Apple-silicon (MPS) support, Node or js/node_modules
missing for the optional JavaScript-runtime check (v0.24.0; a NOTE, never blocks). `doctor` looks at all of
it at once and prints one short block with a fix for every problem, so a session starts by pasting
that block back instead of by debugging.

Each check gives OK, MISSING (needed for a command below) or NOTE (worth knowing, blocks nothing).
The last lines say which commands are ready. Exit code 0 when the baseline evals can run on the
data given (or, without --iamondb/--native, when Tesseract is ready) and, with --init, the
checkpoint fits the model it will start; 1 otherwise.
"""
from __future__ import annotations

import importlib
import json
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .iamondb import LINE_ID, OFFICIAL_SPLIT_FILES

PACKAGES = (  # (import name, distribution name, what needs it)
    ("PIL", "pillow", "everything"),
    ("numpy", "numpy", "everything"),
    ("onnx", "onnx", "bench, --model"),
    ("onnxruntime", "onnxruntime", "bench, --model"),
    ("torch", "torch", "train"),
    ("onnxscript", "onnxscript", "train (ONNX export)"),
    ("HersheyFonts", "Hershey-Fonts", "synth"),
    ("huggingface_hub", "huggingface_hub", "xournalpp-htr model-file list"),
)
ARCHIVES = (".tar.gz", ".tgz", ".zip", ".tar")


@dataclass
class Check:
    status: str      # "OK", "MISSING" or "NOTE"
    what: str
    detail: str = ""
    fix: str = ""

    def line(self) -> str:
        out = f"{self.status:<7} {self.what}" + (f": {self.detail}" if self.detail else "")
        return out + (f"\n        fix: {self.fix}" if self.fix else "")


def _version(dist: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def check_python() -> Check:
    # v0.30.0: 3.11, not 3.10: numpy 2.3.5, onnxruntime 1.32.0 and torch 2.15.0 publish no wheels for 3.10
    # (checked on PyPI 2026-12-11 for macOS arm64), so `pip install` would fail there
    v = sys.version_info
    ok = v >= (3, 11)
    return Check("OK" if ok else "MISSING", "python", f"{platform.python_version()} on {platform.platform()}",
                 "" if ok else "use Python 3.11 or newer: the pinned numpy, onnxruntime and torch have no wheels for "
                               "older ones (macOS: brew install python@3.13)")


MIN_MACOS = (14, 0)   # torch 2.15.0 and onnxruntime 1.32.0: macosx_14_0_arm64 wheels only (PyPI, 2026-12-11)


def check_macos(system=platform.system, mac_ver=platform.mac_ver, machine=platform.machine) -> Check | None:
    """v0.30.0: on a Mac, can the pinned training packages install here at all? None elsewhere."""
    if system() != "Darwin":
        return None
    release, arch = mac_ver()[0] or "?", machine()
    try:
        ver = tuple(int(x) for x in release.split(".")[:2])
    except ValueError:
        ver = (0,)
    if arch == "arm64" and ver >= MIN_MACOS:
        return Check("OK", "macOS", f"{release} on Apple silicon (the pinned torch and onnxruntime have wheels for it)")
    why = ("an Intel Mac" if arch != "arm64" else f"macOS {release}, older than {MIN_MACOS[0]}")
    return Check("NOTE", "macOS", f"{release} on {arch}: torch 2.15.0 and onnxruntime 1.32.0 publish Mac wheels only "
                 f"for Apple silicon on macOS {MIN_MACOS[0]}+, so requirements-train.txt and requirements-onnx.txt "
                 f"won't install on {why} (the Tesseract baselines still run)",
                 "update macOS, or open an issue: older pins would be needed (untested)")


def check_packages(importer=importlib.import_module) -> list[Check]:
    out = []
    for module, dist, needed_by in PACKAGES:
        try:
            importer(module)
            out.append(Check("OK", dist, _version(dist) or "installed"))
        except Exception:
            req = ("requirements.txt" if needed_by == "everything" else
                   "requirements-train.txt" if dist in ("torch", "onnxscript") else
                   "requirements-xhtr.txt" if dist == "huggingface_hub" else
                   "requirements-onnx.txt" if dist.startswith("onnx") else "requirements-dev.txt")
            status = "MISSING" if needed_by == "everything" else "NOTE"
            out.append(Check(status, dist, f"not installed (needed for {needed_by})", f"pip install -r {req}"))
    return out


# v0.32.1: torch 2.15.0 reports MPS available on macOS 14.6 (a MacBook Air M3) but crashes on the first real step
# (NSException `-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`, caught by `run`'s
# device-check, 2026-12-13). Seen on 14.6 only; flagged for every macOS below 15 because the missing
# selector is a macOS framework call, not something a 14.x point release is known to add.
MPS_MIN_MACOS = (15,)


def macos_too_old_for_mps(system=platform.system, mac_ver=platform.mac_ver) -> str | None:
    """This Mac's macOS release when it is below MPS_MIN_MACOS, else None (also on Linux and Windows).
    `doctor` warns about it; `--device auto` uses the CPU there (v0.46.2)."""
    if system() != "Darwin":
        return None
    release = mac_ver()[0] or "?"
    try:
        ver = tuple(int(x) for x in release.split(".")[:2])
    except ValueError:
        ver = (0,)
    return release if ver < MPS_MIN_MACOS else None


def check_mps(importer=importlib.import_module, system=platform.system, mac_ver=platform.mac_ver) -> Check | None:
    """Training on Apple silicon needs a PyTorch build with MPS; None when PyTorch isn't installed."""
    try:
        torch = importer("torch")
    except Exception:
        return None
    try:
        if torch.backends.mps.is_available():
            release = macos_too_old_for_mps(system, mac_ver)
            if release is not None:
                return Check("NOTE", "torch device mps",
                             f"reported available, but torch 2.15's MPS crashed on macOS 14.6 (2026-12-13) and this is "
                             f"macOS {release}; train on the CPU (~7 min/epoch on an M3 with BRUSH)",
                             "add --device cpu to `run` (device-check would stop on the crash anyway); "
                             "`--device auto` already picks the CPU here")
            return Check("OK", "torch device mps", "available (train --device mps)")
        built = torch.backends.mps.is_built()
    except Exception:
        built = False
    why = "this PyTorch was built without it" if not built else "not available on this machine"
    return Check("NOTE", "torch device mps", f"{why}; training would run on --device cpu (slower)")


def check_tesseract(which=shutil.which, runner=None) -> Check:
    from .baselines import TesseractLine
    if which("tesseract") is None:
        return Check("MISSING", "tesseract", "not found (needed for both Tesseract baselines and `recognise`)",
                     "brew install tesseract  (Debian/Ubuntu: apt install tesseract-ocr)")
    try:
        rec = TesseractLine(runner=runner) if runner else TesseractLine()
        described = rec._version()  # "tesseract X, lang eng (eng.traineddata sha256:... | unknown)"
    except Exception as e:
        return Check("MISSING", "tesseract", f"found but would not run: {e}"[:200], "brew reinstall tesseract")
    if "traineddata unknown" in described:
        return Check("MISSING", "tesseract", described + " - English language data not found",
                     "brew install tesseract  (installs eng); or put eng.traineddata in tesseract's tessdata folder")
    return Check("OK", "tesseract", described)


JS_DIR = Path(__file__).resolve().parent.parent / "js"
JS_PACKAGES = ("onnxruntime-node", "onnxruntime-web")


def check_node(which=shutil.which, runner=None, js_dir: Path = JS_DIR) -> Check:
    """Node 18+ and js/node_modules, for the optional JavaScript-runtime check (`js-fixture` +
    `node js/ort-check.mjs`). Only ever OK or NOTE: no eval needs it."""
    import subprocess
    fix_npm = "cd js && npm ci   (installs onnxruntime-node/-web from js/package-lock.json)"
    exe = which("node")
    if exe is None:
        return Check("NOTE", "node", "not found (only the optional JavaScript-runtime check needs it)",
                     "brew install node   (any Node 18 or newer), then " + fix_npm)
    try:
        run = runner or (lambda: subprocess.run([exe, "--version"], capture_output=True, timeout=20).stdout)
        out = run()
        version = (out.decode() if isinstance(out, bytes) else str(out)).strip()
        major = int(version.lstrip("v").split(".")[0])
    except Exception as e:
        return Check("NOTE", "node", f"found but would not report its version: {e}"[:200], "brew reinstall node")
    if major < 18:
        return Check("NOTE", "node", f"{version} is older than 18 (ort-check.mjs needs 18+)", "brew upgrade node")
    missing = [p for p in JS_PACKAGES if not (js_dir / "node_modules" / p / "package.json").is_file()]
    if missing:
        return Check("NOTE", "node", f"{version}; js/node_modules lacks {', '.join(missing)}", fix_npm)
    return Check("OK", "node", f"{version}; js/node_modules has {', '.join(JS_PACKAGES)}")


def check_xournalpp_htr(importer=importlib.import_module, commit: str | None = None) -> list[Check]:
    from .baselines import XHTR_COMMIT, XHTR_PIPELINE, XournalppHtrLine, format_model_files
    commit = commit if commit is not None else _installed_commit("xournalpp_htr")
    try:
        mods = tuple(importer(f"xournalpp_htr.{m}") for m in ("models", "documents", "inference_models"))
    except Exception:
        # v0.30.0: it can't share this environment (it needs numpy<2); it gets its own, which `run` uses
        venv = Path(".venv-xhtr")
        if venv.is_dir():
            return [Check("NOTE", "xournalpp_htr", "not installed in this environment; .venv-xhtr exists (its own "
                          "environment, which `run` uses)", ".venv-xhtr/bin/python -m trilium_hwr doctor   (checks it there)")]
        return [Check("NOTE", "xournalpp_htr", "not installed (only the optional xournalpp-htr baseline needs it; it "
                      "needs numpy<2, so it gets its own environment on Python 3.11 or 3.12)",
                      "python3.12 -m venv .venv-xhtr && .venv-xhtr/bin/pip install -r requirements-xhtr.txt")]
    out = []
    if commit == XHTR_COMMIT:
        out.append(Check("OK", "xournalpp_htr", f"{_version('xournalpp_htr') or 'installed'} @ {commit[:7]} (the pinned commit)"))
    else:
        out.append(Check("NOTE", "xournalpp_htr",
                         f"installed @ {commit[:7] if commit else 'unknown commit'}, but the adapter was written against "
                         f"{XHTR_COMMIT[:7]}; numbers from another commit are another baseline",
                         "pip install --force-reinstall -r requirements-xhtr.txt   (in xournalpp-htr's own environment)"))
    try:
        rows = XournalppHtrLine(pipeline=XHTR_PIPELINE, modules=mods).model_files()
    except Exception as e:
        out.append(Check("NOTE", "xournalpp-htr models", f"cannot list them: {type(e).__name__}: {e}"[:200]))
        return out
    if any("repo" not in r for r in rows):
        out.append(Check("NOTE", "xournalpp-htr models", "; ".join(r.get("error", "") for r in rows)[:200]))
    elif all(r.get("sha256") for r in rows):
        out.append(Check("OK", "xournalpp-htr models", f"all {len(rows)} files in the local Hugging Face cache"))
    else:
        missing = sum(1 for r in rows if not r.get("sha256"))
        out.append(Check("NOTE", "xournalpp-htr models", f"{missing} of {len(rows)} files not downloaded yet; the first "
                         "xournalpp-htr run downloads them from huggingface.co (needs the network once)"))
    for line in format_model_files(rows):
        out[-1].detail += "\n          " + line
    return out


def _installed_commit(dist: str) -> str | None:
    """The git commit pip installed a package from (PEP 610 direct_url.json), if any."""
    try:
        from importlib.metadata import distribution
        text = distribution(dist).read_text("direct_url.json")
        return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None
    except Exception:
        return None


def check_iamondb(root: Path, splits: Path | None) -> list[Check]:
    """Is IAM-OnDB unpacked where iamondb.py looks, and are the task lists under the expected names?
    Counts files only; `iamondb-check` reads them."""
    root, splits = Path(root), Path(splits) if splits else Path(root)
    if not root.is_dir():
        return [Check("MISSING", "IAM-OnDB", f"{root} is not a folder",
                      "make it, put the downloads in it and unpack them there (see the next check)")]
    out = []
    archives = sorted(p.name for p in root.iterdir() if p.is_file() and p.name.endswith(ARCHIVES))
    lines = sum(1 for p in root.rglob("*.xml") if "lineStrokes" in p.parts and LINE_ID.match(p.stem))
    texts = sum(1 for p in root.rglob("*.txt") if "ascii" in p.parts)  # the same rules as iter_samples
    if lines and texts:
        out.append(Check("OK", "IAM-OnDB", f"{lines} line-stroke files, {texts} form texts under {root}"))
    else:
        unpack = "; ".join(f"tar xzf {a}" if a.endswith((".tar.gz", ".tgz")) else
                           f"unzip {a}" if a.endswith(".zip") else f"tar xf {a}" for a in archives)
        out.append(Check("MISSING", "IAM-OnDB",
                         f"{lines} line-stroke files (lineStrokes*/.../a01-000u-01.xml), {texts} form texts (ascii*/...)"
                         + (f"; archives still packed: {', '.join(archives)}" if archives else "")
                         + f"; top level: {', '.join(sorted(p.name for p in root.iterdir())[:12]) or 'empty'}",
                         f"cd {root} && {unpack}" if archives else
                         "download lineStrokes-all.tar.gz, ascii-all.tar.gz and original-xml-part.tar.gz (writers) (fki.tic.heia-fr.ch, free registration) and unpack them here"))
    found = {part: (splits / name).exists() for part, name in OFFICIAL_SPLIT_FILES.items()}
    if all(found.values()):
        sizes = ", ".join(f"{part}={_count_ids(splits / OFFICIAL_SPLIT_FILES[part])}" for part in found)
        out.append(Check("OK", "task lists", f"all four in {splits} ({sizes} ids)"))
    else:
        missing = [OFFICIAL_SPLIT_FILES[p] for p, ok in found.items() if not ok]
        nearby = sorted({str(p.relative_to(splits)) for p in splits.rglob("*")
                         if p.suffix.lower() == ".txt" and "ascii" not in p.parts and any(k in p.name.lower() for k in ("set", "train", "test", "val"))})[:10]
        status = "MISSING" if not found["train"] or not found["test"] else "NOTE"
        out.append(Check(status, "task lists", f"not in {splits}: {', '.join(missing)}"
                         + (f"; .txt files that look like lists: {', '.join(nearby)}" if nearby else ""),
                         "download the IAM-OnDB-t1 task files (trainset.txt, testset_v/t/f.txt; listed with the task on the download page, not in the main file list) and pass their folder as "
                         "--splits; if they came with other names, paste this block back so the names in "
                         "trilium_hwr/iamondb.py (OFFICIAL_SPLIT_FILES) can be corrected"))
    return out


def _count_ids(path: Path) -> int:
    return sum(1 for l in path.read_text(errors="replace").splitlines() if l.strip() and not l.lstrip().startswith("#"))


def check_native(export: Path) -> Check:
    from .native import NativeSetMismatch, label_note, load_sentences
    from .trilium_export import iter_handwriting_notes
    try:
        notes = iter_handwriting_notes(export)
    except Exception as e:
        return Check("MISSING", "Trilium-native set", f"cannot read {export}: {e}"[:200],
                     "export the hwr-set note as 'HTML in ZIP archive' (docs/native-set.md)")
    blocks, ok, bad = load_sentences(), 0, []
    for note in notes:
        try:
            ok += len(label_note(note, blocks))
        except NativeSetMismatch as e:
            bad.append(str(e))
    if not ok and not any("lines found" in b for b in bad):
        return Check("MISSING", "Trilium-native set", f"{ok} lines paired; " + ("; ".join(bad) or "no hwr-set-0N notes"),
                     "run `python -m trilium_hwr native-check` on it and fix the notes it names")
    if bad:
        # v0.45.0: a row count that doesn't match can be the line splitter's mistake, not the writing; `native`
        # reads notes whole and scores them anyway, only `eval --native` (line by line) needs every note to pair.
        return Check("NOTE", "Trilium-native set", f"{ok} lines paired; " + "; ".join(bad),
                     "if every row is written once, leave the note: `native` scores it whole; otherwise fix it "
                     "(`native-check` names the notes)")
    return Check("OK", "Trilium-native set", f"{ok} lines paired with their sentences")


DEFAULT_MODEL_MODULE = "trilium_hwr.model:build"


def check_init(run_dir: Path, model_module: str | None = None, importer=importlib.import_module) -> Check:
    """`train --init DIR` needs DIR/best.pt + DIR/model.charset.json, and a checkpoint of the same
    architecture as the model it will start (train.warm_start refuses anything else). This loads the
    checkpoint on the CPU and tries exactly that, so a wrong folder or a checkpoint from another
    `--model-module` shows up here, not after IAM-OnDB has loaded. Reads only."""
    what = "train --init"
    run_dir = Path(run_dir)
    missing = [n for n in ("best.pt", "model.charset.json") if not (run_dir / n).is_file()]
    if missing:
        return Check("MISSING", what, f"{run_dir}: no {' or '.join(missing)}",
                     "--init takes the --out folder of a finished `train` run (it holds best.pt and model.charset.json)")
    from .charset import Charset
    try:
        charset = Charset.from_json((run_dir / "model.charset.json").read_text(encoding="utf-8"))
    except (ValueError, KeyError, TypeError) as e:
        return Check("MISSING", what, f"{run_dir / 'model.charset.json'} unreadable: {e}"[:200],
                     "use the folder of a finished `train` run")
    config = {}
    try:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    recorded = config.get("model_module")
    module = model_module or recorded or DEFAULT_MODEL_MODULE
    best = ""
    try:
        rows = [json.loads(l) for l in (run_dir / "train-log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        b = [r for r in rows if r.get("best")]
        if b and b[-1].get("val_cer") is not None:
            best = f"; best val CER {b[-1]['val_cer']:.4f} at epoch {b[-1]['epoch']} of {len(rows)}"
    except (OSError, ValueError):
        pass
    try:
        importer("torch")
    except ImportError:
        return Check("NOTE", what, f"{run_dir}: files there ({len(charset.chars)}-character alphabet{best}); PyTorch "
                     "not installed, so whether the checkpoint fits the model is not checked",
                     "pip install -r requirements-train.txt")
    from .train import load_factory, load_warm_start
    try:
        model = load_factory(module)(charset.num_classes, 3)
        load_warm_start(model, run_dir, charset)
    except (ValueError, RuntimeError, ImportError, AttributeError, OSError) as e:
        hint = (f"train with the --model-module the checkpoint was made with (its config.json says {recorded})"
                if recorded and recorded != module else
                "train with the --model-module the checkpoint was made with (runs before v0.20.0 don't record it)")
        return Check("MISSING", what, f"{run_dir} does not fit {module}: {e}"[:300], hint)
    note = "" if module == DEFAULT_MODEL_MODULE else f"; pass --model-module {module} to train"
    return Check("OK", what, f"{run_dir} fits {module} ({len(charset.chars)}-character alphabet{best}){note}")


def check_brush(root: Path, sample: int = 3) -> Check:
    """BRUSH unzipped where brush.py looks, and a few drawings load through the safe unpickler."""
    from .brush import BrushFormatError, drawing_files, load_drawing
    what = "BRUSH"
    try:
        files = drawing_files(Path(root))
    except FileNotFoundError:
        archives = [p.name for p in Path(root).parent.glob("*") if p.name.lower().startswith("brush")
                    and p.name.lower().endswith(ARCHIVES)] if Path(root).parent.is_dir() else []
        return Check("MISSING", what, f"{root} is not a folder" + (f"; found {', '.join(archives)}" if archives else ""),
                     f"unzip the BRUSH download so that {root}/BRUSH/<writer>/<drawing> exists")
    if not files:
        return Check("MISSING", what, f"no drawing files under {root} (expect BRUSH/<writer>/<drawing>)",
                     "point --brush at the folder the BRUSH zip unpacked into")
    bad = []
    for f in files[:sample]:
        try:
            load_drawing(f)
        except (BrushFormatError, OSError) as e:
            bad.append(f"{f.parent.name}/{f.name}: {e}")
    writers = len({f.parent.name for f in files})
    if bad:
        return Check("MISSING", what, f"{len(files)} drawing files by {writers} writers, but " + "; ".join(bad)[:250],
                     "paste this line back: the reader needs to match the real files")
    return Check("OK", what, f"{len(files)} drawing files by {writers} writers under {root} "
                             f"(first {min(sample, len(files))} load; published: 27,649 by 170)")


def check_disk(path: Path = Path(".")) -> Check:
    free = shutil.disk_usage(path).free / 1e9
    return Check("OK" if free >= 5 else "NOTE", "free disk", f"{free:.1f} GB here"
                 + ("" if free >= 5 else " (IAM-OnDB unpacked + models + results want a few GB)"))


def run(iamondb: str | None = None, splits: str | None = None, native: str | None = None,
        init: str | None = None, model_module: str | None = None,
        brush: str | None = None) -> tuple[list[Check], int]:
    checks = [check_python(), *check_packages()]
    mac = check_macos()
    if mac:
        checks.append(mac)
    mps = check_mps()
    if mps:
        checks.append(mps)
    tess = check_tesseract()
    checks.append(tess)
    checks += check_xournalpp_htr()
    checks.append(check_node())
    data_ok = True
    if iamondb:
        data = check_iamondb(Path(iamondb), Path(splits) if splits else None)
        checks += data
        data_ok = all(c.status != "MISSING" for c in data)
    if native:
        n = check_native(Path(native))
        checks.append(n)
        data_ok = data_ok and n.status != "MISSING"
    if brush:
        b = check_brush(Path(brush))
        checks.append(b)
        data_ok = data_ok and b.status != "MISSING"
    if init:
        i = check_init(Path(init), model_module)
        checks.append(i)
        data_ok = data_ok and i.status != "MISSING"
    checks.append(check_disk())
    core_ok = all(c.status != "MISSING" for c in checks if c.what in ("python", "pillow", "numpy"))
    return checks, 0 if (core_ok and tess.status == "OK" and data_ok) else 1


def report(checks: list[Check], iamondb: str | None, native: str | None, init: str | None = None,
           brush: str | None = None) -> str:
    by = {c.what: c for c in checks}
    ok = lambda *names: all(by.get(n) is not None and by[n].status == "OK" for n in names)  # noqa: E731
    data = [n for n, given in (("IAM-OnDB", iamondb), ("task lists", iamondb), ("Trilium-native set", native),
                                    ("BRUSH", brush)) if given]
    core = ("python", "pillow", "numpy")
    ready = {
        "eval --baseline tesseract-line / tesseract-page": ok(*core, "tesseract", *data),
        "eval --baseline xournalpp-htr": ok(*core, *data) and "not installed" not in by["xournalpp_htr"].detail,
        "train": ok(*core, "torch", "onnxscript", "onnx", "onnxruntime", *(n for n in data if n != "BRUSH")),  # BRUSH: test only
        "bench": ok(*core, "onnx", "onnxruntime"),
        "js-fixture + node js/ort-check.mjs": ok(*core, "onnx", "onnxruntime", "node"),
    }
    if init:
        ready["train --init"] = ready["train"] and ok("train --init")
    lines = [f"trilium_hwr {__version__} doctor" + ("" if data else "  (no data checked: add --iamondb DIR, --native ZIP and/or --brush DIR)")]
    lines += [c.line() for c in checks]
    lines.append("ready: " + "  ".join(f"[{'yes' if v else 'no'}] {k}" for k, v in ready.items()))
    if iamondb and ready["train"] and ready["eval --baseline tesseract-line / tesseract-page"]:
        # --stride4: decided 2026-12-11 - the Mac run also trains the stride-4
        # recogniser last and scores both on val1; --pretrain stays out (v0.31.1).
        cpu = " --device cpu" if (m := by.get("torch device mps")) is not None and "crashed" in m.detail else ""
        lines.append(f"next: python -m trilium_hwr run --iamondb {iamondb} --stride4{cpu} --dry-run   (then without --dry-run: "
                     "the whole session, one SUMMARY.txt)")
    return "\n".join(lines)
