"""`run`: the whole Mac session as one command (v0.26.0).

  python -m trilium_hwr run --iamondb ./data/iamondb [--splits DIR] [--out runs/mac1] [--device auto]
                            [--brush ./data/brush] [--pretrain | --stride4] [--xhtr-python PATH]
                            [--resume] [--dry-run]

It runs the commands SHIP.md "Run the eval" lists, in that order, each as its own process: doctor,
iamondb-check, features-check, device-check (v0.28.0: training works on the chosen device, same numbers
as the CPU, time per epoch), both Tesseract baselines, xournalpp-htr (parity check on 20 lines, then
the full test part), train, eval of the trained model (fp32 and int8), bench, and the JavaScript-runtime
checks; with --brush also the BRUSH held-out steps; with --pretrain the synthetic pre-train pair first;
with --stride4 (v0.29.0) a second training of the same recogniser at frame stride 4, last, so stride 2 vs 4
is decided on val1 (both val CERs in SUMMARY.txt; the test part is never used to choose).
Every step's output is shown and saved to <out>/logs/NN-<step>.log; progress is kept in
<out>/state.json.

- A required step that fails stops the run. Fix what its log says, then run the same command with
  --resume: finished steps are not run again, and a training step that stopped part-way continues from
  its last finished epoch (`train --resume`, v0.27.0), not from epoch 1.
- Optional steps (xournalpp-htr, the JavaScript checks, BRUSH) are skipped, with the reason, when their
  tool isn't installed, and a failure there doesn't stop the run.
- xournalpp-htr lives in its own virtual environment (v0.30.0): it needs numpy<2 (through pyctcdecode)
  and so Python 3.11 or 3.12, while this package pins numpy 2.3.5. The xournalpp-htr steps run
  `<that python> -m trilium_hwr eval --baseline xournalpp-htr ...`; every other step runs with this
  Python. The environment is .venv-xhtr in the current folder if it exists, or --xhtr-python PATH.
- At the end (and when it stops) <out>/SUMMARY.txt holds one block to paste back: each step's status,
  the results at a glance (read back from the saved hypotheses with the same scorer `eval` prints),
  and each step's own printed summary.

It only runs the existing commands with the flags SHIP.md gives them. It adds no scoring and no
defaults of its own. --pretrain and --stride4 stay off by default in the code. It was decided on 2026-12-11
that the Mac run uses
--stride4 and not --pretrain; README / SHIP.md and `doctor`'s next line give that command (v0.31.1).
They are not combined in one run (each comparison changes one thing at a time).
"""
from __future__ import annotations

import datetime
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import __version__
from . import evaluate
from .doctor import JS_DIR

PY = [sys.executable, "-m", "trilium_hwr"]
STATE = "state.json"
SUMMARY = "SUMMARY.txt"
# Arguments that decide what the numbers mean: a --resume with different ones would mix two runs.
PINNED = ("iamondb", "splits", "model_module", "pretrain", "stride4", "epochs", "device")
# train's own lines (PyTorch's export warnings stay in the log); a failed train shows its log's tail instead
TRAIN_LINES = ("trilium_hwr", "train lines", "training on", "augmentation", "init from", "resuming", "nothing to resume",
               "epoch ", "stopped early", "best epoch", "exported", "cannot start", "cannot resume", "no usable")
DEVICE_LINES = ("trilium_hwr", "batches", "first timed", "same numbers", "speed", "  the v0.27", "estimate",
                "device-check", "FAILED", "cannot start")
TRAIN_STEPS = ("train-synth", "train", "train-stride4")   # with run --resume: train --resume (continue from last.pt)
DEFAULT_MODEL_MODULE = "trilium_hwr.model:build"
STRIDE4_MODEL_MODULE = "trilium_hwr.model:build_stride4"   # same recogniser, frame stride 4 (v0.29.0)
XHTR_VENV = Path(".venv-xhtr")   # v0.30.0: xournalpp-htr's own environment (requirements-xhtr.txt)
XHTR_SETUP = ("python3.12 -m venv .venv-xhtr && .venv-xhtr/bin/pip install -r requirements-xhtr.txt")


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def xhtr_installed_in(python: str, runner=subprocess.run) -> bool:
    """Is xournalpp_htr installed for that interpreter (another virtual environment)?"""
    try:
        done = runner([python, "-c", "from importlib.metadata import version; print(version('xournalpp_htr'))"],
                      capture_output=True, text=True, timeout=60)
        return done.returncode == 0
    except Exception:
        return False


@dataclass
class Step:
    name: str
    argv: list[str] | None = None            # a command, or None for a built-in check
    required: bool = True                    # False: a failure is reported but doesn't stop the run
    cwd: Path | None = None
    skip: str | None = None                  # decided when planning: why this step won't run
    blocked: str | None = None               # required but can't start: what to install
    after: tuple[str, ...] = ()              # steps that must have finished OK first
    builtin: Callable[[], tuple[int, str]] | None = None
    results: Path | None = None              # the hypotheses file this step writes (eval steps)
    keep: tuple[int, int] = (20, 40)         # SUMMARY shows this many first / last lines of the log
    pick: tuple[str, ...] = ()               # if it finished OK, SUMMARY shows only lines starting with these


@dataclass
class Have:
    """What this computer has, looked up once (tests pass their own)."""
    torch: bool
    xhtr: bool
    node: bool
    js_modules: bool
    device: str
    xhtr_python: str | None = None   # v0.30.0: the interpreter the xournalpp-htr steps run with (None: this one)

    @classmethod
    def detect(cls, device: str = "auto", xhtr_python: str | None = None) -> "Have":
        torch = importlib.util.find_spec("torch") is not None
        if device == "auto":
            device = "cpu"
            if torch:
                try:
                    import torch as t
                    from .devicecheck import resolve_device
                    device = resolve_device(t, "auto")   # v0.46.2: the CPU on macOS below 15
                except Exception:
                    pass
        if xhtr_python is None and venv_python(XHTR_VENV).exists():
            xhtr_python = str(venv_python(XHTR_VENV))
        if xhtr_python is not None:
            # absolute, but symlinks NOT resolved: a venv's bin/python is a link to the base interpreter,
            # and following it would run outside the venv (without xournalpp_htr)
            xhtr_python = os.path.abspath(xhtr_python)
            xhtr = xhtr_installed_in(xhtr_python)
        else:
            try:
                from importlib.metadata import version
                xhtr = bool(version("xournalpp_htr"))
            except Exception:
                xhtr = False
        modules = JS_DIR / "node_modules"
        return cls(torch=torch, xhtr=xhtr, node=shutil.which("node") is not None,
                   js_modules=(modules / "onnxruntime-node").is_dir() and (modules / "onnxruntime-web").is_dir(),
                   device=device, xhtr_python=xhtr_python)


def plan(args, have: Have) -> list[Step]:
    out = Path(args.out)
    data, splits = str(args.iamondb), str(args.splits or args.iamondb)
    src = ["--iamondb", data, "--splits", splits]
    res = out / "results"
    model_dir, synth_dir, synth_model = out / "models" / "run1", out / "data" / "synth", out / "models" / "synth"
    model, int8 = model_dir / "model.onnx", model_dir / "model.int8.onnx"
    mm = ["--model-module", args.model_module]
    train_flags = ["--device", have.device, "--epochs", str(args.epochs), *mm]
    no_torch = None if have.torch else "PyTorch is not installed: pip install -r requirements-train.txt"
    no_xhtr = (None if have.xhtr else
               f"xournalpp_htr not installed in {have.xhtr_python} (optional; its own environment: {XHTR_SETUP})"
               if have.xhtr_python else
               f"xournalpp_htr not installed (optional; its own environment on Python 3.11/3.12: {XHTR_SETUP})")
    xpy = [have.xhtr_python, "-m", "trilium_hwr"] if have.xhtr_python else PY
    no_js = (None if have.node and have.js_modules else
             "node not found (optional; Node 18+)" if not have.node else
             "js/node_modules missing (optional: cd js && npm ci)")
    jobs = ["--jobs", str(args.jobs)]

    def ev(name, *flags, results, required=True, skip=None, after=(), py=PY):
        return Step(name, [*py, "eval", *flags, *jobs, "--out", str(res / results)], required=required,
                    skip=skip, after=after, results=res / results)

    # v0.33.0: on BRUSH written out by brush-as-iamondb, the test lines mostly repeat training texts
    # (92.1%, 2026-12-13), so the line evals also print the unseen-text subset beside the full score.
    novel = ["--novel-text-only"] if (Path(data) / "BRUSH-AS-IAMONDB.json").exists() else []
    # v0.34.0: every test-part eval also prints 95% bootstrap intervals (by writer on brush-as-iamondb), and
    # the trained model is compared with tesseract-line on the same lines (paired interval). Decided
    # 2026-12-13, before any model test number existed.
    ci = ["--ci"]
    writers = Path(data) / "original-xml-part"
    steps = [
        Step("doctor", [*PY, "doctor", *src]),
        Step("iamondb-check", [*PY, "iamondb-check", "--root", data, "--splits", splits,
                               *(["--writers", str(writers)] if writers.is_dir() else []),
                               "--render", "3", "--out", str(out / "renders")]),
        Step("features-check", [*PY, "features-check", *src, "--part", "train", "--augment-preview", "6",
                                "--preview-out", str(out / "augment-preview")]),
        # v0.28.0: training on this device works, gives the CPU's numbers, and how long an epoch takes
        Step("device-check", [*PY, "device-check", *src, "--device", have.device, *mm], blocked=no_torch,
             pick=DEVICE_LINES),
        ev("eval-tesseract-line", "--baseline", "tesseract-line", *src, "--part", "test", *novel, *ci,
           results="tesseract-line-test.jsonl"),
        ev("eval-tesseract-page", "--baseline", "tesseract-page", *src, "--part", "test", *ci,
           results="tesseract-page-test.jsonl"),
        ev("xhtr-exact-20", "--baseline", "xournalpp-htr", *src, "--part", "test", "--limit", "20", "--xhtr-exact",
           results="xhtr-exact-20.jsonl", required=False, skip=no_xhtr, py=xpy),
        ev("xhtr-20", "--baseline", "xournalpp-htr", *src, "--part", "test", "--limit", "20",
           results="xhtr-20.jsonl", required=False, skip=no_xhtr, py=xpy),
        Step("xhtr-parity", required=False, skip=no_xhtr, after=("xhtr-exact-20", "xhtr-20"),
             builtin=lambda: parity(res / "xhtr-exact-20.jsonl", res / "xhtr-20.jsonl")),
        ev("eval-xhtr", "--baseline", "xournalpp-htr", *src, "--part", "test",
           results="xhtr-test.jsonl", required=False, skip=no_xhtr, py=xpy),
    ]
    init = []
    if args.pretrain:
        steps += [
            Step("synth", [*PY, "synth", "--out", str(synth_dir), "--writers", "100", "--lines-per-writer", "200",
                           "--notes", "0"]),
            Step("train-synth", [*PY, "train", "--iamondb", str(synth_dir), "--splits", str(synth_dir),
                                 "--out", str(synth_model), *train_flags], blocked=no_torch, pick=TRAIN_LINES),
            Step("doctor-init", [*PY, "doctor", "--init", str(synth_model), *mm]),
        ]
        init = ["--init", str(synth_model)]
    steps += [
        Step("train", [*PY, "train", *src, "--out", str(model_dir), *train_flags, *init], blocked=no_torch,
             pick=TRAIN_LINES),
        ev("eval-model", "--model", str(model), *src, "--part", "test", *novel, *ci, results="model-test.jsonl"),
        Step("compare-model-tesseract", [*PY, "compare", str(res / "model-test.jsonl"),
                                         str(res / "tesseract-line-test.jsonl"), *novel, "--iamondb", data, "--splits", splits],
             required=False, after=("eval-model", "eval-tesseract-line")),
        Step("bench", [*PY, "bench", str(model), "--int8"]),
        ev("eval-model-int8", "--model", str(int8), *src, "--part", "test", *novel, *ci,
           results="model-int8-test.jsonl"),
        Step("js-fixture", [*PY, "js-fixture", str(model), "--int8", "--out", str(out / "js-check"), *src,
                            "--part", "test"], required=False, skip=no_js),
        Step("ort-check", ["node", "ort-check.mjs", str((out / "js-check").resolve())], cwd=JS_DIR,
             required=False, skip=no_js, after=("js-fixture",)),
        Step("bundle-check", ["node", "bundle-check.mjs", str((out / "js-check").resolve())], cwd=JS_DIR,
             required=False, skip=no_js, after=("js-fixture",)),
    ]
    if args.brush:
        brush = str(args.brush)
        steps += [
            Step("brush-check", [*PY, "brush-check", "--root", brush, "--charset",
                                 str(model_dir / "model.charset.json"), "--render", "3",
                                 "--out", str(out / "renders-brush")], required=False),
            ev("eval-model-brush", "--model", str(model), "--brush", brush, results="model-brush.jsonl",
               required=False, after=("brush-check",)),
            ev("eval-tesseract-brush", "--baseline", "tesseract-line", "--brush", brush,
               results="tesseract-line-brush.jsonl", required=False, after=("brush-check",)),
        ]
    if getattr(args, "stride4", False):
        # v0.29.0: the same recogniser at frame stride 4, from scratch, same data, device and epochs as
        # `train`. Last, so every main result exists first; optional, so a failure here costs nothing else.
        # Stride is chosen on val1 (eval.md). Both models are then scored by `eval --part val1`, which
        # scores every listed line: train's own val CER leaves out lines too short for CTC at its stride,
        # and stride 4 may leave out more, so those two numbers could be on different lines.
        s4_dir = out / "models" / "stride4"
        steps += [
            Step("train-stride4", [*PY, "train", *src, "--out", str(s4_dir), "--device", have.device,
                                   "--epochs", str(args.epochs), "--model-module", STRIDE4_MODEL_MODULE],
                 required=False, blocked=no_torch, pick=TRAIN_LINES),
            ev("eval-model-val1", "--model", str(model), *src, "--part", "val1", results="model-val1.jsonl",
               required=False),
            ev("eval-stride4-val1", "--model", str(s4_dir / "model.onnx"), *src, "--part", "val1",
               results="stride4-val1.jsonl", required=False, after=("train-stride4",)),
        ]
    return steps


def stride4_conflict(args) -> str | None:
    """--stride4 compares the default recogniser at stride 2 (train) with stride 4 (train-stride4), both
    from scratch, so it can't be combined with --pretrain or another --model-module."""
    if not getattr(args, "stride4", False):
        return None
    if args.pretrain:
        return ("--stride4 and --pretrain can't be combined in one run: each comparison changes one thing "
                "at a time (the synthetic checkpoint is stride 2 anyway). Run them in separate --out folders.")
    if args.model_module != DEFAULT_MODEL_MODULE:
        return (f"--stride4 compares {DEFAULT_MODEL_MODULE} at stride 2 and 4; it can't be combined with "
                f"--model-module {args.model_module}")
    return None


def brush_conflict(args) -> str | None:
    """v0.32.1: --brush scores the WHOLE of BRUSH as a held-out set. When --iamondb is a `brush-as-iamondb`
    folder, 135 of those writers are in training, so that score would be contaminated: refuse it. The
    writer-disjoint BRUSH test part is already the main test (steps eval-model / eval-tesseract-*)."""
    if getattr(args, "brush", None) and (Path(args.iamondb) / "BRUSH-AS-IAMONDB.json").exists():
        return (f"--brush can't be used when --iamondb {args.iamondb} is BRUSH written out by brush-as-iamondb: "
                "its training writers would be scored as if unseen. The BRUSH test writers are already the test "
                "part of this run; drop --brush.")
    return None


def parity(a: Path, b: Path) -> tuple[int, str]:
    """xournalpp-htr: their own compute_predictions (--xhtr-exact) vs our adapter's loop on the same
    20 lines. Same models, so the hypotheses should be identical."""
    _, ra = evaluate.read_results(a)
    _, rb = evaluate.read_results(b)
    ha, hb = {r.id: r.hyp for r in ra}, {r.id: r.hyp for r in rb}
    # v0.30.0: a line that failed on either side proves nothing (two empty outputs are not "the same")
    failed = sorted({r.id for r in ra if r.error} | {r.id for r in rb if r.error})
    ids = sorted(set(ha) | set(hb))
    differ = [i for i in ids if i not in failed and ha.get(i) != hb.get(i)]
    text = [f"xournalpp-htr parity: {len(ids) - len(differ) - len(failed)}/{len(ids)} lines give the same hypothesis "
            f"(--xhtr-exact vs the adapter's loop)" + (f"; {len(failed)} failed on a side, not compared" if failed else "")]
    for i in differ[:5]:
        text.append(f"  differs {i}: exact {ha.get(i)!r} / adapter {hb.get(i)!r}")
    return (0 if ids and not differ and not failed else 1), "\n".join(text)


def _process(step: Step, log) -> int:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(step.argv, cwd=step.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        raise


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _describe(step: Step) -> str:
    if step.builtin:
        return "(built-in check)"
    return " ".join(step.argv).replace(" ".join(PY), "python -m trilium_hwr") + (
        f"   [in {step.cwd}]" if step.cwd else "")


def show_plan(steps: list[Step]) -> str:
    lines = []
    for n, s in enumerate(steps, 1):
        tag = "SKIP" if s.skip else "BLOCKED" if s.blocked else "run " if s.required else "opt "
        lines.append(f"{n:02d} {tag} {s.name}: " + (s.skip or s.blocked or _describe(s)))
    return "\n".join(lines)


def execute(steps: list[Step], out: Path, args_record: dict, resume: bool,
            runner: Callable[[Step, object], int] = _process) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    state_path = out / STATE
    state = json.loads(state_path.read_text(encoding="utf-8")) if resume and state_path.exists() else {}
    state.setdefault("started", _now())
    state["args"] = args_record
    state.setdefault("steps", {})
    status = state["steps"]
    stopped = None
    for n, step in enumerate(steps, 1):
        if resume and status.get(step.name, {}).get("status") == "ok":
            print(f"\n=== {n:02d} {step.name}: done in an earlier run, not run again")
            continue
        missing = [a for a in step.after if status.get(a, {}).get("status") != "ok"]
        if step.skip or missing:
            why = step.skip or f"needs {', '.join(missing)} to finish OK first"
            status[step.name] = {"status": "skipped", "why": why}
            print(f"\n=== {n:02d} {step.name}: SKIPPED ({why})")
            continue
        log_path = out / "logs" / f"{n:02d}-{step.name}.log"
        print(f"\n=== {n:02d} {step.name}: {_describe(step) if not step.blocked else step.blocked}", flush=True)
        t0 = datetime.datetime.now()
        # a resumed training step keeps its earlier log (epochs before the stop) and appends to it
        again = resume and step.name in TRAIN_STEPS and log_path.exists()
        with log_path.open("a" if again else "w", encoding="utf-8") as log:
            log.write(f"# --- resumed {_now()} ---\n" if again else f"# {_describe(step)}\n")
            try:
                if step.blocked:
                    code = 2
                    print(step.blocked)
                    log.write(step.blocked + "\n")
                elif step.builtin:
                    code, text = step.builtin()
                    print(text)
                    log.write(text + "\n")
                else:
                    if resume and step.name in TRAIN_STEPS and step.argv and "--resume" not in step.argv:
                        # v0.27.0: a stop inside training continues from the last finished epoch, not epoch 1
                        step.argv = [*step.argv, "--resume"]
                    code = runner(step, log)
            except KeyboardInterrupt:
                code = 130
                log.write("interrupted\n")
            except Exception as e:  # e.g. the command itself not found
                code = 2
                print(f"{type(e).__name__}: {e}")
                log.write(f"{type(e).__name__}: {e}\n")
        secs = (datetime.datetime.now() - t0).total_seconds()
        ok = code == 0
        status[step.name] = {"status": "ok" if ok else "failed", "exit": code, "seconds": round(secs, 1),
                             "log": str(log_path.relative_to(out))}
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        if not ok and (step.required or code == 130):
            stopped = step.name
            break
    state["finished" if not stopped else "stopped"] = _now()
    state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    text = summary(steps, out, state, stopped)
    (out / SUMMARY).write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    if stopped:
        print(f"\nSTOPPED at {stopped}. Fix what {status[stopped].get('log')} says, then run the same command "
              f"again with --resume (finished steps are kept).")
        return 1
    return 0


def _clip(text: str, head: int, tail: int) -> str:
    lines = text.rstrip("\n").split("\n")
    if len(lines) <= head + tail:
        return "\n".join(lines)
    return "\n".join(lines[:head] + [f"   ... {len(lines) - head - tail} lines, full text in the log ..."]
                     + lines[-tail:])


def glance(steps: list[Step], status: dict) -> list[str]:
    """One row per finished eval: read back from its saved hypotheses with eval's own scorer."""
    rows = []
    for s in steps:
        if not s.results or status.get(s.name, {}).get("status") != "ok" or not s.results.exists():
            continue
        meta, results = evaluate.read_results(s.results)
        data = meta.get("data", {})
        unit = "pages" if meta.get("unit") == "page" else "lines"
        row = f"  {s.name:<22} {data.get('set', '?')} {data.get('part', 'all'):<5} {unit} {len(results):>5}"
        errors = sum(1 for r in results if r.error)
        if evaluate.all_failed(results):   # v0.30.0: never shown as a CER of 1.0
            rows.append(row + f"  EVERY {unit[:-1].upper()} FAILED, not a score ({evaluate.first_error(results)})")
            continue
        scored, hits = evaluate.score_results(results), evaluate.hit_rate_by_group(results)
        if scored:
            row += f"  CER {scored['cer']:.4f}  WER {scored['wer']:.4f}"
        else:
            row += "  NOT SCORED (score.py unavailable)"
        if hits:
            row += f"  hit-rate {hits['rate']:.1%}"
        if meta.get("limit"):
            row += f"  (first {meta['limit']} only)"
        if errors:
            row += f"  ({errors} failed, scored as empty)"
        rows.append(row)
    return rows


def summary(steps: list[Step], out: Path, state: dict, stopped: str | None) -> str:
    status = state["steps"]
    args = state.get("args", {})
    data = Path(args.get("iamondb", ""))
    lines = [f"== trilium_hwr {__version__} run - paste this whole block into the issue or PR ==",
             f"folder: {out}  started {state.get('started')}  "
             + (f"STOPPED at {stopped} {state.get('stopped')}" if stopped else f"finished {state.get('finished')}"),
             f"machine: {platform.platform()}  python {platform.python_version()}",
             "args: " + "  ".join(f"{k}={v}" for k, v in args.items())]
    if (data / "SYNTHETIC.json").exists():
        lines.append("SYNTHETIC DATA (Hershey font strokes): a pipeline check, never a result")
    lines.append("steps:")
    for n, s in enumerate(steps, 1):
        st = status.get(s.name)
        if not st:
            lines.append(f"  {n:02d} {s.name:<22} not reached")
            continue
        extra = (f"  {st['seconds']:.0f} s" if "seconds" in st else "") + (f"  exit {st['exit']}" if st.get("exit") else "")
        lines.append(f"  {n:02d} {s.name:<22} {st['status']}{extra}" + (f"  ({st['why']})" if st.get("why") else "")
                     + ("" if s.required else "  [optional]"))
    if any(s.name == "train-stride4" for s in steps):
        lines.append("stride 2 vs 4: compare eval-model-val1 with eval-stride4-val1 below (same val1 lines, "
                     "eval's scorer; the lower CER wins; the test part is never used to choose)")
    rows = glance(steps, status)
    if rows:
        lines.append("results at a glance (strict CER / WER / search hit-rate, scored from the saved hypotheses):")
        lines += rows
    for n, s in enumerate(steps, 1):
        st = status.get(s.name, {})
        log = out / st["log"] if st.get("log") else None
        if log and log.exists():
            body = log.read_text(encoding="utf-8").split("\n", 1)[-1]  # drop the "# command" line
            if s.pick and st.get("status") == "ok":
                body = "\n".join(l for l in body.split("\n") if l.startswith(s.pick))
            lines.append(f"-- {n:02d} {s.name} ({st['log']}) --")
            lines.append(_clip(body, *s.keep))
    lines.append("== end ==")
    return "\n".join(lines)


def cmd_run(args, have: Have | None = None, runner=_process) -> int:
    out = Path(args.out)
    if not Path(args.iamondb).is_dir():
        print(f"{args.iamondb} is not a folder (unpack IAM-OnDB there first; `doctor --iamondb` says what's missing)")
        return 2
    conflict = stride4_conflict(args) or brush_conflict(args)
    if conflict:
        print(conflict)
        return 2
    have = have or Have.detect(args.device, getattr(args, "xhtr_python", None))
    steps = plan(args, have)
    record = {k: getattr(args, k) for k in ("iamondb", "splits", "model_module", "pretrain", "epochs", "brush")}
    record["stride4"] = bool(getattr(args, "stride4", False))
    record["splits"] = record["splits"] or record["iamondb"]
    record["device"] = have.device
    record["xhtr_python"] = have.xhtr_python   # recorded, not pinned: it decides where xournalpp-htr runs, not what it scores
    print(f"trilium_hwr {__version__} run -> {out}  ({len(steps)} steps; device {have.device}"
          + (f"; xournalpp-htr with {have.xhtr_python}" if have.xhtr_python else "") + ")")
    print(show_plan(steps))
    if args.dry_run:
        print("dry run: nothing was run or written")
        return 0
    state_path = out / STATE
    if state_path.exists():
        if not args.resume:
            print(f"{out} holds an earlier run: add --resume to continue it, or choose a new --out")
            return 2
        old = json.loads(state_path.read_text(encoding="utf-8")).get("args", {})
        changed = [k for k in PINNED if k in old and old[k] != record[k]]
        if changed:
            print("cannot resume: " + ", ".join(f"{k} was {old[k]!r}, now {record[k]!r}" for k in changed)
                  + " (the numbers would mix two runs; use a new --out)")
            return 2
    elif args.resume:
        print(f"nothing to resume in {out}: starting a new run")
    return execute(steps, out, record, args.resume, runner)
