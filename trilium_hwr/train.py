"""Training loop for a CTC line recogniser, independent of the model's design.

The model itself (pairing item 2) is any torch.nn.Module built by a factory `build(num_classes,
num_features) -> module` whose forward is

    forward(x: float32 (B, T, F), x_len: int64 (B,)) -> (log_probs: (B, T', C), out_len: int64 (B,))

with log-probabilities over C = charset.num_classes classes, blank = 0. This file only does what
every such model needs: CTC loss over length-grouped padded batches (dataset.py), Adam with
gradient clipping, a validation pass per epoch, early stopping, the best checkpoint, a per-epoch
log, a resumable end-of-epoch checkpoint (last.pt, v0.27.0), and the ONNX export that meets the contract in onnx_model.py (checked by loading it back).
Optional data augmentation (augment.py, TrainConfig.augment) changes training batches only; it is
off unless asked for, and whether to use it is part of the model design (pairing item 2).

Validation picks the best epoch by strict corpus CER (trilium_hwr/score.py); validation CTC loss is
the fallback only if the scorer is unavailable (the log says which). Needs `pip install -r requirements-train.txt`.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import score
from .augment import AugmentConfig, augment_batch
from .charset import BLANK, Charset
from .dataset import Example, length_batches, pad_batch
from .features import FEATURES


def _torch():
    try:
        import torch
    except ImportError as e:  # optional dependency
        from .baselines import RecogniserUnavailable
        raise RecogniserUnavailable("PyTorch is not installed: pip install -r requirements-train.txt") from e
    return torch


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 32
    lr: float = 3e-3          # Adam; with clip 5.0. 1e-3 before v0.18.0 (synthetic check, eval.md)
    clip: float = 5.0
    patience: int = 10         # epochs without improvement before stopping (5 before v0.18.0: the CTC plateau can last that long)
    seed: int = 0
    device: str = "cpu"        # "mps" on Apple silicon, "cuda" on NVIDIA
    augment: AugmentConfig | None = None   # None = off; training batches only, never validation


@dataclass
class EpochLog:
    epoch: int
    train_loss: float
    val_loss: float
    val_cer: float | None
    selected_by: str           # "val_cer" or "val_loss"
    best: bool
    seconds: float


def load_factory(spec: str) -> Callable:
    """'package.module:function' -> the model factory."""
    mod, _, fn = spec.partition(":")
    if not mod or not fn:
        raise ValueError(f"expected 'module:function', got {spec!r}")
    return getattr(importlib.import_module(mod), fn)


def _scorer_ready() -> bool:
    try:
        score.cer("a", "a")
        return True
    except NotImplementedError:
        return False


def _tensors(torch, batch: dict, device: str) -> dict:
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


def _check_output(log_probs, out_len, x_len, classes: int) -> None:
    if log_probs.dim() != 3 or log_probs.shape[2] != classes:
        raise ValueError(f"model returned shape {tuple(log_probs.shape)}; expected (B, T', {classes})")
    if (out_len > log_probs.shape[1]).any() or (out_len < 1).any():
        raise ValueError("model's out_len must be between 1 and T'")


def evaluate_loss_and_text(model, examples: list[Example], charset: Charset, cfg: TrainConfig) -> tuple[float, list[str]]:
    """CTC loss on the same scale as the training loss (each line's loss divided by its label
    length, averaged over lines), and the greedy transcription of every line (in input order)."""
    torch = _torch()
    ctc = torch.nn.CTCLoss(blank=BLANK, reduction="none", zero_infinity=True)
    model.eval()
    total, texts = 0.0, [""] * len(examples)
    with torch.no_grad():
        for idx in length_batches([len(e.x) for e in examples], cfg.batch_size, seed=0):
            b = _tensors(torch, pad_batch([examples[i] for i in idx]), cfg.device)
            log_probs, out_len = model(b["x"], b["x_len"])
            _check_output(log_probs, out_len, b["x_len"], charset.num_classes)
            per_line = ctc(log_probs.transpose(0, 1), b["y"], out_len, b["y_len"])
            total += float((per_line / b["y_len"].clamp(min=1)).sum())
            best = log_probs.argmax(-1).cpu().numpy()
            for row, i in enumerate(idx):
                texts[i] = charset.decode_greedy(best[row, : int(out_len[row])].tolist())
    return total / max(len(examples), 1), texts


LAST = "last.pt"   # end-of-epoch state for `train --resume` (v0.27.0)


def run_fingerprint(cfg: TrainConfig, meta: dict | None, charset: Charset, train: list[Example],
                    val: list[Example], by_cer: bool) -> dict:
    """What must be the same for a resumed run to be the same run. `epochs` is left out on purpose
    (a resume may extend a run); the version is left out (a fix between crash and resume is fine)."""
    def digest(examples: list[Example]) -> str:
        h = hashlib.sha256()
        for e in examples:
            h.update(f"{e.id}\t{e.text}\t{len(e.x)}\n".encode("utf-8"))
        return h.hexdigest()[:16]
    c = asdict(cfg)
    c.pop("epochs")
    return {"config": json.loads(json.dumps(c)),
            "meta": {k: v for k, v in (meta or {}).items() if k != "version"},
            "charset": hashlib.sha256(charset.to_json().encode("utf-8")).hexdigest()[:16],
            "train": [len(train), digest(train)], "val": [len(val), digest(val)],
            "selected_by": "val_cer" if by_cer else "val_loss"}


def _device_rng(torch, device: str):
    try:
        if device.startswith("cuda"):
            return torch.cuda.get_rng_state_all()
        if device == "mps":
            return torch.mps.get_rng_state()
    except Exception:  # an older PyTorch without it: CPU state only
        pass
    return None


def _set_device_rng(torch, device: str, state) -> None:
    if state is None:
        return
    if device.startswith("cuda"):
        torch.cuda.set_rng_state_all(state)
    elif device == "mps":
        torch.mps.set_rng_state(state)


def _save_last(torch, path: Path, state: dict) -> None:
    """Write next to it, then rename: a crash while saving leaves the previous epoch's file intact."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _differences(old: dict, new: dict, prefix: str = "") -> list[str]:
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += _differences(a, b, f"{prefix}{k}.")
        elif a != b:
            out.append(f"{prefix}{k} was {a!r}, now {b!r}")
    return out


def fit(model, train: list[Example], val: list[Example], charset: Charset, out_dir: Path,
        cfg: TrainConfig = TrainConfig(), log: Callable[[str], None] = print,
        meta: dict | None = None, resume: bool = False) -> list[EpochLog]:
    """Train until `cfg.epochs` or early stopping. Writes to out_dir: best.pt (state dict of the
    best epoch), model.charset.json, train-log.jsonl (one line per epoch), config.json (the
    TrainConfig plus `meta`: the CLI records model_module, init and version there, so a later
    `train --init` / `doctor --init` knows which architecture the checkpoint is), and last.pt
    (v0.27.0: after every epoch, the model, optimiser, early-stopping counters, history and random
    states, written atomically).

    resume=True continues from out_dir/last.pt when it is there: the epochs it holds are not trained
    again, and on the same device the result is the same as an uninterrupted run (checked on CPU in
    tests/test_train.py). It refuses (ValueError) a last.pt from another run — other data, alphabet,
    settings, model or init — naming what differs. Without last.pt it starts from epoch 1 and says so."""
    torch = _torch()
    if not train or not val:
        raise ValueError("need training and validation examples")
    out_dir = Path(out_dir)
    by_cer = _scorer_ready()
    selected_by = "val_cer" if by_cer else "val_loss"
    fingerprint = run_fingerprint(cfg, meta, charset, train, val, by_cer)
    last_path = out_dir / LAST
    saved = None
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        diff = _differences(saved["fingerprint"], fingerprint)
        if diff:
            raise ValueError(f"cannot resume from {last_path}: it is another run ({'; '.join(diff[:4])}); "
                             "use a new --out, or drop --resume to start this folder again from epoch 1")
    torch.manual_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.charset.json").write_text(charset.to_json(), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), **(meta or {})}, indent=1), encoding="utf-8")
    model.to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    ctc = torch.nn.CTCLoss(blank=BLANK, reduction="mean", zero_infinity=True)
    log(f"training on {len(train)} lines, validating on {len(val)}; best epoch chosen by {selected_by}"
        + ("" if by_cer else " (score.py unavailable)"))
    log("augmentation: " + (f"on, training batches only ({cfg.augment.describe()})" if cfg.augment else "off"))
    aug_rng = np.random.default_rng(cfg.augment.seed) if cfg.augment else None
    history: list[EpochLog] = []
    best, since_best, start = math.inf, 0, 1
    log_path = out_dir / "train-log.jsonl"
    if saved is not None:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history = [EpochLog(**row) for row in saved["history"]]
        best, since_best, start = saved["best"], saved["since_best"], saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng"])
        _set_device_rng(torch, cfg.device, saved.get("device_rng"))
        if aug_rng is not None:
            aug_rng.bit_generator.state = saved["aug_rng"]
        log(f"resuming from {last_path}: epochs 1-{saved['epoch']} kept (best {selected_by} {best:.4f}, "
            f"{since_best} epoch(s) since), continuing at epoch {start}"
            + (" (that run had already stopped early)" if saved.get("stopped") else ""))
    elif resume:
        log(f"nothing to resume in {out_dir} (no {LAST}): starting from epoch 1")
    # the log on disk always matches the state we continue from (a crash between writing the log
    # row and last.pt could leave one row more)
    log_path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in history), encoding="utf-8")
    stopped = bool(saved and saved.get("stopped"))
    for epoch in range(start, cfg.epochs + 1):
        if stopped:
            break
        t0 = time.perf_counter()
        model.train()
        losses = []
        for idx in length_batches([len(e.x) for e in train], cfg.batch_size, seed=cfg.seed + epoch):
            batch = pad_batch([train[i] for i in idx])
            if cfg.augment:
                batch["x"] = augment_batch(batch["x"], batch["x_len"], cfg.augment, aug_rng)
            b = _tensors(torch, batch, cfg.device)
            log_probs, out_len = model(b["x"], b["x_len"])
            _check_output(log_probs, out_len, b["x_len"], charset.num_classes)
            loss = ctc(log_probs.transpose(0, 1), b["y"], out_len, b["y_len"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            losses.append(loss.item())
        val_loss, texts = evaluate_loss_and_text(model, val, charset, cfg)
        val_cer = None
        if by_cer:
            val_cer = score.corpus_cer([(score.normalise(e.text), score.normalise(t)) for e, t in zip(val, texts)])
        metric = val_cer if by_cer else val_loss
        improved = metric < best
        if improved:
            best, since_best = metric, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            since_best += 1
        row = EpochLog(epoch, float(np.mean(losses)), val_loss, val_cer, selected_by, improved, time.perf_counter() - t0)
        history.append(row)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(row)) + "\n")
        stopped = since_best >= cfg.patience
        _save_last(torch, last_path, {
            "fingerprint": fingerprint, "epoch": epoch, "best": best, "since_best": since_best,
            "stopped": stopped, "history": [asdict(h) for h in history],
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "torch_rng": torch.get_rng_state(), "device_rng": _device_rng(torch, cfg.device),
            "aug_rng": aug_rng.bit_generator.state if aug_rng is not None else None})
        log(f"epoch {epoch}: train loss {row.train_loss:.4f}  val loss {val_loss:.4f}"
            + (f"  val CER {val_cer:.4f}" if val_cer is not None else "") + ("  *best" if improved else "")
            + f"  ({row.seconds:.1f} s)")
        if stopped:
            log(f"stopped early: no better {selected_by} for {cfg.patience} epochs")
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=cfg.device))
    return history


@dataclass
class WarmStart:
    copied: int                # tensors copied as they were
    remapped: int              # output-layer tensors copied row by row, by character
    carried_chars: int         # characters of the new alphabet that the checkpoint already knew
    new_chars: str             # characters only the new alphabet has (their rows keep a fresh init)


def warm_start(model, state: dict, old: Charset, new: Charset) -> WarmStart:
    """Start `model` (built for alphabet `new`) from a checkpoint `state` trained on alphabet `old`,
    e.g. pre-training on synthetic ink, then fine-tuning on IAM-OnDB (design-recogniser.md).

    Every tensor must exist in both with the same shape (same architecture), except the
    tensors whose first dimension is the number of classes (the output layer): those are copied
    row by row by character, the blank row to the blank row, so a character keeps what it learned
    even if the two alphabets list it at different positions. Characters the checkpoint never saw
    keep the model's fresh initialisation; characters only the checkpoint knew are dropped. A
    checkpoint of a different architecture is refused, naming the first tensor that doesn't fit."""
    torch = _torch()
    target = model.state_dict()
    missing = [k for k in target if k not in state]
    extra = [k for k in state if k not in target]
    if missing or extra:
        raise ValueError(f"checkpoint does not match this model: missing {missing[:3]}, unexpected {extra[:3]}")
    rows = [BLANK] + [None] * len(new.chars)
    old_index = {c: i + 1 for i, c in enumerate(old.chars)}
    for j, c in enumerate(new.chars, start=1):
        rows[j] = old_index.get(c)
    copied = remapped = 0
    merged = {}
    for k, t in target.items():
        src = state[k]
        if tuple(src.shape) == tuple(t.shape) and not (old.chars != new.chars and t.dim() >= 1
                                                       and t.shape[0] == new.num_classes
                                                       and src.shape[0] == old.num_classes):
            merged[k] = src.clone()
            copied += 1
        elif (t.dim() >= 1 and src.dim() == t.dim() and t.shape[0] == new.num_classes
              and src.shape[0] == old.num_classes and tuple(src.shape[1:]) == tuple(t.shape[1:])):
            out = t.clone()
            for j, i in enumerate(rows):
                if i is not None:
                    out[j] = src[i]
            merged[k] = out
            remapped += 1
        else:
            raise ValueError(f"checkpoint does not match this model at {k}: {tuple(src.shape)} vs {tuple(t.shape)} "
                             "(a different architecture or frame stride?)")
    with torch.no_grad():
        model.load_state_dict(merged)
    new_only = "".join(c for c in new.chars if c not in old_index)
    return WarmStart(copied, remapped, len(new.chars) - len(new_only), new_only)


def load_warm_start(model, run_dir: Path, charset: Charset) -> WarmStart:
    """`warm_start` from a finished `train` run's folder (best.pt + model.charset.json)."""
    torch = _torch()
    run_dir = Path(run_dir)
    ckpt, cs = run_dir / "best.pt", run_dir / "model.charset.json"
    for f in (ckpt, cs):
        if not f.is_file():
            raise FileNotFoundError(f"{f} not found: --init takes the --out folder of an earlier train run")
    old = Charset.from_json(cs.read_text(encoding="utf-8"))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    return warm_start(model, state, old, charset)


class _ForExport:
    """Wraps a model so its ONNX graph takes only the features (the contract in onnx_model.py):
    one line at a time, so its length is the full sequence."""

    def __new__(cls, model):
        torch = _torch()

        class Wrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                x_len = torch.full((x.shape[0],), x.shape[1], dtype=torch.int64)
                return self.inner(x, x_len)[0]

        return Wrapper(model).eval()


def export_onnx(model, charset: Charset, path: Path, opset: int = 18, example_len: int = 64) -> Path:
    """Write `path` (ONNX, dynamic sequence length) and `<stem>.charset.json` beside it, then
    load it back through OnnxCtcLine so a file that breaks the contract is caught here.

    Uses PyTorch's torch.export-based exporter (the default since PyTorch 2.9; the TorchScript
    exporter used up to v0.8.0 is deprecated). It needs onnxscript (requirements-train.txt) and
    opset 18 or later. The sequence length T is a dynamic dimension from 2 points up; a model that
    shortens the sequence (frame stride) gets an output length the exporter works out from T."""
    torch = _torch()
    from .onnx_model import OnnxCtcLine, charset_path
    try:
        import onnxscript  # noqa: F401  (the new exporter's dependency)
    except ImportError as e:
        from .baselines import RecogniserUnavailable
        raise RecogniserUnavailable("ONNX export needs onnxscript: pip install -r requirements-train.txt") from e
    if opset < 18:
        raise ValueError("the torch.export-based ONNX exporter needs opset 18 or later")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    x = torch.zeros((1, example_len, len(FEATURES)), dtype=torch.float32)
    T = torch.export.Dim("T", min=2, max=1_000_000)
    torch.onnx.export(_ForExport(model), (x,), str(path), input_names=["features"], output_names=["log_probs"],
                      dynamic_shapes=({1: T},), opset_version=opset, dynamo=True, external_data=False)
    charset_path(path).write_text(charset.to_json(), encoding="utf-8")
    OnnxCtcLine(path)  # contract check
    return path
