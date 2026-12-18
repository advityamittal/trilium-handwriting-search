"""`device-check`: does training work on this device, does it compute the same numbers as the CPU, and
how long will an epoch take? (v0.28.0)

  python -m trilium_hwr device-check [--device auto] [--iamondb DIR --splits DIR] [--model-module ...]

The Mac run trains on Apple's GPU (mps) when it's there. Whether PyTorch's LSTM and CTC loss work on
mps for this model, and how fast, can only be seen on the Mac. This answers it in about a minute,
before the hours-long training step, instead of during it:

1. Same numbers: one batch through the model on the device (the fast path, model._bilstm_padded)
   and through a copy on the CPU with packed sequences (the reference path), same weights, dropout
   off. Compares the CTC loss and every gradient. A mismatch stops `run` with the advice to train on
   the CPU.
2. Speed: training steps on the device as `train` does them (forward, CTC loss, backward, gradient
   clipping, Adam), after one warm-up step. With --with-packed also the old packed path, for
   comparison.
3. Estimate: with --iamondb, the real training lines in train's length-grouped batches; the cost
   per padded frame measured in step 2 times every batch's padded size. Training steps only (each
   epoch also has a validation pass). An estimate, printed as one.

Without --iamondb it uses random features at lengths like IAM-OnDB lines are expected to have
(760-960 points, an assumption, said so in the output) and random labels: enough for steps 1 and 2.
Nothing here measures recognition quality.
"""
from __future__ import annotations

import copy
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from . import __version__

LOSS_RTOL = 1e-3      # relative difference in the batch's CTC loss, device vs CPU reference
GRAD_RTOL = 1e-2      # per parameter: max |g_dev - g_cpu| / max |g_cpu|
REFERENCE_LINES = 8   # the CPU packed reference is slow (no fused kernel); a few lines are enough


def resolve_device(torch, device: str, system=None, mac_ver=None) -> str:
    """`auto`: mps when PyTorch can use it, except on macOS below 15, where torch 2.15's MPS reported
    "available" and then crashed (doctor.MPS_MIN_MACOS; v0.46.2). Any other value is used as given."""
    if device != "auto":
        return device
    from .doctor import macos_too_old_for_mps
    try:
        if torch.backends.mps.is_available() and macos_too_old_for_mps(system or platform.system,
                                                                       mac_ver or platform.mac_ver) is None:
            return "mps"
    except Exception:
        pass
    return "cpu"


def _sync(torch, device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def random_batches(num_classes: int, batch_size: int, n_batches: int, seed: int = 0):
    """Random stand-in lines: (dx, dy small, pen_up 0/1), 760-960 points, labels of ~1 character per
    26 points (the synthetic-ink rate features-check prints). Assumed lengths, not measured ones."""
    from .dataset import Example
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_batches):
        lines = []
        for i in range(batch_size):
            t = int(rng.integers(760, 961))
            x = np.zeros((t, 3), np.float32)
            x[:, :2] = rng.normal(0, 0.05, size=(t, 2))
            x[:, 2] = (rng.random(t) < 0.03).astype(np.float32)
            y = rng.integers(1, num_classes, size=max(1, t // 26)).tolist()
            lines.append(Example(id=f"random-{b}-{i}", text="", x=x, y=y))
        out.append(lines)
    return out


def _loss_and_grads(torch, model, batch: dict, device: str):
    from .charset import BLANK
    from .train import _tensors
    ctc = torch.nn.CTCLoss(blank=BLANK, reduction="mean", zero_infinity=True)   # as train.fit
    b = _tensors(torch, batch, device)
    model.zero_grad()
    log_probs, out_len = model(b["x"], b["x_len"])
    loss = ctc(log_probs.transpose(0, 1), b["y"], out_len, b["y_len"])
    loss.backward()
    grads = {n: p.grad.detach().to("cpu").clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.detach().to("cpu")), grads


def compare(torch, model, lines, device: str) -> dict:
    """Device + padded path vs CPU + packed path, same weights, eval mode (no dropout)."""
    from .dataset import pad_batch
    batch = pad_batch(lines[:REFERENCE_LINES])
    ref = copy.deepcopy(model).to("cpu").eval()
    ref.rnn_impl = "packed"
    dev = copy.deepcopy(model).to(device).eval()
    dev.rnn_impl = "padded"
    ref_loss, ref_g = _loss_and_grads(torch, ref, batch, "cpu")
    dev_loss, dev_g = _loss_and_grads(torch, dev, batch, device)
    loss_rel = abs(dev_loss - ref_loss) / max(abs(ref_loss), 1e-12)
    worst, worst_name = 0.0, ""
    for name, g in ref_g.items():
        d = dev_g.get(name)
        if d is None:
            return {"ok": False, "loss_ref": ref_loss, "loss_dev": dev_loss, "loss_rel": loss_rel,
                    "grad_rel": float("inf"), "grad_worst": f"{name} (no gradient on {device})"}
        rel = float((d - g).abs().max() / g.abs().max().clamp(min=1e-12))
        if not rel <= worst:      # also catches NaN
            worst, worst_name = rel, name
    ok = loss_rel <= LOSS_RTOL and worst <= GRAD_RTOL
    return {"ok": ok, "loss_ref": ref_loss, "loss_dev": dev_loss, "loss_rel": loss_rel,
            "grad_rel": worst, "grad_worst": worst_name}


def time_steps(torch, model, batches, device: str, impl: str, steps: int, lr: float = 3e-3, clip: float = 5.0) -> list[float]:
    """Seconds per training step (forward, CTC, backward, clip, Adam), one warm-up step first."""
    from .charset import BLANK
    from .dataset import pad_batch
    from .train import _tensors
    m = copy.deepcopy(model).to(device).train()
    m.rnn_impl = impl
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    ctc = torch.nn.CTCLoss(blank=BLANK, reduction="mean", zero_infinity=True)
    seconds = []
    for k in range(steps + 1):
        lines = batches[k % len(batches)]
        b = _tensors(torch, pad_batch(lines), device)
        _sync(torch, device)
        t0 = time.perf_counter()
        log_probs, out_len = m(b["x"], b["x_len"])
        loss = ctc(log_probs.transpose(0, 1), b["y"], out_len, b["y_len"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        opt.step()
        _sync(torch, device)
        if k:
            seconds.append(time.perf_counter() - t0)
    return seconds


def padded_cells(lines) -> int:
    return len(lines) * max(len(e.x) for e in lines)


def _fmt_duration(s: float) -> str:
    if s < 10:
        return f"{s:.1f} s"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def cmd_device_check(args) -> int:
    from .train import _torch, load_factory
    try:
        torch = _torch()
    except Exception as e:
        print(f"cannot start: {e}")
        return 2
    device = resolve_device(torch, args.device)
    try:
        factory = load_factory(args.model_module)
    except (ValueError, ImportError, AttributeError) as e:
        print(f"cannot start: {e}")
        return 2

    all_batches, source = None, ""
    if args.iamondb:
        from . import evaluate
        from .charset import Charset
        from .dataset import length_batches, make_examples
        try:
            items, _ = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits or args.iamondb), "train")
        except (evaluate.DataError, FileNotFoundError, ValueError) as e:
            print(f"cannot start: {e}")
            return 2
        charset = Charset.from_texts(i.text for i in items)
        torch.manual_seed(args.seed)
        model = factory(charset.num_classes, 3)
        stride = getattr(model, "frame_stride", 1)
        examples, _ = make_examples([(i.id, i.text, i.strokes) for i in items], charset, frame_stride=stride)
        if not examples:
            print("cannot start: no usable training lines")
            return 2
        order = length_batches([len(e.x) for e in examples], args.batch_size, seed=args.seed + 1)
        all_batches = [[examples[i] for i in idx] for idx in order]
        full = [b for b in all_batches if len(b) == args.batch_size] or all_batches
        by_size = sorted(full, key=padded_cells)
        # the median-sized batch and the largest one (most memory, slowest step)
        sample = [by_size[len(by_size) // 2], by_size[-1]]
        source = (f"train part of {args.iamondb}: {len(examples)} lines in {len(all_batches)} batches of {args.batch_size}; "
                  f"timed on the median and the largest batch")
    else:
        torch.manual_seed(args.seed)
        model = factory(80, 3)
        sample = random_batches(80, args.batch_size, 2, seed=args.seed)
        source = (f"random stand-in lines, {args.batch_size} per batch, 760-960 points each "
                  "(ASSUMED IAM-OnDB-like lengths, not measured; pass --iamondb for the real ones)")

    params = sum(p.numel() for p in model.parameters())
    print(f"trilium_hwr {__version__} device-check  torch {torch.__version__}  device {device}  "
          f"model {args.model_module} ({params:,} parameters)")
    print(f"batches: {source}")
    frames = [len(e.x) for e in sample[0]]
    print(f"first timed batch: {len(sample[0])} lines, {min(frames)}-{max(frames)} input points")

    try:
        c = compare(torch, model, sample[0], device)
    except Exception as e:   # e.g. an op not implemented on this device
        print(f"FAILED on {device}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        print(f"device-check: FAILED -- train on the CPU instead (`run --device cpu` with a new --out)")
        return 1
    print(f"same numbers as the CPU reference (packed, {REFERENCE_LINES} lines, dropout off): "
          f"loss {c['loss_dev']:.6f} vs {c['loss_ref']:.6f} (rel diff {c['loss_rel']:.1e}, limit {LOSS_RTOL:.0e}); "
          f"worst gradient rel diff {c['grad_rel']:.1e} ({c['grad_worst']}, limit {GRAD_RTOL:.0e}): "
          f"{'OK' if c['ok'] else 'MISMATCH'}")
    if not c["ok"]:
        print(f"device-check: MISMATCH -- {device} does not compute the same training numbers as the CPU; "
              f"train on the CPU instead (`run --device cpu` with a new --out)")
        return 1

    try:
        secs = time_steps(torch, model, sample, device, "padded", args.steps)
    except Exception as e:
        print(f"FAILED while training on {device}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        print(f"device-check: FAILED -- train on the CPU instead (`run --device cpu` with a new --out)")
        return 1
    med = statistics.median(secs)
    print(f"speed on {device}: {med:.2f} s per training step (median of {len(secs)} after a warm-up; "
          f"forward, CTC, backward, clip, Adam)")
    if args.with_packed:
        p = time_steps(torch, model, sample[:1], device, "packed", 1)
        print(f"  the v0.27.0 packed path on {device}: {p[0]:.2f} s per step (1 step, first batch) -> "
              f"{p[0] / secs[0]:.1f}x the padded path on the same batch")
    if all_batches is not None:
        timed_cells = [padded_cells(sample[k % len(sample)]) for k in range(1, len(secs) + 1)]
        per_cell = sum(secs) / sum(timed_cells)
        epoch = per_cell * sum(padded_cells(b) for b in all_batches)
        print(f"estimate: ~{_fmt_duration(epoch)} of training steps per epoch on {device} "
              f"({len(all_batches)} batches; scaled by padded size; plus a validation pass per epoch); "
              f"50 epochs at most ~{_fmt_duration(50 * epoch)} (early stopping usually ends sooner)")
    print("device-check: OK")
    return 0


def add_parser(sub) -> None:
    d = sub.add_parser("device-check", help="does training work on this device (mps/cpu), same numbers as the CPU, "
                                            "and how long per epoch? (~1 min; needs requirements-train.txt)")
    d.add_argument("--device", default="auto", help="auto (mps if available and macOS 15+, else cpu), cpu, mps, cuda")
    d.add_argument("--iamondb", help="IAM-OnDB root: time real training batches and estimate an epoch")
    d.add_argument("--splits", help="folder holding IAM-OnDB's task lists (default: the --iamondb folder)")
    d.add_argument("--model-module", default="trilium_hwr.model:build", help="as train (default: the recogniser)")
    d.add_argument("--batch-size", type=int, default=32, help="as train (default 32)")
    d.add_argument("--steps", type=int, default=3, help="timed training steps after one warm-up (default 3)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--with-packed", action="store_true",
                   help="also time the v0.27.0 packed-sequence path (slow: no fused LSTM kernel for it)")
    d.set_defaults(func=cmd_device_check)

