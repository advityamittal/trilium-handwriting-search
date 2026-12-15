"""Run any CTC line recogniser exported to ONNX, and measure its size and speed.

This is the shell a trained model drops into; it makes no choice about the model itself
(pairing item 2). The contract a model file must meet:
- input 0: float32 stroke features, shape (1, T, F) with F = len(features.FEATURES) (dx, dy,
  pen_up from features.line_features); T may be any length (a dynamic axis);
- output 0: float32 per-frame class scores, shape (1, T', C), C = charset.num_classes, blank at
  class 0 (logits or log-probabilities: greedy decoding only needs the arg-max; the beam decoder
  applies log-softmax itself, which leaves log-probabilities unchanged);
- next to it, `<model>.charset.json` from Charset.to_json() — the alphabet it was trained with.

`bench` reports what Trilium cares about ("Bundle size is very important"): file size, int8
dynamic-quantised size, and CPU latency per line at a few lengths, with the onnxruntime version.
Needs `pip install -r requirements-onnx.txt`.
"""
from __future__ import annotations

import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from .charset import Charset
from .features import DEFAULT_STEP, FEATURES, line_features
from .ink import Stroke


def _ort():
    try:
        import onnxruntime as ort
    except ImportError as e:  # optional dependency
        from .baselines import RecogniserUnavailable
        raise RecogniserUnavailable("onnxruntime is not installed: pip install -r requirements-onnx.txt") from e
    return ort


def charset_path(model: Path) -> Path:
    model = Path(model)
    return model.with_name(model.stem + ".charset.json")


def _session(model: Path, threads: int = 1):
    ort = _ort()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])


def line_confidence(scores: np.ndarray) -> float | None:
    """How sure the model is about a line: the mean over output frames of the best class's
    probability (softmax of each frame's scores, so logits and log-probabilities give the same
    number). 1.0 = every frame certain; about 1/C = guessing. It looks at the model's scores only,
    so it is the same number with greedy decoding and with the word list. None for no frames.
    Design decision, 2026-12-14: one number per line that an OCR result's `confidence` can hold,
    cheap (no second decode), the same in Python and js/recognise.mjs. It is NOT calibrated: it
    says which lines the model found hard, not the share of characters that are right."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] == 0:
        return None
    m = s.max(axis=1, keepdims=True)
    e = np.exp(s - m)
    return float(np.mean(1.0 / e.sum(axis=1)))


class OnnxCtcLine:
    """A recogniser (same interface as the baselines) backed by an ONNX CTC model."""
    name = "onnx-ctc"

    def __init__(self, model: str | Path, charset: Charset | None = None, step: float = DEFAULT_STEP,
                 threads: int = 1, decoder=None):
        self.model = Path(model)
        if charset is None:
            cs = charset_path(self.model)
            if not cs.exists():
                raise FileNotFoundError(f"{cs} not found: the model's alphabet must sit next to it")
            charset = Charset.from_json(cs.read_text(encoding="utf-8"))
        self.charset, self.step = charset, step
        self.decoder = decoder   # None: greedy; else a decode.BeamDecoder (v0.38.0, eval --decoder beam)
        self.session = _session(self.model, threads)
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        if len(inp.shape) != 3 or (isinstance(inp.shape[2], int) and inp.shape[2] != len(FEATURES)):
            raise ValueError(f"model input {inp.name} has shape {inp.shape}; expected (1, T, {len(FEATURES)})")
        self.input_name, self.output_name = inp.name, out.name
        classes = out.shape[2] if len(out.shape) == 3 else None
        if isinstance(classes, int) and classes != charset.num_classes:
            raise ValueError(f"model has {classes} output classes but the alphabet needs {charset.num_classes}")

    def scores(self, x: np.ndarray) -> np.ndarray:
        """(T, F) features -> (T', C) scores."""
        out = self.session.run([self.output_name], {self.input_name: x[None].astype(np.float32)})[0]
        return out[0]

    def recognise_line(self, strokes: list[Stroke]) -> str:
        return self.recognise_line_with_confidence(strokes)[0]

    def recognise_line_with_confidence(self, strokes: list[Stroke]) -> tuple[str, float | None, int]:
        """-> (text, confidence, frames): the text as recognise_line, line_confidence of the scores
        (None for no ink) and the number of output frames it averaged over (0 for no ink)."""
        x = line_features(strokes, step=self.step)
        if len(x) == 0:
            return "", None, 0
        scores = self.scores(x)
        if self.decoder is not None:
            text = self.decoder.decode(scores)
        else:
            text = self.charset.decode_greedy(scores.argmax(axis=-1).tolist())
        return text, line_confidence(scores), int(scores.shape[0])

    def describe(self) -> str:
        size = self.model.stat().st_size
        how = self.decoder.describe() if self.decoder is not None else "greedy decoding"
        return (f"{self.name}: {self.model.name} ({size / 1e6:.2f} MB), {self.charset.num_classes} classes, "
                f"step {self.step}, onnxruntime {_ort().__version__}, {how}")


# Which ops get int8 weights. LSTM and MatMul hold ~all of the recogniser's weights; Conv is left in
# fp32 because the input conv is tiny (~1k weights) and ConvInteger has patchier support across
# onnxruntime builds (e.g. the web one Trilium would use) than DynamicQuantizeLSTM / MatMulInteger.
INT8_OPS = ("LSTM", "MatMul")


def constant_fold(model: Path, out: Path) -> Path:
    """Fold constant subgraphs (onnxruntime's basic, standard-ONNX-only graph optimisations).

    Why: PyTorch's exporter reorders the LSTM gates with Slice/Concat on the weights, so each LSTM's
    W and R come out of Concat nodes rather than being stored weights, and the dynamic quantiser
    skips anything that isn't a stored weight. Folding turns those Concats into stored weights.
    (Found 2026-12-10 19:17: int8 4.25 -> 4.20 MB without this.)"""
    ort = _ort()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = str(out)
    ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    return Path(out)


def quantise_int8(model: Path, out: Path) -> Path:
    """Dynamic int8 quantisation of the weights (no calibration data needed): constant-fold first
    (see constant_fold), then quantise the LSTM and MatMul weights (INT8_OPS)."""
    _ort()
    import tempfile

    from onnxruntime.quantization import QuantType, quantize_dynamic
    with tempfile.TemporaryDirectory() as tmp:
        folded = constant_fold(Path(model), Path(tmp) / "folded.onnx")
        quantize_dynamic(str(folded), str(out), weight_type=QuantType.QInt8, op_types_to_quantize=list(INT8_OPS))
    if charset_path(model).exists():     # so `eval --model m.int8.onnx` finds its alphabet too
        charset_path(out).write_text(charset_path(model).read_text())
    return Path(out)


def bench(model: Path, lengths: tuple[int, ...] = (100, 400, 1000), runs: int = 20, threads: int = 1,
          seed: int = 0) -> dict:
    """Latency of one forward pass at each sequence length (random features: speed does not
    depend on the values), after 3 warm-up runs. Milliseconds."""
    sess = _session(Path(model), threads)
    name = sess.get_inputs()[0].name
    rng = np.random.default_rng(seed)
    out: dict = {"model": str(model), "bytes": Path(model).stat().st_size, "threads": threads,
                 "onnxruntime": _ort().__version__, "machine": platform.platform(),
                 "cpu_count": os.cpu_count(), "latency_ms": {}}
    for t in lengths:
        x = rng.normal(0, 0.1, size=(1, t, len(FEATURES))).astype(np.float32)
        x[..., 2] = (rng.random((1, t)) < 0.05).astype(np.float32)
        for _ in range(3):
            sess.run(None, {name: x})
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {name: x})
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        out["latency_ms"][t] = {"median": statistics.median(times), "p95": times[min(len(times) - 1, int(0.95 * len(times)))]}
    return out


def format_bench(result: dict, quantised: dict | None = None) -> str:
    lines = [f"model: {result['model']}  size {result['bytes'] / 1e6:.2f} MB"
             + (f"  int8 {quantised['bytes'] / 1e6:.2f} MB" if quantised else ""),
             f"onnxruntime {result['onnxruntime']}  threads={result['threads']}  "
             f"machine: {result['machine']} ({result['cpu_count']} cpus)"]
    for t, v in result["latency_ms"].items():
        row = f"T={t:>5} points: median {v['median']:.2f} ms  p95 {v['p95']:.2f} ms"
        if quantised:
            q = quantised["latency_ms"][t]
            row += f"   int8: median {q['median']:.2f} ms  p95 {q['p95']:.2f} ms"
        lines.append(row)
    return "\n".join(lines)
