"""The line recogniser: a bidirectional LSTM over pen movements, trained with CTC.

(Design decision, 2026-12-10.
Options, reasons and sources: builds/trilium-handwriting-search/design-recogniser.md.)

What it reads: one text line as rows of (dx, dy, pen_up) from features.py (resampled every 0.05
line-heights, size-normalised, no timing). What it writes: per output frame, log-probabilities over
the alphabet plus the CTC blank (class 0). Greedy CTC decoding (charset.py) turns that into text.

    features (B, T, 3)
      -> Conv1d, kernel 5, stride 2, padding 2   local stroke shape; halves the frame rate
      -> ReLU, dropout
      -> 3 x bidirectional LSTM, 128 units each way (dropout between layers)
      -> Linear to C classes -> log_softmax      (B, ceil(T / 2), C)

Why this shape (option (a) in design-recogniser.md):
- Pen order is already in the data, so the model reads the movements directly (no rendering to
  pixels). The published design behind Google's on-device handwriting input (Carbune et al., 2020,
  IJDAR, "Fast multi-language LSTM-based online handwriting recognition") is the same family:
  stroke features -> stacked BiLSTM -> CTC.
- Line-level: no word detector and no word list, unlike Xournal++'s recogniser (our baseline).
- Small: about 1.0 M parameters, 4.25 MB as fp32 ONNX and about 1.0 MB as int8 (`bench --int8`,
  measured 2026-12-10 on untrained weights; the size doesn't depend on training), so Trilium can
  lazy-load it. The int8 file needs constant folding first (onnx_model.constant_fold): the
  exporter feeds the LSTM weights through Slice/Concat nodes, which the quantiser would skip.
- The frame stride of 2 (FRAME_STRIDE): one output frame per two input points. Synthetic ink has
  ~26 points per character at the 0.05 step (`features-check`), so 2 leaves ~13 frames per
  character, far above what CTC needs, and halves the LSTM's work. Kernel 5 with padding 2 means
  every output frame sees its neighbours on both sides, and the output length is exactly
  ceil(T / 2). `features-check` prints how many real lines would be too short at strides 1, 2, 4.

Input scale (ModelConfig.input_scale): dx and dy arrive as ~0.05 per resampled step while pen_up
is 0 or 1, so the movements start out tiny next to the pen lifts. input_scale multiplies dx, dy
(not pen_up) by a fixed number inside the model, so the exported model takes the same features.
Default 20 (= 1 / the 0.05 step, so a step is ~1 like a pen lift): unit-scale inputs are standard
practice, and on synthetic ink it left the all-blank start a little sooner (first val CER drop at
epoch 8 vs 11, one seed, small copy; eval.md 2026-12-10 20:17). Weak evidence; real val1 numbers
can overturn it. It did not fix the slow start: both runs sat on the same loss plateau (~3.3).

Padding: in a training batch shorter lines are padded with zero rows at the end. Padding must never
reach a real frame through the recurrence. Since v0.28.0 the BiLSTM runs each direction of each
layer as its own one-layer LSTM call on the padded batch (`_bilstm_padded`): the forward direction
reads left to right, so padding at the end comes after every real frame; the backward direction gets
each line reversed *within its own length* (padding stays at the end), and its output is reversed
back. Padded frames are then zeroed. Same weights (the nn.LSTM module and its state_dict are
unchanged), same numbers as packed sequences to fp32 rounding (tests/test_model.py), and it lets
PyTorch use its fused LSTM kernels: oneDNN on the CPU, Apple's MPSGraph LSTM on mps. Packed
sequences (`rnn_impl = "packed"`, the v0.18.0–v0.27.0 path, kept for that test) have no fast kernel
on either device in PyTorch 2.15 (aten/src/ATen/native/RNN.cpp: the packed `lstm` overload has a
cuDNN/MIOpen path and otherwise steps through time one small op at a time); measured on this
2-thread cloud box, full model, 32 lines of ~380-480 frames, forward + backward: 9.1 s packed vs
0.97 s per batch (2026-12-11, `device-check`). The convolution pads with zeros at the edges anyway,
so a padded line and the same line alone give the same output. ONNX export (train.export_onnx) runs
one whole line per call through the nn.LSTM itself (nothing to pad; same numbers, checked in
tests/test_model.py).

Use: python -m trilium_hwr train --model-module trilium_hwr.model:build ...  (the default)
`build_stride4` (v0.29.0) is the same recogniser at frame stride 4, the other candidate for the val1
comparison (`run --stride4`). Padded path, 2-thread cloud box, 1,600 synthetic lines: 39 s vs 18 s per
epoch, and about half the inference latency (README "Stride 2 or 4?").
`build_small` / `build_small_stride4` are smaller copies for quick CPU pipeline checks; not shipped.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

FRAME_STRIDE = 2


@dataclass(frozen=True)
class ModelConfig:
    conv_channels: int = 64
    hidden: int = 128          # LSTM units per direction
    layers: int = 3
    dropout: float = 0.25
    stride: int = FRAME_STRIDE
    input_scale: float = 20.0  # multiplies dx, dy (not pen_up) before the conv: 1 / the 0.05 step


class BiLstmCtc(nn.Module):
    """forward(x (B, T, F) float32, x_len (B,) int64) -> (log_probs (B, T', C), out_len (B,)),
    the contract in train.py. T' = ceil(T / stride)."""

    def __init__(self, num_classes: int, num_features: int = 3, config: ModelConfig = ModelConfig()):
        super().__init__()
        if config.stride < 1:
            raise ValueError("stride must be 1 or more")
        if config.input_scale <= 0:
            raise ValueError("input_scale must be above 0")
        self.config = config
        self.frame_stride = config.stride   # train.py / dataset.py read this
        s = config.stride
        # kernel 2s+1, padding s, stride s -> output length ceil(T / s) for every T >= 1
        self.conv = nn.Conv1d(num_features, config.conv_channels, kernel_size=2 * s + 1, stride=s, padding=s)
        self.drop = nn.Dropout(config.dropout)
        self.rnn = nn.LSTM(config.conv_channels, config.hidden, num_layers=config.layers, batch_first=True,
                           bidirectional=True, dropout=config.dropout if config.layers > 1 else 0.0)
        self.out = nn.Linear(2 * config.hidden, num_classes)
        # per-feature input scale: dx, dy (the first two features) x input_scale, the rest x 1.
        # A buffer, not a parameter: fixed, saved with the weights, exported as a constant.
        scale = torch.ones(num_features)
        scale[:min(2, num_features)] = config.input_scale
        self.register_buffer("feature_scale", scale)

    def out_lengths(self, x_len: torch.Tensor) -> torch.Tensor:
        s = self.frame_stride
        return torch.div(x_len + (s - 1), s, rounding_mode="floor")

    def forward(self, x: torch.Tensor, x_len: torch.Tensor):
        x = x * self.feature_scale                                # padding rows stay zero
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)        # (B, T', conv_channels)
        h = self.drop(torch.relu(h))
        out_len = self.out_lengths(x_len)
        frames = h.shape[1]                                       # ceil(T / stride)
        if torch.compiler.is_exporting():
            # ONNX export: one whole line per call (train._ForExport), nothing to pad
            h, _ = self.rnn(h)
        elif self.rnn_impl == "packed":
            packed = nn.utils.rnn.pack_padded_sequence(h, out_len.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.rnn(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=frames)
        else:
            h = _bilstm_padded(self.rnn, h, out_len)
        return torch.log_softmax(self.out(self.drop(h)), dim=-1), out_len

    # "padded" (v0.28.0, the default): _bilstm_padded, fused LSTM kernels. "packed": packed sequences,
    # the v0.18.0-v0.27.0 path, kept only so tests can check both give the same numbers. Not saved
    # with the weights and not part of the exported model: it changes speed, not results.
    rnn_impl = "padded"


def _reverse_within(h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each row of h (B, T, H) within its own length; frames past the length stay put.
    Applying it twice gives h back."""
    b, t, _ = h.shape
    idx = torch.arange(t, device=h.device).unsqueeze(0).expand(b, t)
    n = lengths.to(h.device).unsqueeze(1)
    rev = torch.where(idx < n, n - 1 - idx, idx)
    return h.gather(1, rev.unsqueeze(-1).expand_as(h))


def _bilstm_padded(rnn: nn.LSTM, h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """What rnn(pack_padded_sequence(h, lengths)) computes, on the padded batch h (B, T, H_in) with
    batch_first, without packing: each direction of each layer is one fused one-layer LSTM call.
    Uses the nn.LSTM's own weights; dropout between layers as nn.LSTM applies it. Frames at or past a
    line's length come out as zeros, as pad_packed_sequence gives them."""
    if not (rnn.batch_first and rnn.bidirectional and rnn.bias and rnn.proj_size == 0):
        raise ValueError("_bilstm_padded expects a batch_first, bidirectional LSTM with biases and no projections")
    b, t, _ = h.shape
    zero = h.new_zeros(1, b, rnn.hidden_size)

    def one_layer(x, layer, suffix):
        weights = [getattr(rnn, f"{n}_l{layer}{suffix}") for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
        # torch.lstm(input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first)
        return torch.lstm(x, (zero, zero), weights, True, 1, 0.0, rnn.training, False, True)[0]

    for layer in range(rnn.num_layers):
        forward = one_layer(h, layer, "")
        backward = _reverse_within(one_layer(_reverse_within(h, lengths), layer, "_reverse"), lengths)
        h = torch.cat([forward, backward], dim=-1)
        if layer < rnn.num_layers - 1 and rnn.dropout > 0:
            h = nn.functional.dropout(h, rnn.dropout, rnn.training)
    real = torch.arange(t, device=h.device).unsqueeze(0) < lengths.to(h.device).unsqueeze(1)
    return h * real.unsqueeze(-1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build(num_classes: int, num_features: int = 3) -> BiLstmCtc:
    """The recogniser we train and ship (train.py factory)."""
    return BiLstmCtc(num_classes, num_features, ModelConfig())


def build_stride4(num_classes: int, num_features: int = 3) -> BiLstmCtc:
    """The same recogniser at frame stride 4 (conv kernel 9): the candidate to compare with stride 2
    on IAM-OnDB's val1 (eval.md: "the choice between 2 and 4 is made on the Mac"). Same width and
    depth; half as many LSTM frames. Train it with `--model-module trilium_hwr.model:build_stride4`."""
    return BiLstmCtc(num_classes, num_features, ModelConfig(stride=4))


def build_small(num_classes: int, num_features: int = 3) -> BiLstmCtc:
    """A smaller copy (2 x 64 units) for quick CPU pipeline checks. Not the shipped model."""
    return BiLstmCtc(num_classes, num_features, ModelConfig(conv_channels=32, hidden=64, layers=2))


def build_small_stride4(num_classes: int, num_features: int = 3) -> BiLstmCtc:
    """The small copy at frame stride 4, for quick CPU pipeline checks. Not the shipped model."""
    return BiLstmCtc(num_classes, num_features, ModelConfig(conv_channels=32, hidden=64, layers=2, stride=4))


def describe(model: BiLstmCtc) -> str:
    c = asdict(model.config)
    return (f"BiLSTM-CTC: conv {c['conv_channels']} ch (kernel {2 * c['stride'] + 1}, stride {c['stride']}), "
            f"{c['layers']} x BiLSTM {c['hidden']} per direction, dropout {c['dropout']}, "
            f"{parameter_count(model):,} parameters")
