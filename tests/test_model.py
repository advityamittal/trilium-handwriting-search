"""The BiLSTM-CTC recogniser (trilium_hwr/model.py; design decision of 2026-12-10
rule). Plumbing and shape checks only: nothing here measures recognition quality."""
import math
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilium_hwr.__main__ import build_parser  # noqa: E402
from trilium_hwr.charset import BLANK, Charset  # noqa: E402
from trilium_hwr.model import (FRAME_STRIDE, BiLstmCtc, ModelConfig, build, build_small,  # noqa: E402
                               describe, parameter_count)


def padded(lengths, features=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(lengths), max(lengths), features, generator=g)
    for i, n in enumerate(lengths):
        x[i, n:] = 0.0          # pad_batch pads with zero rows
    return x, torch.tensor(lengths, dtype=torch.int64)


def test_contract_shapes_and_lengths():
    m = build(30).eval()
    assert m.frame_stride == FRAME_STRIDE == 2      # train.py / dataset.py read frame_stride
    x, xl = padded([101, 50, 7, 1])
    lp, ol = m(x, xl)
    assert lp.shape == (4, 51, 30)
    assert ol.tolist() == [51, 25, 4, 1]            # ceil(T / 2)
    assert ol.dtype == torch.int64
    assert torch.allclose(lp.exp().sum(-1), torch.ones(4, 51), atol=1e-5)  # log-probabilities


@pytest.mark.parametrize("stride", [1, 2, 3, 4])
def test_output_length_is_ceil_for_any_stride(stride):
    m = BiLstmCtc(5, 3, ModelConfig(conv_channels=8, hidden=8, layers=1, stride=stride)).eval()
    for t in (1, 2, 3, 7, 8, 9):
        x, xl = padded([t])
        lp, ol = m(x, xl)
        assert lp.shape[1] == ol.item() == math.ceil(t / stride)
    with pytest.raises(ValueError):
        BiLstmCtc(5, 3, ModelConfig(stride=0))


def test_padding_never_changes_a_line():
    # A line padded inside a batch gives the same output as the line alone (the backward LSTM reads
    # each line reversed within its own length; the convolution pads with zeros at the edges either way).
    m = build_small(12).eval()
    x, xl = padded([90, 41, 6])
    lp, ol = m(x, xl)
    with torch.no_grad():
        for i, n in enumerate(xl.tolist()):
            alone, _ = m(x[i:i + 1, :n], xl[i:i + 1])
            assert torch.allclose(alone[0], lp[i, : ol[i]], atol=1e-5)


def test_size_budget_is_reported_not_invented():
    # The shipped model stays around a million parameters (~4 MB fp32); bench reports the real
    # file sizes. This guards against an accidental 10x growth, not a target.
    n = parameter_count(build(80))
    assert 500_000 < n < 2_000_000
    assert parameter_count(build_small(80)) < n
    assert f"{n:,} parameters" in describe(build(80))


def test_export_matches_pytorch_at_any_length(tmp_path):
    import onnx

    from trilium_hwr.onnx_model import OnnxCtcLine
    from trilium_hwr.train import export_onnx
    cs = Charset("abc ")
    m = build(cs.num_classes).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = export_onnx(m, cs, tmp_path / "bilstm.onnx")
    graph = onnx.load(str(path)).graph
    assert [d.dim_param or d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] == [1, "T", 3]
    assert not list(tmp_path.glob("*.data"))
    rec = OnnxCtcLine(path)
    for t in (1, 2, 5, 333):
        x = np.random.default_rng(t).normal(size=(t, 3)).astype(np.float32)
        with torch.no_grad():
            want = m(torch.from_numpy(x)[None], torch.tensor([t]))[0][0].numpy()
        got = rec.scores(x)
        assert got.shape == (math.ceil(t / 2), cs.num_classes)
        assert np.allclose(got, want, atol=1e-4)


def test_it_can_learn_a_fixed_batch():
    # Overfit four short sequences: CTC loss must fall well below where it started. Checks that
    # gradients reach every layer through the per-direction LSTM calls; says nothing about handwriting.
    torch.manual_seed(0)
    cs = Charset("ab")
    m = build_small(cs.num_classes)
    x, xl = padded([40, 36, 30, 24], seed=1)
    labels = ["ab", "ba", "aab", "b"]
    y = torch.tensor([i for t in labels for i in cs.encode(t)])
    yl = torch.tensor([len(t) for t in labels])
    ctc = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        lp, ol = m(x, xl)
        loss = ctc(lp.transpose(0, 1), y, ol, yl)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_train_cli_defaults_to_this_model():
    args = build_parser().parse_args(["train", "--iamondb", "d", "--splits", "d"])
    assert args.model_module == "trilium_hwr.model:build"


def test_input_scale_multiplies_dx_dy_only():
    # input_scale is the fix tried for the slow start (2026-12-10 20:17): dx, dy x scale, pen_up x 1.
    cfg = ModelConfig(conv_channels=8, hidden=8, layers=1, input_scale=1.0)
    plain = BiLstmCtc(5, 3, cfg).eval()
    assert ModelConfig().input_scale == 20.0                       # the default since v0.17.0
    scaled = BiLstmCtc(5, 3, ModelConfig(conv_channels=8, hidden=8, layers=1, input_scale=20.0)).eval()
    scaled.load_state_dict(plain.state_dict(), strict=False)
    scaled.feature_scale.copy_(torch.tensor([20.0, 20.0, 1.0]))   # load_state_dict copied plain's ones
    assert plain.feature_scale.tolist() == [1.0, 1.0, 1.0]
    assert "feature_scale" not in dict(scaled.named_parameters())   # fixed, never trained
    x, xl = padded([9])
    x2 = x.clone()
    x2[..., :2] *= 20.0
    with torch.no_grad():
        assert torch.allclose(scaled(x, xl)[0], plain(x2, xl)[0], atol=1e-5)
    with pytest.raises(ValueError):
        BiLstmCtc(5, 3, ModelConfig(input_scale=0.0))


def test_int8_really_shrinks_the_lstm_model(tmp_path):
    # The 19:17 finding: without constant folding, int8 was 4.25 -> 4.20 MB (LSTM weights skipped).
    # Folding first must quantise the LSTM and MatMul weights; the outputs stay close on random
    # inputs (an untrained model on random rows: a plumbing check, not an accuracy number).
    import onnx

    from trilium_hwr.onnx_model import OnnxCtcLine, quantise_int8
    from trilium_hwr.train import export_onnx
    cs = Charset("abcdefghij ")
    torch.manual_seed(0)
    m = build(cs.num_classes).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp32 = export_onnx(m, cs, tmp_path / "m.onnx")
    q = quantise_int8(fp32, tmp_path / "m.int8.onnx")
    ops = {n.op_type for n in onnx.load(str(q)).graph.node}
    assert "DynamicQuantizeLSTM" in ops and "LSTM" not in ops
    assert "ConvInteger" not in ops                      # conv left in fp32 on purpose (INT8_OPS)
    assert q.stat().st_size < 0.35 * fp32.stat().st_size
    assert (tmp_path / "m.int8.charset.json").read_text() == (tmp_path / "m.charset.json").read_text()
    a, b = OnnxCtcLine(fp32), OnnxCtcLine(q)
    x = np.random.default_rng(1).normal(0, 1, size=(200, 3)).astype(np.float32)
    assert (a.scores(x).argmax(-1) == b.scores(x).argmax(-1)).mean() > 0.95


# v0.28.0: the BiLSTM runs on the padded batch, one fused LSTM call per direction per layer
# (model._bilstm_padded), instead of on packed sequences. Same weights; these check same numbers.

def _both(m, x, xl):
    out = {}
    for impl in ("packed", "padded"):
        m.rnn_impl = impl
        m.zero_grad()
        xx = x.clone().requires_grad_(True)
        lp, ol = m(xx, xl)
        # a loss that touches every real frame, ignoring padded ones (as CTC does)
        real = (torch.arange(lp.shape[1])[None] < ol[:, None]).unsqueeze(-1)
        (lp * real).pow(2).sum().backward()
        out[impl] = (lp.detach() * real, xx.grad.clone(), {n: p.grad.clone() for n, p in m.named_parameters()})
    m.rnn_impl = "padded"
    return out["packed"], out["padded"]


@pytest.mark.parametrize("builder,lengths", [(build_small, [90, 41, 6, 1]), (build, [333, 300, 17, 2])])
def test_padded_bilstm_matches_packed_outputs_and_gradients(builder, lengths):
    torch.manual_seed(3)
    m = builder(20).eval()      # eval: dropout off, so both paths compute exactly the same function
    x, xl = padded(lengths, seed=4)
    (a_out, a_gx, a_g), (b_out, b_gx, b_g) = _both(m, x, xl)
    assert torch.allclose(a_out, b_out, atol=1e-5)
    assert torch.allclose(a_gx, b_gx, atol=1e-5, rtol=1e-4)
    for name in a_g:
        scale = a_g[name].abs().max().clamp(min=1e-6)
        assert ((a_g[name] - b_g[name]).abs().max() / scale) < 1e-4, name


def test_padded_bilstm_zeroes_padding_like_pad_packed():
    from trilium_hwr.model import _bilstm_padded
    torch.manual_seed(0)
    m = build_small(9).eval()
    h = torch.randn(3, 12, m.config.conv_channels)
    lengths = torch.tensor([12, 5, 1])
    with torch.no_grad():
        out = _bilstm_padded(m.rnn, h, lengths)
    assert out.shape == (3, 12, 2 * m.config.hidden)
    assert out[1, 5:].abs().sum() == 0 and out[2, 1:].abs().sum() == 0
    assert out[1, :5].abs().sum() > 0


def test_reverse_within_length_is_its_own_inverse():
    from trilium_hwr.model import _reverse_within
    h = torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5, 1)
    r = _reverse_within(h, torch.tensor([5, 3]))
    assert r[0, :, 0].tolist() == [4, 3, 2, 1, 0]
    assert r[1, :, 0].tolist() == [7, 6, 5, 8, 9]      # first 3 reversed, padding stays put
    assert torch.equal(_reverse_within(r, torch.tensor([5, 3])), h)


def test_padded_bilstm_applies_dropout_between_layers_only_in_training():
    from trilium_hwr.model import _bilstm_padded
    torch.manual_seed(0)
    m = BiLstmCtc(5, 3, ModelConfig(conv_channels=8, hidden=8, layers=2, dropout=0.5))
    h = torch.randn(2, 7, 8)
    n = torch.tensor([7, 4])
    m.eval()
    with torch.no_grad():
        e1, e2 = _bilstm_padded(m.rnn, h, n), _bilstm_padded(m.rnn, h, n)
    assert torch.equal(e1, e2)
    m.train()
    with torch.no_grad():
        t1, t2 = _bilstm_padded(m.rnn, h, n), _bilstm_padded(m.rnn, h, n)
    assert not torch.equal(t1, t2)          # dropout between the two layers is live in training
    calls = []
    real_dropout = torch.nn.functional.dropout

    def counting(x, p, training):
        calls.append((p, training))
        return real_dropout(x, p, training)
    import trilium_hwr.model as model_module
    three = BiLstmCtc(5, 3, ModelConfig(conv_channels=8, hidden=8, layers=3, dropout=0.5)).train()
    orig = model_module.nn.functional.dropout
    model_module.nn.functional.dropout = counting
    try:
        with torch.no_grad():
            _bilstm_padded(three.rnn, h, n)
    finally:
        model_module.nn.functional.dropout = orig
    assert calls == [(0.5, True), (0.5, True)]   # after layers 1 and 2, never after the last (as nn.LSTM)


def test_rnn_impl_is_not_saved_with_the_weights():
    m = build_small(9)
    assert "rnn_impl" not in str(list(m.state_dict()))
    assert m.rnn_impl == "padded"


def test_stride4_factory_is_the_same_recogniser_at_stride_4():
    # v0.29.0: named factory for the val1 comparison (every earlier stride-4 check used a scratch factory)
    from trilium_hwr.model import build_small_stride4, build_stride4
    a, b = build(40), build_stride4(40)
    assert b.frame_stride == 4 and b.conv.kernel_size == (9,) and b.conv.stride == (4,)
    ca, cb = a.config, b.config
    assert (ca.conv_channels, ca.hidden, ca.layers, ca.dropout, ca.input_scale) == \
           (cb.conv_channels, cb.hidden, cb.layers, cb.dropout, cb.input_scale)
    # 68 classes (67 + blank) = the 2026-12-10 22:17 run's scratch stride-4 model, 1,008,452 parameters
    assert parameter_count(build_stride4(68)) == 1_008_452 and "stride 4" in describe(b)
    sa, sb = build_small(40), build_small_stride4(40)
    assert sb.frame_stride == 4 and sb.config.hidden == sa.config.hidden and sb.config.layers == sa.config.layers
    x, xl = padded([101, 9, 1])
    with torch.no_grad():
        lp, ol = b.eval()(x, xl)
    assert ol.tolist() == [26, 3, 1] and lp.shape[1] == 26        # ceil(T / 4)


def test_train_cli_accepts_the_stride4_factory():
    from trilium_hwr.train import load_factory
    assert load_factory("trilium_hwr.model:build_stride4")(30).frame_stride == 4
