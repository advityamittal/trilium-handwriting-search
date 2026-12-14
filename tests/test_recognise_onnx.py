"""Whole-note recognition, the ONNX recogniser shell and the benchmark. The ONNX model here is a
hand-built 3-weight toy (a pen lift -> 'a', anything else -> blank): it checks the plumbing and
the model contract, never accuracy."""
from pathlib import Path

import numpy as np
import pytest

from trilium_hwr.__main__ import main
from trilium_hwr.charset import Charset
from trilium_hwr.ink import build_note
from trilium_hwr.lines import group_lines_geometric
from trilium_hwr.recognise import format_note, recognise_note

GOLDEN = (Path(__file__).parent / "fixtures" / "golden_hi.json").read_text().strip()


class Fake:
    name = "fake"

    def __init__(self, fail_on=None):
        self.fail_on = fail_on

    def describe(self):
        return "fake (test)"

    def recognise_line(self, strokes):
        if self.fail_on is not None and len(strokes) == self.fail_on:
            raise RuntimeError("boom")
        return f" {len(strokes)}  strokes "


def row(y, n):
    return [[(10.0 * i, y, 0.5), (10.0 * i, y + 10, 0.5)] for i in range(n)]


def test_recognise_note_joins_lines_top_to_bottom():
    note = recognise_note(build_note(row(100, 6) + row(20, 5)), Fake(), title="T")
    assert note.text == "5 strokes\n6 strokes"
    assert [l.strokes for l in note.lines] == [5, 6] and note.errors == []


def test_recognise_note_with_the_geometric_grouping():
    # rows only 3 and 2 strokes wide: too short for writing order to split, height alone does
    content = build_note(row(100, 3) + row(20, 2))
    assert recognise_note(content, Fake(), group=group_lines_geometric).text == "2 strokes\n3 strokes"
    assert len(recognise_note(content, Fake()).lines) == 1


def test_a_failing_line_is_reported_and_the_rest_kept():
    note = recognise_note(build_note(row(100, 6) + row(20, 5)), Fake(fail_on=5))
    assert note.text == "6 strokes"
    assert note.errors == ["RuntimeError: boom"]
    assert "! line error: RuntimeError: boom" in format_note(note)


def test_golden_note_skips_highlighter_and_reports_other_objects():
    note = recognise_note(GOLDEN, Fake(), title="hi")
    assert sum(l.strokes for l in note.lines) == 4  # the highlighter stroke is left out
    out = format_note(note)
    assert out.startswith("== hi: ") and "1 typed text box(es) left as they are" in out and "1 image(s) not read" in out


onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

from trilium_hwr.onnx_model import OnnxCtcLine, bench, charset_path, format_bench  # noqa: E402


def toy_model(path: Path, classes: int = 2, features: int = 3) -> Path:
    """logits = x @ W + b with W[pen_up, 'a'] = 10 and b[blank] = 1: a pen lift reads as 'a'."""
    w = np.zeros((features, classes), dtype=np.float32)
    w[2, 1] = 10.0
    b = np.zeros(classes, dtype=np.float32)
    b[0] = 1.0
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["xw"]), helper.make_node("Add", ["xw", "b"], ["logits"])],
        "toy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "T", features])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "T", classes])],
        initializer=[helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten()),
                     helper.make_tensor("b", TensorProto.FLOAT, b.shape, b)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    charset_path(path).write_text(Charset("a").to_json(), encoding="utf-8")
    return path


def test_onnx_recogniser_runs_features_through_the_model(tmp_path):
    from trilium_hwr.ink import parse_ink
    rec = OnnxCtcLine(toy_model(tmp_path / "toy.onnx"))
    strokes = parse_ink(build_note(row(0, 3))).strokes  # 3 strokes -> 2 pen lifts
    assert rec.recognise_line(strokes) == "aa"
    assert rec.recognise_line(strokes[:1]) == ""
    assert rec.recognise_line([]) == ""
    assert "toy.onnx" in rec.describe() and "2 classes" in rec.describe()


def test_onnx_model_contract_is_checked(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    with pytest.raises(ValueError, match="output classes"):
        OnnxCtcLine(model, charset=Charset("ab"))
    charset_path(model).unlink()
    with pytest.raises(FileNotFoundError, match="charset.json"):
        OnnxCtcLine(model)
    with pytest.raises(ValueError, match="expected"):
        OnnxCtcLine(toy_model(tmp_path / "wide.onnx", features=4))


def test_bench_and_int8(tmp_path, capsys):
    model = toy_model(tmp_path / "toy.onnx")
    r = bench(model, lengths=(10, 50), runs=3)
    assert r["bytes"] > 0 and set(r["latency_ms"]) == {10, 50}
    assert all(v["median"] >= 0 and v["p95"] >= v["median"] for v in r["latency_ms"].values())
    assert "T=   10 points" in format_bench(r)
    assert main(["bench", str(model), "--lengths", "10,20", "--runs", "2", "--int8"]) == 0
    out = capsys.readouterr().out
    assert "int8" in out and (tmp_path / "toy.int8.onnx").exists()


def test_cli_recognise_with_a_model(tmp_path, capsys):
    model = toy_model(tmp_path / "toy.onnx")
    note = tmp_path / "note.json"
    note.write_text(build_note(row(0, 3) + row(100, 2)))
    assert main(["recognise", str(note), "--model", str(model), "--grouping", "geometric"]) == 0
    out = capsys.readouterr().out
    assert "1 handwriting note(s)" in out and "recogniser: onnx-ctc: toy.onnx" in out
    assert "== note: 2 line(s), 5 pen strokes" in out and "\naa\na\n" in out
    note.write_text(build_note(row(0, 6) + row(100, 5)))
    assert main(["recognise", str(note), "--model", str(model)]) == 0
    out = capsys.readouterr().out
    assert "== note: 2 line(s), 11 pen strokes" in out and "\naaaaa\naaaa\n" in out
    assert main(["recognise", str(note), "--model", str(tmp_path / "missing.onnx")]) == 2
