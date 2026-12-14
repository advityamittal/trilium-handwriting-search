"""brush-as-iamondb (v0.32.0): BRUSH written out shaped like IAM-OnDB, writer-disjoint. Hand-made files, not real data."""
import json

from trilium_hwr import iamondb
from trilium_hwr.__main__ import main
from trilium_hwr.brush_train import convert, split_writers, writer_code
from test_brush import make_brush


def test_writer_codes_fit_the_iamondb_line_pattern():
    for i in (0, 99, 100, 169, 2599):
        assert iamondb.LINE_ID.match(f"{writer_code(i)}-000-01")


def test_split_is_deterministic_and_writer_disjoint():
    ws = [str(i) for i in range(170)]
    a, b = split_writers(ws), split_writers(list(reversed(ws)))
    assert a == b
    assert sorted(list(a.values()).count(p) for p in ("test", "val1", "train")) == [15, 20, 135]


def test_convert_reads_back_through_the_iamondb_loader(tmp_path):
    make_brush(tmp_path / "b", writers=tuple(str(i) for i in range(10)), per_writer=3)
    out = tmp_path / "o"
    meta = convert(tmp_path / "b", out)
    assert sum(meta["lines"].values()) == 30 and meta["skipped"] == 0
    samples = list(iamondb.iter_samples(out))
    assert len(samples) == 30
    parts = iamondb.load_split_lists(out)
    part_of_writer = {}
    for s in samples:
        part = iamondb.assign_by_lists(s.line_id, parts)
        w = s.line_id[:3]
        assert part_of_writer.setdefault(w, part) == part   # one part per writer
    texts = {s.text for s in samples}
    assert "writer 7 line 2" in texts
    m = json.loads((out / "BRUSH-AS-IAMONDB.json").read_text())
    assert "NOT IAM-OnDB" in m["what"] and m["split"]["seed"] == 20261213


def test_cli_refuses_a_non_empty_out(tmp_path, capsys):
    make_brush(tmp_path / "b", writers=("0", "1", "2"), per_writer=1)
    out = tmp_path / "o"
    assert main(["brush-as-iamondb", "--root", str(tmp_path / "b"), "--out", str(out)]) == 0
    assert "writer-disjoint" in capsys.readouterr().out
    import pytest
    with pytest.raises(FileExistsError):
        main(["brush-as-iamondb", "--root", str(tmp_path / "b"), "--out", str(out)])


def test_run_refuses_brush_steps_on_a_brush_training_folder(tmp_path, capsys):
    """v0.32.1: `run --brush` on a brush-as-iamondb folder would score training writers as unseen."""
    make_brush(tmp_path / "b", writers=tuple(str(i) for i in range(5)), per_writer=2)
    out = tmp_path / "o"
    convert(tmp_path / "b", out)
    assert main(["run", "--iamondb", str(out), "--brush", str(tmp_path / "b"), "--out", str(tmp_path / "r"), "--dry-run"]) == 2
    assert "training writers would be scored as if unseen" in capsys.readouterr().out
