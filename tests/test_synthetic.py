"""Synthetic font-stroke set: geometry, determinism, splits, the IAM-OnDB-shaped folder, the notes
zip, and the commands running on it end to end. Plumbing only: font strokes are not handwriting,
so nothing here measures recognition."""
import json

import numpy as np
import pytest

pytest.importorskip("HersheyFonts")

from trilium_hwr import evaluate  # noqa: E402
from trilium_hwr.__main__ import main  # noqa: E402
from trilium_hwr.iamondb import iter_samples, load_split_lists  # noqa: E402
from trilium_hwr.ink import Stroke  # noqa: E402
from trilium_hwr.native import load_sentences  # noqa: E402
from trilium_hwr.recognise import recognise_note  # noqa: E402
from trilium_hwr.synthetic import (MAX_CHARS, UNIT, Style, make_lines, random_line,  # noqa: E402
                                   text_strokes, write_notes_zip)
from trilium_hwr.trilium_export import iter_handwriting_notes  # noqa: E402

PLAIN = Style(font="futural", slant=0.0, scale=1.0, stretch=1.0, tracking=0.0, word_space=1.0,
              wobble=0.0, jitter=0.0, step=1.0, rotate=0.0)


def bbox(strokes):
    xs = [x for s in strokes for x, _ in s]
    ys = [y for s in strokes for _, y in s]
    return min(xs), min(ys), max(xs), max(ys)


def test_glyphs_are_y_down_left_to_right_and_spaces_add_no_ink():
    rng = np.random.default_rng(0)
    h = text_strokes("H", PLAIN, rng)
    x0, y0, x1, y1 = bbox(h)
    assert y0 == pytest.approx(-12 * UNIT) and y1 == pytest.approx(9 * UNIT)  # cap line above baseline
    hi = text_strokes("H i", PLAIN, rng)
    assert bbox(hi[-1:])[0] > x1  # the i comes after the H, past the space
    assert len(text_strokes("H  ", PLAIN, rng)) == len(h)
    with pytest.raises(ValueError, match="no glyph"):
        text_strokes("café", PLAIN, rng)


def test_slant_leans_ascenders_right_and_touching_strokes_join():
    rng = np.random.default_rng(0)
    upright = text_strokes("l", PLAIN, rng)
    leaning = text_strokes("l", Style(**{**PLAIN.__dict__, "slant": 0.3}), rng)
    top = lambda s: min(s[0], key=lambda p: p[1])  # noqa: E731
    assert top(leaning)[0] > top(upright)[0] + 50
    # futural "L" is drawn as two strokes meeting at the corner: the pen does not lift
    assert len(text_strokes("L", PLAIN, rng)) == 1


def test_lines_are_short_note_like_and_deterministic():
    a = [random_line(np.random.default_rng([1, k])) for k in range(200)]
    assert a == [random_line(np.random.default_rng([1, k])) for k in range(200)]
    assert all(3 <= len(l) <= MAX_CHARS and (l[0].isupper() or l[0].isdigit()) for l in a)
    assert all(32 <= ord(c) < 127 for l in a for c in l)


def test_make_lines_splits_by_writer_never_reuses_text_or_native_sentences():
    lines, styles = make_lines(10, 12, seed=3, lines_per_form=5)
    assert len(lines) == 120 and len(styles) == 10
    parts_of = {}
    for l in lines:
        parts_of.setdefault(l.writer, set()).add(l.part)
    assert all(len(p) == 1 for p in parts_of.values())  # writer-independent
    assert {next(iter(p)) for p in parts_of.values()} == {"train", "val1", "test"}
    texts = [l.text for l in lines]
    assert len(set(texts)) == len(texts)
    native = {s for b in load_sentences().values() for s in b}
    assert not native & set(texts)
    assert lines[0].line_id == "s00-000-01" and lines[5].line_id == "s00-001-01"
    again, _ = make_lines(10, 12, seed=3, lines_per_form=5)
    assert [(l.text, l.strokes) for l in again] == [(l.text, l.strokes) for l in lines]
    with pytest.raises(ValueError):
        make_lines(101, 1)


def test_cli_synth_writes_a_set_the_iamondb_reader_and_eval_accept(tmp_path, capsys):
    out = tmp_path / "synth"
    assert main(["synth", "--out", str(out), "--writers", "6", "--lines-per-writer", "4", "--notes", "2"]) == 0
    text = capsys.readouterr().out
    assert "SYNTHETIC" in text and "lines: 24" in text and f"--iamondb {out}" in text
    samples = list(iter_samples(out))
    assert len(samples) == 24 and all(s.strokes for s in samples)
    parts = load_split_lists(out)
    assert set(parts) == {"train", "val1", "test"}
    items, data = evaluate.iamondb_items(out, out, "test")
    assert items and data["unlabelled_lines"] == 0 and data["lines_in_no_list"] == 0
    meta = json.loads((out / "SYNTHETIC.json").read_text())
    assert "not results" in meta["what"] and "Hershey" in meta["acknowledgement"] and len(meta["styles"]) == 6
    assert main(["synth", "--out", str(out)]) == 2  # never mixed into an existing set
    assert "not empty" in capsys.readouterr().out
    assert main(["features-check", "--iamondb", str(out), "--splits", str(out), "--part", "train"]) == 0
    assert "frame stride 4:" in capsys.readouterr().out


class CountStrokes:
    name = "count"

    def describe(self):
        return "count (test)"

    def recognise_line(self, strokes):
        return str(len(strokes))


def test_notes_zip_reads_back_and_line_grouping_finds_every_row(tmp_path):
    lines, _ = make_lines(3, 7, seed=5, lines_per_form=7)
    path = tmp_path / "notes.zip"
    assert write_notes_zip(path, lines, notes=2) == 2
    notes = iter_handwriting_notes(path)
    assert [n.title for n in notes] == ["s00-000", "s01-000"]
    for note in notes:
        got = recognise_note(note.content, CountStrokes())
        assert len(got.lines) == 7  # one detected line per written row
        want = [str(len(l.strokes)) for l in lines if l.form_id == note.title]
        assert [l.text for l in got.lines] == want  # and every stroke lands in its own row


def test_synthetic_strokes_feed_the_feature_pipeline():
    from trilium_hwr.charset import Charset
    from trilium_hwr.dataset import make_examples
    lines, _ = make_lines(3, 5, seed=1)
    rows = [(l.line_id, l.text, [Stroke(points=[(x, y, 0.5) for x, y in s], width=1.0) for s in l.strokes]) for l in lines]
    cs = Charset.from_texts(t for _, t, _ in rows)
    examples, skipped = make_examples(rows, cs, frame_stride=4)
    assert len(examples) == 15 and not skipped


@pytest.mark.skipif(pytest.importorskip("importlib").util.find_spec("torch") is None, reason="needs PyTorch")
def test_train_runs_end_to_end_on_a_synthetic_set(tmp_path, capsys):
    out = tmp_path / "synth"
    assert main(["synth", "--out", str(out), "--writers", "5", "--lines-per-writer", "4", "--notes", "0"]) == 0
    run = tmp_path / "run"
    assert main(["train", "--iamondb", str(out), "--splits", str(out), "--model-module", "test_train:build",
                 "--out", str(run), "--epochs", "2", "--batch-size", "4"]) == 0
    assert (run / "model.onnx").exists()
    assert main(["eval", "--model", str(run / "model.onnx"), "--iamondb", str(out), "--splits", str(out),
                 "--part", "test", "--jobs", "1", "--out", str(tmp_path / "r.jsonl")]) == 0
    assert "recogniser: onnx-ctc: model.onnx" in capsys.readouterr().out


def test_every_synth_command_in_the_readme_runs(tmp_path, capsys):
    """v0.20.0: the README's pre-train recipe asked for --writers 400, which synth refuses (1..100).
    Run each README synth command as written, with a fresh --out and 1 line per writer to stay fast."""
    import re
    import shlex
    from pathlib import Path
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    commands = [l.split("#")[0].strip() for l in readme.splitlines() if "python -m trilium_hwr synth " in l]
    assert commands
    for n, cmd in enumerate(commands):
        args = shlex.split(cmd)[3:]                       # after "python -m trilium_hwr"
        args[args.index("--out") + 1] = str(tmp_path / f"s{n}")
        if "--lines-per-writer" in args:
            args[args.index("--lines-per-writer") + 1] = "1"
        assert main(args) == 0, (cmd, capsys.readouterr().out)
        assert re.search(r"lines: \d+", capsys.readouterr().out)
