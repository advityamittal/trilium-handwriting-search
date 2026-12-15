"""Trilium export reader and Trilium-native set pairing, on zips built the way Trilium's
zip.ts writes them (meta layout read at de8b1f2)."""
import json
import zipfile
from pathlib import Path

import pytest

from trilium_hwr.ink import build_note
from trilium_hwr.native import NativeSetMismatch, label_note, load_sentences
from trilium_hwr.trilium_export import HANDWRITING_MIME, iter_handwriting_notes

GOLDEN = (Path(__file__).parent / "fixtures" / "golden_hi.json").read_text().strip()


def line_strokes(y, n_words=6):
    # n_words short vertical strokes on one row: wider than 3 stroke heights, as written lines are
    return [[(10.0 * i, y, 0.5), (10.0 * i, y + 10, 0.5)] for i in range(n_words)]


def make_zip(path, notes):
    """notes: list of (title, content). Root text note 'Set' with handwriting children."""
    children, files = [], {}
    for i, (title, content) in enumerate(notes):
        fname = f"{title}.json"
        children.append({"isClone": False, "noteId": f"n{i}", "title": title, "type": "code",
                         "mime": HANDWRITING_MIME, "dataFileName": fname, "attachments": []})
        files[f"Set/{fname}"] = content
    children.append({"isClone": False, "noteId": "t", "title": "Plain", "type": "text",
                     "mime": "text/html", "dataFileName": "Plain.html"})
    files["Set/Plain.html"] = "<p>x</p>"
    root = {"isClone": False, "noteId": "root1", "title": "Set", "type": "text", "mime": "text/html",
            "dataFileName": "Set.html", "dirFileName": "Set", "children": children}
    files["Set.html"] = "<p>root</p>"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("!!!meta.json", json.dumps({"formatVersion": 2, "appVersion": "0.108.0",
                                                "files": [root]}, indent="\t"))
        zf.writestr("Set/", "")
        for name, content in files.items():
            zf.writestr(name, content)
    return path


def test_reads_handwriting_notes_only(tmp_path):
    z = make_zip(tmp_path / "e.zip", [("hwr-set-01", GOLDEN), ("Sketch", GOLDEN)])
    notes = iter_handwriting_notes(z)
    assert [(n.title, n.path) for n in notes] == [("hwr-set-01", "Set/hwr-set-01.json"),
                                                  ("Sketch", "Set/Sketch.json")]
    assert notes[0].content == GOLDEN


def test_missing_file_is_reported(tmp_path):
    z = tmp_path / "bad.zip"
    meta = {"files": [{"noteId": "a", "title": "A", "mime": HANDWRITING_MIME, "dataFileName": "A.json"}]}
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("!!!meta.json", json.dumps(meta))
    with pytest.raises(KeyError):
        iter_handwriting_notes(z)


def test_not_an_export(tmp_path):
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.txt", "a")
    with pytest.raises(ValueError):
        iter_handwriting_notes(z)


def test_single_json_note(tmp_path):
    p = tmp_path / "note.json"
    p.write_text(GOLDEN)
    assert iter_handwriting_notes(p)[0].content == GOLDEN


def test_real_sentence_file_has_five_blocks_of_twenty_then_lists_and_corrections():
    blocks = load_sentences()
    assert sorted(blocks) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert all(len(blocks[n]) == 20 for n in range(1, 6))
    assert [len(blocks[n]) for n in (6, 7, 8)] == [10, 10, 10]
    assert max(len(s) for v in blocks.values() for s in v) <= 45
    assert not any(c in s for v in blocks.values() for s in v for c in "[]~")  # marks resolved


def test_label_note_pairs_lines_in_order(tmp_path):
    blocks = load_sentences("## block 1\nfirst line\nsecond line\n")
    content = build_note(line_strokes(100) + line_strokes(20))  # second row written first
    z = make_zip(tmp_path / "e.zip", [("hwr-set-01", content)])
    labelled = label_note(iter_handwriting_notes(z)[0], blocks)
    assert [(l.index, l.text) for l in labelled] == [(1, "first line"), (2, "second line")]
    assert labelled[0].line.top == 20  # the top row gets the first sentence


def test_label_note_refuses_to_guess(tmp_path):
    blocks = load_sentences("## block 1\none\ntwo\nthree\n")
    note = iter_handwriting_notes(make_zip(tmp_path / "e.zip", [("hwr-set-01", build_note(line_strokes(0)))]))[0]
    with pytest.raises(NativeSetMismatch, match="1 lines found"):
        label_note(note, blocks)
    other = iter_handwriting_notes(make_zip(tmp_path / "f.zip", [("Sketch", GOLDEN)]))[0]
    with pytest.raises(NativeSetMismatch, match="not titled"):
        label_note(other, blocks)
