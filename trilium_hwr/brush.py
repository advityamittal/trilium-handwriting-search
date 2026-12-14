"""BRUSH (BRown University Stylus Handwriting) -> labelled strokes (since v0.32.0 the training data, via brush_train.py).

Why: IAM-OnDB's test writers are new people, but the same pen, the same whiteboard and the same
kind of text as training. BRUSH is 27,649 online handwriting lines by 170 other writers, written
with a stylus on a tablet (Kotani, Tellex, Tompkin, "Generating Handwriting via Decoupled Style
Descriptors", ECCV 2020). Running the IAM-OnDB-trained recogniser on it answers "does it read
writing it has never seen anything like?" - closer to a Trilium user with a stylus.
Decision (2026-12-11): BRUSH as a held-out TEST set only.
SUPERSEDED 2026-12-13 (v0.32.0): IAM-OnDB's only host serves an expired TLS
certificate (since 2026-07-29), so BRUSH became the TRAINING set too, split by writer.
`brush_train.py` (`brush-as-iamondb`) uses this reader to write BRUSH out shaped like IAM-OnDB, and
that folder feeds `train`/`eval`/`run`. This module still has no `train` flag of its own; `--brush`
on `eval`/`run` scores the whole of BRUSH and is NOT a held-out test once BRUSH writers are in training.

Format (README of github.com/brownvc/decoupled-style-descriptors @ 5eeaec0, read 2026-12-11):
  BRUSH/{writer_id}/{drawing_id}             one pickled list [sentence, drawing, label]
  BRUSH/{writer_id}/{drawing_id}_resample20  the same drawing, 5x rescaled, resampled by distance
  BRUSH/{writer_id}/{drawing_id}_resample25  (we use only the original file; our features
                                              resample by distance themselves)
  sentence: the target text, length M.
  drawing:  N x 3 array of (x, y, eos); a box of 120 x 748 pixels, y pointing down, suggested
            baseline 100 px from the top; eos = 1 ends a stroke at that point.
  label:    N x M one-hot array: which character each point belongs to (not used here).
Timing: points were interpolated every 10 ms; like Trilium, we keep no timing.
Licence (README "Terms of Use"): non-commercial research only; cite the paper. Not bundled; the
566.6 MB zip is a Google Drive download, so this runs where that download is (the author's Mac).

Safety: the files are Python pickles, and unpickling runs whatever the file names. `load_drawing`
uses an unpickler that accepts only the few NumPy names an array needs (`_reconstruct`,
`ndarray`, `dtype`, `scalar`) and refuses anything else before it runs; files over
MAX_FILE_BYTES are refused unread.
"""
from __future__ import annotations

import io
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .ink import Stroke

PRESSURE = 0.5
# v0.31.0: the drawings the BRUSH authors' own code never uses: the `prohibits` list in
# preprocess_dataset() of helper.py, github.com/brownvc/decoupled-style-descriptors @ 5eeaec0
# (read 2026-12-11), as (writer, drawing). Their code lists them for the _resample20/_resample25
# copies and gives no reason; we read the original file of the same drawing. They stay in the
# pre-registered full-set number; eval prints the score without them beside it, never instead.
AUTHORS_EXCLUDED = frozenset({
    ("5", "118"), ("7", "14"), ("7", "101"), ("7", "58"), ("14", "20"), ("22", "45"), ("30", "45"),
    ("40", "85"), ("50", "45"), ("59", "29"), ("96", "120"), ("99", "134"), ("140", "35"),
    ("144", "55"), ("144", "91"), ("144", "28"), ("144", "69"),
})
MAX_FILE_BYTES = 20_000_000          # an original drawing is a few hundred KB at most
RESAMPLED = re.compile(r"_resample\d+$")
BOX = (748, 120)                     # width, height in pixels, per the README

# (module, name) pairs an unpickled NumPy array may need, for pickle protocols 2-5, in both the
# NumPy 1 (numpy.core) and NumPy 2 (numpy._core) spellings. `_codecs.encode` is how protocol 2
# stores raw bytes; `_frombuffer` is how NumPy pickles an array under protocol 5.
_ALLOWED = {
    ("_codecs", "encode"): ("_codecs", "encode"),
    ("numpy.core.numeric", "_frombuffer"): ("numpy._core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"): ("numpy._core.numeric", "_frombuffer"),
    ("numpy.core.multiarray", "_reconstruct"): ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"): ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"): ("numpy._core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"): ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"): ("numpy", "ndarray"),
    ("numpy", "dtype"): ("numpy", "dtype"),
}


class BrushFormatError(ValueError):
    """A file that is not a BRUSH drawing this reader understands (or that it refuses to load)."""


class _Refused(pickle.UnpicklingError):
    pass


class _ArraysOnly(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        target = _ALLOWED.get((module, name))
        if target is None:
            raise _Refused(f"refused: the file asks for {module}.{name}, which a BRUSH "
                                         "drawing never needs")
        import importlib
        try:
            return getattr(importlib.import_module(target[0]), target[1])
        except (ImportError, AttributeError):
            # v0.30.0: NumPy 1 has no numpy._core.numeric; there the same function lives in numpy.core
            if not target[0].startswith("numpy._core."):
                raise
            return getattr(importlib.import_module("numpy.core." + target[0][len("numpy._core."):]), target[1])


def safe_unpickle(data: bytes):
    """Unpickle `data`, allowing only NumPy arrays, numbers, strings, bytes, lists, tuples and dicts."""
    try:
        return _ArraysOnly(io.BytesIO(data), encoding="latin1").load()
    except _Refused as e:
        raise BrushFormatError(str(e)) from None
    except Exception as e:  # truncated or not a pickle at all
        raise BrushFormatError(f"not a readable pickle: {type(e).__name__}: {e}"[:200]) from None


@dataclass
class Drawing:
    line_id: str                 # brush-<writer>-<drawing>
    writer: str
    text: str
    strokes: list[Stroke]
    label_width: int | None = None     # M of the label array (should equal len(text))
    notes: list[str] = field(default_factory=list)
    authors_excluded: bool = False     # v0.31.0: on the BRUSH authors' own leave-out list


def strokes_from_points(points) -> list[Stroke]:
    """(x, y, eos) rows -> strokes; a stroke ends at a row whose eos is 1 (and at the end).
    Rows with a non-finite x or y are dropped."""
    import math
    strokes: list[Stroke] = []
    current: list[tuple[float, float, float]] = []
    for row in points:
        x, y, eos = float(row[0]), float(row[1]), float(row[2])
        if math.isfinite(x) and math.isfinite(y):
            current.append((x, y, PRESSURE))
        if eos >= 0.5 and current:
            strokes.append(Stroke(points=current, width=1.0, id=f"s{len(strokes) + 1}"))
            current = []
    if current:
        strokes.append(Stroke(points=current, width=1.0, id=f"s{len(strokes) + 1}"))
    return strokes


def parse_drawing(obj, line_id: str = "", writer: str = "") -> Drawing:
    """The unpickled [sentence, drawing, label] list -> a Drawing. Raises BrushFormatError."""
    import numpy as np
    if not isinstance(obj, (list, tuple)) or len(obj) != 3:
        raise BrushFormatError("expected [sentence, drawing, label]")
    sentence, drawing, label = obj
    if isinstance(sentence, bytes):
        sentence = sentence.decode("utf-8", errors="replace")
    if not isinstance(sentence, str):
        sentence = str(sentence)
    text = " ".join(sentence.split())
    if not text:
        raise BrushFormatError("empty sentence")
    try:
        pts = np.asarray(drawing, dtype=float)
    except (TypeError, ValueError) as e:
        raise BrushFormatError(f"drawing is not numeric: {e}"[:200]) from None
    if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0:
        raise BrushFormatError(f"drawing shape {pts.shape}, expected (N, 3)")
    notes = []
    eos = pts[:, 2]
    if not np.all(np.isin(eos, (0.0, 1.0))):
        notes.append("eos column holds values other than 0/1")
    width = None
    try:
        lab = np.asarray(label)
        if lab.ndim == 2:
            width = int(lab.shape[1])
            if lab.shape[0] != pts.shape[0]:
                notes.append(f"label has {lab.shape[0]} rows for {pts.shape[0]} points")
        if width is not None and width != len(sentence):
            notes.append(f"label width {width} != sentence length {len(sentence)}")
    except (TypeError, ValueError):
        notes.append("label unreadable")
    strokes = strokes_from_points(pts)
    if not strokes:
        raise BrushFormatError("no finite points")
    return Drawing(line_id=line_id, writer=writer, text=text, strokes=strokes, label_width=width, notes=notes)


def load_drawing(path: Path, writer: str = "") -> Drawing:
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise BrushFormatError(f"{size} bytes, over the {MAX_FILE_BYTES} limit")
    w = writer or path.parent.name
    d = parse_drawing(safe_unpickle(path.read_bytes()), line_id=f"brush-{w}-{path.name}", writer=w)
    d.authors_excluded = on_authors_list(w, path.name)
    return d


def on_authors_list(writer: str, drawing_id: str) -> bool:
    """True if the BRUSH authors' own preprocessing leaves this drawing out (AUTHORS_EXCLUDED)."""
    return (str(writer), RESAMPLED.sub("", str(drawing_id))) in AUTHORS_EXCLUDED


def find_root(root: Path) -> Path:
    """The folder holding the writer folders: `root` itself or its BRUSH/ subfolder."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    sub = root / "BRUSH"
    return sub if sub.is_dir() else root


def drawing_files(root: Path) -> list[Path]:
    """Original drawing files, sorted by (writer, drawing); resampled copies and dotfiles left out.
    Writer and drawing ids that are numbers sort as numbers."""
    base = find_root(root)
    key = lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s)  # noqa: E731
    out = []
    for wdir in sorted((d for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")), key=lambda d: key(d.name)):
        files = [f for f in wdir.iterdir() if f.is_file() and not f.name.startswith(".")
                 and not RESAMPLED.search(f.name) and f.suffix.lower() not in (".txt", ".md", ".png", ".json")]
        out += sorted(files, key=lambda f: key(f.name))
    return out


def iter_drawings(root: Path, skipped: list[tuple[str, str]] | None = None) -> Iterator[Drawing]:
    """Every readable original drawing; unreadable ones go to `skipped` as (file, reason)."""
    for f in drawing_files(root):
        try:
            yield load_drawing(f)
        except (BrushFormatError, OSError) as e:
            if skipped is not None:
                skipped.append((f"{f.parent.name}/{f.name}", str(e)))
