"""Whole notes -> text: what would be stored in Trilium's OCR text for a handwriting note.

Pen strokes (highlighters left out) are grouped into lines, each line goes through a recogniser,
and the lines are joined top to bottom with newlines. Typed text boxes are not touched: they are
already text. A line that fails is kept as an empty line and its error is reported, so one bad
line never loses the rest of the note. With a recogniser that has `recognise_line_with_confidence`
(onnx_model.OnnxCtcLine), each line also carries the model's confidence and the note gets one:
the mean over all its lines' output frames (onnx_model.line_confidence).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .baselines import Recogniser
from .ink import parse_ink
from .lines import group_lines, group_lines_geometric, group_lines_order

GROUPINGS = {"robust": group_lines, "order": group_lines_order, "geometric": group_lines_geometric}


@dataclass
class LineText:
    text: str
    strokes: int
    seconds: float
    error: str | None = None
    confidence: float | None = None   # onnx_model.line_confidence; None if the recogniser has none
    frames: int = 0                   # output frames the confidence averages over


@dataclass
class NoteText:
    title: str
    lines: list[LineText] = field(default_factory=list)
    text_boxes: int = 0
    images: int = 0
    page: bool = False     # read whole by a page recogniser: `lines` holds one block

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines if l.text)

    @property
    def seconds(self) -> float:
        return sum(l.seconds for l in self.lines)

    @property
    def errors(self) -> list[str]:
        return [l.error for l in self.lines if l.error]

    @property
    def confidence(self) -> float | None:
        """The note's confidence: every line's frames weighted alike (a long line counts more than
        a short one). None if no line has one (no ink, or a recogniser without confidence)."""
        scored = [l for l in self.lines if l.confidence is not None and l.frames > 0]
        frames = sum(l.frames for l in scored)
        return sum(l.confidence * l.frames for l in scored) / frames if frames else None


def recognise_note(content: str | bytes | dict, recogniser: Recogniser, title: str = "",
                   group=group_lines) -> NoteText:
    """Line recognisers read each grouped line; a page recogniser (unit "page") gets all the
    grouped lines at once and its text comes back as one block. `group` splits the pen strokes into
    lines: group_lines (the default), group_lines_order or group_lines_geometric (lines.py)."""
    doc = parse_ink(content)
    out = NoteText(title=title, text_boxes=len(doc.texts), images=doc.image_count)
    lines = group(doc.pen_strokes())
    if getattr(recogniser, "unit", "line") == "page":
        t0 = time.perf_counter()
        try:
            text, err = recogniser.recognise_page([l.strokes for l in lines]), None
        except Exception as e:
            text, err = "", f"{type(e).__name__}: {e}"[:300]
        out.page = True
        if lines:
            out.lines.append(LineText(text=text, strokes=sum(len(l.strokes) for l in lines),
                                      seconds=time.perf_counter() - t0, error=err))
        return out
    scored = getattr(recogniser, "recognise_line_with_confidence", None)
    for line in lines:
        t0 = time.perf_counter()
        conf, frames = None, 0
        try:
            if scored is not None:
                raw, conf, frames = scored(line.strokes)
            else:
                raw = recogniser.recognise_line(line.strokes)
            text, err = " ".join(raw.split()), None
        except Exception as e:  # keep the other lines
            text, err, conf, frames = "", f"{type(e).__name__}: {e}"[:300], None, 0
        out.lines.append(LineText(text=text, strokes=len(line.strokes), seconds=time.perf_counter() - t0, error=err,
                                  confidence=conf, frames=frames))
    return out


def format_note(note: NoteText) -> str:
    """The block the `recognise` command prints for one note."""
    shape = "read as one page" if note.page else f"{len(note.lines)} line(s)"
    head = (f"== {note.title or '(untitled)'}: {shape}, "
            f"{sum(l.strokes for l in note.lines)} pen strokes, {note.seconds:.2f} s")
    if note.confidence is not None:
        head += f", confidence {note.confidence:.2f}"
    extras = []
    if note.text_boxes:
        extras.append(f"{note.text_boxes} typed text box(es) left as they are")
    if note.images:
        extras.append(f"{note.images} image(s) not read")
    if extras:
        head += " (" + "; ".join(extras) + ")"
    body = note.text or "(no text recognised)"
    errs = "".join(f"\n   ! line error: {e}" for e in note.errors)
    return f"{head}\n{body}{errs}"
