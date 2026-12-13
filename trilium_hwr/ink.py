"""Read the saved content of a Trilium handwriting note into strokes.

Format (Trilium packages/commons/src/lib/handwriting.ts, read at commit 17c99f7, 2026-12-09):
  {"version": 2..4, "paper": ..., "layout": "infinite" | "pages", ["sheets": ...,]
   "objects": [ ...strokes, images (o="image"), text boxes (o="text") ... ]}
A stroke is an object without "o". Its "p" is flat x, y, pressure triples: x and y in tenths of
a world unit, pressure 0..255; every triple after the first is the difference from the one
before. "t": "h" marks a highlighter stroke; "g" is the id of the stroke a piece was cut from.
Strokes carry no per-point timing. "at" (ms since epoch, when the object was made) is optional.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

POSITION_SCALE = 10
PRESSURE_SCALE = 255
KNOWN_VERSION = 4


class InkFormatError(ValueError):
    """The content is not a handwriting note this reader understands."""


@dataclass
class Stroke:
    points: list[tuple[float, float, float]]  # x, y in world units; pressure 0..1
    width: float
    id: str | None = None
    highlighter: bool = False
    color: str | None = None
    group: str | None = None
    at: int | None = None

    def bbox(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class InkDocument:
    version: int
    layout: str
    strokes: list[Stroke]
    texts: list[str] = field(default_factory=list)
    image_count: int = 0

    def pen_strokes(self) -> list[Stroke]:
        """The strokes that can hold writing: highlighters are left out."""
        return [s for s in self.strokes if not s.highlighter]


def decode_points(encoded: list) -> list[tuple[float, float, float]] | None:
    """Python port of decodePoints(): None when a value is not a finite number."""
    points: list[tuple[float, float, float]] = []
    cx = cy = cp = 0.0
    for i in range(0, len(encoded) - 2, 3):
        dx, dy, dp = encoded[i], encoded[i + 1], encoded[i + 2]
        if not all(_is_finite_number(v) for v in (dx, dy, dp)):
            return None
        cx += dx
        cy += dy
        cp += dp
        points.append((cx / POSITION_SCALE, cy / POSITION_SCALE, cp / PRESSURE_SCALE))
    return points


def encode_points(points: list[tuple[float, float, float]]) -> list[int]:
    """Python port of encodePoints(), used to build test notes."""
    out: list[int] = []
    prev = (0, 0, 0)
    for x, y, p in points:
        cur = (_round_half_up(x * POSITION_SCALE), _round_half_up(y * POSITION_SCALE),
               _round_half_up(p * PRESSURE_SCALE))
        out.extend((cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]))
        prev = cur
    return out


def parse_ink(content: str | bytes | dict) -> InkDocument:
    """Parse a note's saved content. Unreadable strokes are skipped, as the client skips them."""
    doc = json.loads(content) if isinstance(content, (str, bytes)) else content
    if not isinstance(doc, dict) or not isinstance(doc.get("objects"), list):
        raise InkFormatError("no 'objects' list")
    version = doc.get("version")
    if not isinstance(version, int):
        raise InkFormatError("no integer 'version'")
    if version > KNOWN_VERSION:
        # The client shows such notes read-only; recognition still only needs strokes.
        pass
    strokes: list[Stroke] = []
    texts: list[str] = []
    images = 0
    for obj in doc["objects"]:
        if not isinstance(obj, dict):
            continue
        kind = obj.get("o")
        if kind == "image":
            images += 1
            continue
        if kind == "text":
            if isinstance(obj.get("html"), str):
                texts.append(obj["html"])
            continue
        if kind is not None:
            continue  # an object type this reader does not know
        encoded = obj.get("p")
        if not isinstance(encoded, list):
            continue
        points = decode_points(encoded)
        if not points:
            continue
        width = obj.get("w")
        strokes.append(Stroke(
            points=points,
            width=float(width) if _is_finite_number(width) else 1.0,
            id=obj.get("id"),
            highlighter=obj.get("t") == "h",
            color=obj.get("c"),
            group=obj.get("g"),
            at=obj.get("at") if isinstance(obj.get("at"), int) else None,
        ))
    return InkDocument(version=version, layout=str(doc.get("layout", "infinite")),
                       strokes=strokes, texts=texts, image_count=images)


def build_note(strokes: list[list[tuple[float, float, float]]], paper: str = "lines",
               width: float = 2.0) -> str:
    """A minimal version-2 note holding pen strokes, in Trilium's key order (for fixtures)."""
    objs = []
    for i, pts in enumerate(strokes, start=1):
        objs.append('{"id":"s%d","w":%s,"k":50,"p":%s}' % (
            i, _num(width), json.dumps(encode_points(pts), separators=(",", ":"))))
    return '{"version":2,"paper":%s,"layout":"infinite","objects":[%s]}' % (
        json.dumps(paper), ",".join(objs))


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(v)


def _round_half_up(v: float) -> int:
    # JavaScript Math.round rounds .5 towards +infinity.
    return math.floor(v + 0.5)


def _is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
