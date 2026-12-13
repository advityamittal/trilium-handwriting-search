"""Group pen strokes into text lines, so each line can be recognised on its own.

A stroke joins the line it overlaps most vertically, if that overlap is at least `min_overlap`
of the stroke's own height (small marks such as dots, accents and commas join the nearest line
within `attach_distance` line-heights). Lines come back top to bottom; strokes inside a line
keep their writing order, which online recognisers need.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .ink import Stroke


@dataclass
class Line:
    strokes: list[Stroke] = field(default_factory=list)
    top: float = float("inf")
    bottom: float = float("-inf")

    def add(self, stroke: Stroke) -> None:
        _, y0, _, y1 = stroke.bbox()
        self.strokes.append(stroke)
        self.top = min(self.top, y0)
        self.bottom = max(self.bottom, y1)

    @property
    def height(self) -> float:
        return max(self.bottom - self.top, 1e-6)

    def bbox(self) -> tuple[float, float, float, float]:
        boxes = [s.bbox() for s in self.strokes]
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))


def group_lines(strokes: list[Stroke], min_overlap: float = 0.5,
                small_mark: float = 0.35, attach_distance: float = 0.8,
                merge_overlap: float = 0.35) -> list[Line]:
    if not strokes:
        return []
    order = {id(s): i for i, s in enumerate(strokes)}
    heights = sorted(max(s.bbox()[3] - s.bbox()[1], 1e-6) for s in strokes)
    typical = heights[len(heights) // 2]
    big = [s for s in strokes if _height(s) >= small_mark * typical]
    small = [s for s in strokes if _height(s) < small_mark * typical]

    lines: list[Line] = []
    for s in sorted(big, key=lambda s: (s.bbox()[1] + s.bbox()[3]) / 2):
        best, best_overlap = None, 0.0
        _, y0, _, y1 = s.bbox()
        for line in lines:
            overlap = min(y1, line.bottom) - max(y0, line.top)
            share = overlap / max(y1 - y0, 1e-6)
            if share >= min_overlap and share > best_overlap:
                best, best_overlap = line, share
        if best is None:
            best = Line()
            lines.append(best)
        best.add(s)
    lines = _merge_overlapping(lines, merge_overlap)

    for s in small:
        _, y0, _, y1 = s.bbox()
        mid = (y0 + y1) / 2
        best, best_dist = None, float("inf")
        for line in lines:
            dist = 0.0 if line.top <= mid <= line.bottom else min(abs(mid - line.top), abs(mid - line.bottom))
            if dist <= attach_distance * line.height and dist < best_dist:
                best, best_dist = line, dist
        if best is None:
            best = Line()
            lines.append(best)
        best.add(s)

    for line in lines:
        line.strokes.sort(key=lambda s: order[id(s)])
    lines.sort(key=lambda l: (l.top + l.bottom) / 2)
    return lines


def _merge_overlapping(lines: list[Line], min_overlap: float) -> list[Line]:
    """Merge lines that share at least `min_overlap` of the shorter one's height. The greedy pass
    above can open a narrow line on a row's x-height letters (no ascenders) and then a second line
    on the same row for the tall letters, or for a descender letter at the end of a drifting row.
    0.35 was picked on synthetic pages (v0.6.0: 0.2-0.4 all grouped 100/100 pages right, 0.5 got
    79/100, no merge pass 3/100); real Trilium notes are still to be checked."""
    merged = True
    while merged:
        merged = False
        lines.sort(key=lambda l: l.top)
        for i, a in enumerate(lines):
            for b in lines[i + 1:]:
                overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
                if overlap > 0 and overlap / min(a.height, b.height) >= min_overlap:
                    for s in b.strokes:
                        a.add(s)
                    lines.remove(b)
                    merged = True
                    break
            if merged:
                break
    return lines


def _height(s: Stroke) -> float:
    b = s.bbox()
    return b[3] - b[1]
