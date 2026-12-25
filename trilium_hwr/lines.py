"""Group pen strokes into text lines, so each line can be recognised on its own.

`group_lines` (the default since v0.42.0) uses writing order for the line seeds, lets geometry
overrule it, then fixes the stroke order inside each line. Trilium keeps strokes in the order they
were drawn: a new line is a jump back left and down (or well up, back to an earlier line), which
geometry alone can't see on touching or sloped lines. But corrections and words added later break
pure writing order, so:
1. Seeds (`group_lines_order`, also selectable on its own): big strokes are walked in
   writing order. A new line starts when a big stroke starts more than `back` x T left of the current
   line's right edge AND its median height is more than `down` x T below the line's recent median
   (last `recent` big strokes) or more than `up` x T above it. T = median height of the big strokes;
   big = at least `small_mark` x the median stroke height. Small strokes (dots, accents, commas) go
   to the line of a writing-order neighbour (the big stroke just before or just after), whichever has
   the closer median height, so an i-dot added at the end of a line stays in that line. Pieces side
   by side (x overlap at most `side_xov` of the narrower) whose median heights are within `side_dy`
   x T join; pieces of at most `orphan_strokes` strokes fold into the line at the nearest height.
2. Geometry has the final say: every seed with at least `min_seed` big strokes is a line. A stroke
   stays in its seed if its median height is within `keep` x T of the seed's LOCAL height (the
   median height of the seed's other big strokes within `win` x T in x; the stroke itself is left
   out); otherwise it moves to the line whose local height is closest (a line with no big stroke
   that close counts its overall median plus `far` x T). Done `rounds` times. This puts a correction
   or a word added later back on the line it was written on.
3. Inside each line strokes keep writing order, except a stroke that starts more than `reorder` x T
   left of how far the line had got (T = median stroke height of that line): it is put back at its
   x position (`reorder_line`), because the recogniser reads ink in writing order and a late
   correction read at the end of the line becomes a stray letter.
Lines come back top to bottom (by median height).

Design decision, 2026-12-14: on whole pages built from held-out IAM-OnDB writers' real lines (21
pages, 458 lines, line pitch 1.0 / 1.25 / 1.5 x the median line height), the earlier, purely
geometric grouping split 5 / 10 / 10 of 21 pages right; this one 21 / 21 / 21, also with 2% of
each page's strokes moved to the end of the writing order (simulated late corrections), where the
seeds alone got only 5-6 of 21 right (README, "Splitting a note into lines"). Every parameter was
chosen on training and validation writers' pages before the test pages were used.

`group_lines_geometric` is the earliest grouping (v0.6.0-v0.41.x), kept for strokes whose order
means nothing (for example ink merged from elsewhere): a stroke joins the line it overlaps most
vertically, if that overlap is at least `min_overlap` of the stroke's own height; small marks join
the nearest line within `attach_distance` line-heights.

Known limits: a line narrower than `back` x T can't start a seed and a piece of at most
`orphan_strokes` strokes is folded into a neighbour, so very short lines (a word or two per line, as
in a list) can end up joined with the line next to them; `group_lines_geometric` handles such notes
when the rows don't touch. Measured 2026-12-25 on 352 eight-row pages built from held-out BRUSH
writers' lines: one word per row, 16 pages split right at every pitch (1.0 / 1.25 / 1.5); two words,
76; full rows, 349. A candidate fix reached 172 / 287 / 312 on one-word rows but missed its pre-
registered bar (half the pages at pitch 1.0), so the default is unchanged.
"""
from __future__ import annotations

import bisect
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


def group_lines_geometric(strokes: list[Stroke], min_overlap: float = 0.5,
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


def group_lines(strokes: list[Stroke], keep: float = 2.0, win: float = 4.0, far: float = 1.0,
                min_seed: int = 5, rounds: int = 2, reorder: float = 4.0, small_mark: float = 0.35,
                **order_kw) -> list[Line]:
    """Steps 1-3 (module docstring): writing-order seeds, geometry's final say, in-line reorder."""
    if not strokes:
        return []
    info = []  # per stroke: x centre, median y, height
    for s in strokes:
        xs = [p[0] for p in s.points]
        ys = [p[1] for p in s.points]
        info.append(((min(xs) + max(xs)) / 2, _median(ys), max(ys) - min(ys)))
    t0 = max(_median([b[2] for b in info]), 1e-6)
    big = [b[2] >= small_mark * t0 for b in info]
    big_h = [b[2] for b, isbig in zip(info, big) if isbig]
    t = max(_median(big_h), 1e-6) if big_h else t0
    groups = _order_groups(strokes, small_mark=small_mark, **order_kw)

    def local(points, overall, cx, leave_out=None):
        """Median height of a line's big strokes within win x T of cx (not `leave_out`), and the
        extra cost when it has none there: its overall median plus far x T."""
        near = [my for x, my, j in points if abs(x - cx) <= win * t and j != leave_out]
        return (_median(near), 0.0) if near else (overall, far * t)

    for _ in range(rounds):
        seeds = []  # (stroke indices, [(x centre, median y, index) of its big strokes], overall median)
        for g in groups:
            points = [(info[j][0], info[j][1], j) for j in g if big[j]]
            if len(points) >= min_seed:
                seeds.append((g, points, _median([my for _, my, _ in points])))
        if not seeds:
            break
        seed_of = {j: k for k, (g, _, _) in enumerate(seeds) for j in g}
        new = [[] for _ in seeds]
        for j in range(len(strokes)):
            cx, my, _ = info[j]
            k0 = seed_of.get(j)
            if k0 is not None:
                lm, extra = local(seeds[k0][1], seeds[k0][2], cx, leave_out=j)
                if abs(lm - my) + extra <= keep * t:
                    new[k0].append(j)
                    continue
            best, best_d = 0, None
            for k, (_, points, overall) in enumerate(seeds):
                lm, extra = local(points, overall, cx, leave_out=j if k == k0 else None)
                d = abs(lm - my) + extra
                if best_d is None or d < best_d:
                    best, best_d = k, d
            new[best].append(j)
        groups = [g for g in new if g]

    ordered = sorted(groups, key=lambda g: _median([info[j][1] for j in g]))
    return [_line(reorder_line([strokes[j] for j in g], reorder)) for g in ordered]


def reorder_line(strokes: list[Stroke], k: float = 4.0) -> list[Stroke]:
    """Writing order, except a stroke starting more than k x T left of the line's furthest x so far
    (T = median stroke height in this line) goes back in at its x position: before the first stroke
    already placed that starts to its right."""
    if not strokes:
        return []
    t = _median([_height(s) for s in strokes])
    out: list[Stroke] = []
    reach = float("-inf")
    for s in strokes:
        x0, _, x1, _ = s.bbox()
        if x0 < reach - k * t:
            pos = next((q for q, o in enumerate(out) if o.bbox()[0] > x0), len(out))
            out.insert(pos, s)
        else:
            out.append(s)
            reach = max(reach, x1)
    return out


def _line(strokes: list[Stroke]) -> Line:
    line = Line()
    for s in strokes:
        line.add(s)
    return line


def group_lines_order(strokes: list[Stroke], **kw) -> list[Line]:
    """Step 1 alone (writing order + side join + orphan fold): `recognise --grouping order`."""
    return [_line([strokes[j] for j in g]) for g in _order_groups(strokes, **kw)]


def _order_groups(strokes: list[Stroke], back: float = 3.0, down: float = 0.4, up: float | None = 1.0,
                  recent: int = 6, side_dy: float = 1.8, side_xov: float = 0.15, orphan_strokes: int = 3,
                  small_mark: float = 0.35) -> list[list[int]]:
    """Step 1: stroke indices per line, top to bottom, each line in writing order."""
    if not strokes:
        return []
    n = len(strokes)
    info = []  # per stroke: x0, x1, y0, y1, median y
    for s in strokes:
        xs = [p[0] for p in s.points]
        ys = [p[1] for p in s.points]
        info.append((min(xs), max(xs), min(ys), max(ys), _median(ys)))
    hts = [b[3] - b[2] for b in info]
    t0 = max(_median(hts), 1e-6)
    big = [hts[i] >= small_mark * t0 for i in range(n)]
    big_h = [h for h, b in zip(hts, big) if b]
    t = max(_median(big_h), 1e-6) if big_h else t0
    walk = [i for i in range(n) if big[i]] or list(range(n))
    in_walk = set(walk)
    held = [i for i in range(n) if i not in in_walk]

    # 1. walk the big strokes in writing order
    pieces = [[walk[0]]]
    right = info[walk[0]][1]
    for i in walk[1:]:
        x0, x1, _, _, m = info[i]
        cur = pieces[-1]
        bigs = [j for j in cur if big[j]][-recent:] or cur[-recent:]
        lm = _median([info[j][4] for j in bigs])
        jumped = big[i] and x0 < right - back * t
        if jumped and (m > lm + down * t or (up is not None and m < lm - up * t)):
            pieces.append([i])
            right = x1
        else:
            cur.append(i)
            right = max(right, x1)

    # 2. small strokes go to a writing-order neighbour's line, the one at the closer height
    if held:
        piece_of = {j: k for k, p in enumerate(pieces) for j in p}
        mids = [_median([info[j][4] for j in p]) for p in pieces]
        for i in held:
            pos = bisect.bisect_left(walk, i)
            cands = sorted({piece_of[walk[q]] for q in (pos - 1, pos) if 0 <= q < len(walk)})
            k = min(cands, key=lambda k: abs(mids[k] - info[i][4]))
            pieces[k].append(i)

    def extent(p):
        return (min(info[j][0] for j in p), max(info[j][1] for j in p), _median([info[j][4] for j in p]))

    # 3a. pieces side by side at a similar height join
    changed = True
    while changed and len(pieces) > 1:
        changed = False
        for a in pieces:
            ax0, ax1, am = extent(a)
            for bi, b in enumerate(pieces):
                if b is a:
                    continue
                bx0, bx1, bm = extent(b)
                overlap = min(ax1, bx1) - max(ax0, bx0)
                if overlap <= side_xov * min(ax1 - ax0, bx1 - bx0) and abs(am - bm) <= side_dy * t:
                    a.extend(b)
                    del pieces[bi]
                    changed = True
                    break
            if changed:
                break
    # 3b. tiny pieces fold into the line at the nearest height
    changed = True
    while changed and len(pieces) > 1:
        changed = False
        for p in sorted(pieces, key=len):
            if len(p) > orphan_strokes:
                break
            pm = extent(p)[2]
            target = min((q for q in pieces if q is not p), key=lambda q: abs(extent(q)[2] - pm))
            target.extend(p)
            pieces[:] = [q for q in pieces if q is not p]
            changed = True
            break

    groups = [(extent(p)[2], sorted(p)) for p in pieces]
    groups.sort(key=lambda mg: mg[0])
    return [g for _, g in groups]


def _median(values: list[float]) -> float:
    """The upper median (no averaging), as in the version the parameters were chosen with."""
    v = sorted(values)
    return v[len(v) // 2]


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
