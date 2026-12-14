from trilium_hwr.ink import Stroke
from trilium_hwr.lines import group_lines_geometric as group_lines  # the height-only grouping (v0.6.0-v0.41.x)
from trilium_hwr.render import render_strokes


def vstroke(x, y0, y1, sid):
    return Stroke(points=[(x, y0, 0.5), (x, (y0 + y1) / 2, 0.5), (x, y1, 0.5)], width=2, id=sid)


def dot(x, y, sid):
    return Stroke(points=[(x, y, 0.5), (x + 0.5, y + 0.5, 0.5)], width=2, id=sid)


def test_two_lines_top_to_bottom_writing_order_kept():
    # Line 2 written first, then line 1; within line 1 the second stroke is left of the first.
    strokes = [vstroke(0, 100, 130, "b1"), vstroke(30, 10, 40, "a1"), vstroke(5, 12, 38, "a2"),
               vstroke(20, 102, 128, "b2")]
    lines = group_lines(strokes)
    assert [[s.id for s in l.strokes] for l in lines] == [["a1", "a2"], ["b1", "b2"]]


def test_dot_joins_line_below_it():
    strokes = [vstroke(0, 20, 40, "stem"), dot(0, 12, "dot"), vstroke(10, 20, 40, "x"),
               vstroke(0, 120, 140, "next")]
    lines = group_lines(strokes)
    assert [[s.id for s in l.strokes] for l in lines] == [["stem", "dot", "x"], ["next"]]


def test_row_starting_low_is_still_one_line():
    # Found on synthetic notes (v0.6.0): an x-height stroke processed first opened a narrow line,
    # and a tall letter overlapping it by less than half its own height opened a second one.
    strokes = [vstroke(0, 105, 114, "n"), vstroke(10, 100, 120, "H"), vstroke(20, 106, 114, "o"),
               vstroke(30, 100, 121, "k"), vstroke(0, 200, 220, "next")]
    lines = group_lines(strokes)
    assert [[s.id for s in l.strokes] for l in lines] == [["n", "H", "o", "k"], ["next"]]


def test_close_rows_touching_by_a_descender_stay_apart():
    # Row 1's "g" tail reaches 4 units into row 2's ascenders (20-unit rows): two lines, not one.
    strokes = [vstroke(0, 100, 120, "a1"), vstroke(10, 110, 128, "g"), vstroke(20, 100, 120, "a2"),
               vstroke(0, 124, 144, "b1"), vstroke(10, 124, 144, "b2")]
    lines = group_lines(strokes)
    assert [[s.id for s in l.strokes] for l in lines] == [["a1", "g", "a2"], ["b1", "b2"]]


def test_empty():
    assert group_lines([]) == []


def test_render_size_and_ink():
    img = render_strokes([vstroke(0, 0, 10, "a"), vstroke(20, 0, 10, "b")], height=64, pad=8)
    assert img.size == (2 * 8 + 96, 64)  # 20 units wide at 4.8 px per unit
    assert img.getextrema() == (0, 255)


def test_render_single_point_stroke():
    img = render_strokes([Stroke(points=[(5, 5, 1.0)], width=2)], height=32)
    assert img.getextrema()[0] == 0
