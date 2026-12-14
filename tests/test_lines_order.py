"""Line grouping: `group_lines` (the default since v0.42.0: writing-order seeds, geometry's final
say, late strokes put back in place) and `group_lines_order` (its writing-order step alone).

The pages here are hand-made: rows of one-stroke "letters" with x-height, ascender and descender
shapes, written left to right. They check the rules, never accuracy (README, "Splitting a note into
lines", has the measured numbers on real handwriting)."""
import random

import pytest

from trilium_hwr.ink import Stroke
from trilium_hwr.lines import group_lines, group_lines_geometric, group_lines_order, reorder_line

BOTH = pytest.mark.parametrize("group", [group_lines, group_lines_order], ids=["robust", "order"])

# letter kinds: (top, bottom) relative to the baseline, y grows downwards
KINDS = {"x": (-10, 0), "asc": (-18, 0), "desc": (-10, 7)}
PATTERN = ["x", "asc", "x", "desc", "x", "x", "asc", "desc", "x", "asc", "x", "x"]


def letter(x, base, kind, sid):
    top, bottom = KINDS[kind]
    pts = [(x, base + top), (x + 2, base + bottom), (x + 4, base + top), (x + 5, base + bottom)]
    return Stroke(points=[(px, py, 0.5) for px, py in pts], width=1.5, id=sid)


def row(r, base, words=4, letters=4, x0=0.0):
    """One written line: `words` words of `letters` letters, 7 units per letter, 6 between words."""
    out, x, k = [], x0, 0
    for w in range(words):
        for i in range(letters):
            out.append(letter(x, base, PATTERN[(k + r) % len(PATTERN)], f"r{r}-{k}"))
            x += 7
            k += 1
        x += 6
    return out


def ids(lines):
    return [[s.id for s in line.strokes] for line in lines]


def page(rows=4, pitch=25.0, order=None):
    """Rows written in `order` (default top to bottom); returns (strokes, expected ids per row)."""
    rows_strokes = [row(r, 30 + r * pitch) for r in range(rows)]
    strokes = [s for r in (order or range(rows)) for s in rows_strokes[r]]
    return strokes, [[s.id for s in rs] for rs in rows_strokes]


@BOTH
def test_lines_written_in_order(group):
    strokes, want = page()
    assert ids(group(strokes)) == want


@BOTH
def test_lines_written_in_a_shuffled_order_come_back_top_to_bottom(group):
    order = [2, 0, 3, 1]
    strokes, want = page(order=order)
    got = group(strokes)
    assert ids(got) == want  # each row's strokes in writing order, rows top to bottom
    assert [l.top for l in got] == sorted(l.top for l in got)


@BOTH
def test_every_shuffle_of_six_rows(group):
    rng = random.Random(7)
    for _ in range(20):
        order = list(range(6))
        rng.shuffle(order)
        strokes, want = page(rows=6, order=order)
        assert ids(group(strokes)) == want, order


@BOTH
def test_touching_lines_stay_apart(group):
    # pitch 22: each row's descenders reach 3 units into the next row's ascenders
    strokes, want = page(pitch=22.0)
    assert ids(group(strokes)) == want


@BOTH
def test_a_line_starting_with_a_small_stroke(group):
    strokes, want = page(rows=3)
    quote = Stroke(points=[(-4, 50, 0.5), (-3, 52, 0.5)], width=1.5, id="quote")  # an opening quote, row 1
    first_of_row1 = strokes.index(next(s for s in strokes if s.id == "r1-0"))
    strokes.insert(first_of_row1, quote)
    want[1].insert(0, "quote")
    assert ids(group(strokes)) == want


def test_an_i_dot_added_at_the_end_of_a_line_stays_in_it_and_goes_over_its_letter():
    strokes, want = page(rows=3)
    dot = Stroke(points=[(15, 63, 0.5), (15.5, 63.5, 0.5)], width=1.5, id="dot")  # above an early letter of row 1
    last_of_row1 = strokes.index(next(s for s in strokes if s.id == "r1-15"))
    strokes.insert(last_of_row1 + 1, dot)
    got = ids(group_lines_order(strokes))
    assert len(got) == 3 and got[1] == want[1] + ["dot"]          # writing order alone: last
    got = ids(group_lines(strokes))
    assert len(got) == 3 and got[1] == want[1][:3] + ["dot"] + want[1][3:]   # put back at x 15: after r1-2 (x 14)


def test_an_i_dot_added_right_after_its_word_keeps_writing_order():
    # the dot jumps back less than 4 letter heights (to the word just written): normal writing, left alone
    strokes, want = page(rows=2)
    dot = Stroke(points=[(60, 37, 0.5), (60.5, 37.5, 0.5)], width=1.5, id="dot")  # over word 2 of row 0
    after_word2 = strokes.index(next(s for s in strokes if s.id == "r0-7"))
    strokes.insert(after_word2 + 1, dot)
    want[0].insert(8, "dot")
    assert ids(group_lines(strokes)) == want


def test_known_limit_a_word_added_later_to_the_right_of_an_earlier_line():
    # Row 0 gets one more word after row 2 was written, to the right of everything: no jump back left,
    # and the word's own letters are all the ink near it, so it stays with the line being written
    # (row 2). Recorded as a limit, not a goal.
    strokes, want = page(rows=3)
    extra = row(0, 30, words=1, letters=4, x0=200)
    for i, s in enumerate(extra):
        s.id = f"late-{i}"
    for group in (group_lines, group_lines_order):
        got = ids(group(strokes + extra))
        assert got[0] == want[0] and got[2] == want[2] + [s.id for s in extra]


@BOTH
def test_a_line_finished_after_the_next_one_was_started(group):
    # row 0's first two words, then all of row 1, then back up for row 0's last two words
    r0, r1 = row(0, 30), row(1, 55)
    strokes = r0[:8] + r1 + r0[8:]
    assert ids(group(strokes)) == [[s.id for s in r0], [s.id for s in r1]]


def test_a_letter_redone_later_goes_back_to_its_line_and_its_place():
    strokes, want = page(rows=3)
    fix = letter(40, 30, "asc", "fix")  # back in row 0, over its existing letters, after row 2
    got = ids(group_lines_order(strokes + [fix]))
    assert len(got) == 3 and got[0] == want[0] + ["fix"]
    got = ids(group_lines(strokes + [fix]))
    assert len(got) == 3 and got[0] == want[0][:5] + ["fix"] + want[0][5:]   # before r0-5, the first letter right of x 40


def test_late_corrections_on_several_lines():
    # three letters, on rows 0, 1 and 2, rewritten after the whole page: writing order alone opens
    # lines for them and mixes them in; the default puts each back on its row, at its place
    strokes, want = page(rows=4)
    late_ids = ["r0-5", "r1-9", "r2-2"]  # x-height letters, well left of where their rows ended
    late = [s for s in strokes if s.id in late_ids]
    ink = [s for s in strokes if s.id not in late_ids] + late
    assert ids(group_lines(ink)) == want
    assert ids(group_lines_order(ink)) != want


def test_reorder_line_puts_a_late_stroke_back_and_leaves_the_rest():
    r = row(0, 30)
    late = r[5]
    written = r[:5] + r[6:] + [late]
    assert [s.id for s in reorder_line(written)] == [s.id for s in r]
    assert [s.id for s in reorder_line(r)] == [s.id for s in r]            # in order: unchanged
    assert [s.id for s in reorder_line(written, k=100)] == [s.id for s in written]  # jump under k x T: kept
    assert reorder_line([]) == []


def test_reorder_line_leaves_normal_writing_alone():
    # crossing a t and dotting an i at the end of each word: short jumps back, kept in writing order
    r = row(0, 30, words=3)
    ink, want = [], []
    for w in range(3):
        word = r[w * 4:(w + 1) * 4]
        x = word[0].bbox()[0]
        cross = Stroke(points=[(x + 6, 24, 0.5), (x + 11, 24, 0.5)], width=1.5, id=f"cross-{w}")
        dot = Stroke(points=[(x + 1, 17, 0.5), (x + 1.4, 17.4, 0.5)], width=1.5, id=f"dot-{w}")
        ink += word + [cross, dot]
    assert [s.id for s in reorder_line(ink)] == [s.id for s in ink]
    assert ids(group_lines(ink)) == [[s.id for s in ink]]


@BOTH
def test_empty_single_and_all_small(group):
    assert group([]) == []
    one = [letter(0, 10, "x", "a")]
    assert ids(group(one)) == [["a"]]
    dots = [Stroke(points=[(i * 5.0, 0, 0.5), (i * 5.0 + 0.2, 0.2, 0.5)], width=1, id=str(i)) for i in range(4)]
    assert ids(group(dots)) == [["0", "1", "2", "3"]]


@BOTH
def test_line_interface_matches_the_geometric_grouping(group):
    strokes, _ = page(rows=2)
    for a, b in zip(group(strokes), group_lines_geometric(strokes)):
        assert (a.top, a.bottom, a.bbox(), a.height) == (b.top, b.bottom, b.bbox(), b.height)


def test_known_limit_very_short_lines():
    # A list of one short word per line: each line is narrower than 3 letter heights and has at most
    # 3 strokes, so writing order can't separate them. The geometric grouping can when rows don't touch.
    strokes = [s for r in range(4) for s in row(r, 30 + r * 30, words=1, letters=3)]
    want = [[f"r{r}-{k}" for k in range(3)] for r in range(4)]
    assert ids(group_lines_geometric(strokes)) == want
    assert len(group_lines(strokes)) < 4 and len(group_lines_order(strokes)) < 4


def test_a_long_descender_reaching_into_the_next_line_stays_in_its_line():
    # a separate stroke from the baseline down past the next row's baseline (a long "g" tail): the
    # next row's height is closer, but it is within 2 letter heights of its own line, so it stays
    strokes, want = page(rows=2, pitch=22.0)
    tail = Stroke(points=[(30, 30, 0.5), (31, 42, 0.5), (32, 54, 0.5)], width=1.5, id="tail")
    after = strokes.index(next(s for s in strokes if s.id == "r0-4"))
    strokes.insert(after + 1, tail)
    want[0].insert(5, "tail")
    for group in (group_lines, group_lines_order):
        assert ids(group(strokes)) == want


def test_a_late_stroke_is_judged_without_itself():
    # a letter rewritten on row 0 (x 100) after the last row, which is short (two words, ends near
    # x 55): writing order puts it in the last row's piece, and with no other ink of that row near
    # x 100 only the stroke itself would vouch for it there; left out, it goes back to row 0
    rows_strokes = [row(0, 30), row(1, 60), row(2, 90, words=2)]
    fix = letter(100, 30, "x", "fix")
    ink = [s for r in rows_strokes for s in r] + [fix]
    want = [[s.id for s in r] for r in rows_strokes]
    want[0].append("fix")   # x 100 is within 4 letter heights of row 0's end (x 131): kept last
    assert ids(group_lines_order(ink))[2][-1] == "fix"
    assert ids(group_lines(ink)) == want
    # the same with the short row written last, at the top: the stroke belongs to a row below its piece
    rows_strokes = [row(0, 30, words=2), row(1, 60), row(2, 90)]
    fix = letter(100, 90, "x", "fix")
    ink = [s for r in (1, 2, 0) for s in rows_strokes[r]] + [fix]
    want = [[s.id for s in r] for r in rows_strokes]
    want[2].append("fix")
    assert ids(group_lines_order(ink))[0][-1] == "fix"
    assert ids(group_lines(ink)) == want


def test_reorder_line_measures_the_jump_from_the_furthest_x_so_far():
    # a long stroke, a short one ending left of it, then a jump back: measured from the long stroke's end
    def mark(x0, x1, sid):
        return Stroke(points=[(x0, 0, 0.5), (x1, 5, 0.5)], width=1.0, id=sid)
    ink = [mark(0, 100, "a"), mark(85, 88, "b"), mark(70, 72, "c")]
    assert [s.id for s in reorder_line(ink)] == ["a", "c", "b"]
