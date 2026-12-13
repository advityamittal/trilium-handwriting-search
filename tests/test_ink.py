import json
from pathlib import Path

import pytest

from trilium_hwr.ink import (InkFormatError, build_note, decode_points, encode_points,
                             parse_ink)

FIXTURES = Path(__file__).parent / "fixtures"


def golden():
    # Made by Trilium's own buildImportedStroke() + serializeImportedHandwriting() at commit
    # 17c99f7 (2026-12-09): a hand-made "hi", a highlighter, an image and a text box.
    return (FIXTURES / "golden_hi.json").read_text().strip()


def test_golden_note_parses():
    doc = parse_ink(golden())
    assert doc.version == 2 and doc.layout == "infinite"
    assert doc.image_count == 1
    assert doc.texts == ["<p>typed</p>"]
    assert [s.id for s in doc.strokes] == ["s1", "s2", "s3", "s4", "s5"]
    assert [s.id for s in doc.pen_strokes()] == ["s1", "s2", "s3", "s4"]
    hl = doc.strokes[4]
    assert hl.highlighter and hl.color == "#ffee00" and hl.width == 12


def test_golden_points_decode_to_world_units():
    s1 = parse_ink(golden()).strokes[0]
    assert s1.points == [(10.0, 10.0, 1.0), (10.0, 20.0, 230 / 255), (10.0, 30.0, 204 / 255)]


def test_repeated_point_was_dropped_by_trilium():
    stem = parse_ink(golden()).strokes[2]
    assert [(x, y) for x, y, _ in stem.points] == [(20.0, 20.0), (20.0, 25.0), (20.0, 30.0)]


def test_encode_matches_trilium_encoder_on_golden_strokes():
    for obj in json.loads(golden())["objects"]:
        if "p" in obj:
            assert encode_points(decode_points(obj["p"])) == obj["p"]


def test_build_note_round_trips():
    strokes = [[(1.25, 2.0, 0.5), (3.0, 4.55, 0.25)], [(0.0, 0.0, 1.0)]]
    doc = parse_ink(build_note(strokes))
    got = [[(x, y) for x, y, _ in s.points] for s in doc.strokes]
    assert got == [[(1.3, 2.0), (3.0, 4.6)], [(0.0, 0.0)]]  # tenth-of-a-unit precision, half up


def test_bad_points_skip_the_stroke_only():
    content = {"version": 2, "objects": [{"w": 1, "p": [1, 2, "x"]}, {"w": 1, "p": [10, 10, 255]}]}
    doc = parse_ink(content)
    assert len(doc.strokes) == 1 and doc.strokes[0].points == [(1.0, 1.0, 1.0)]


def test_unknown_object_types_and_later_versions_are_tolerated():
    content = {"version": 9, "objects": [{"o": "note-box", "id": "n1"}, {"w": 1, "p": [10, 10, 0]}]}
    doc = parse_ink(content)
    assert doc.version == 9 and len(doc.strokes) == 1


@pytest.mark.parametrize("bad", ["[]", '{"version":2}', '{"objects":[]}'])
def test_not_a_note(bad):
    with pytest.raises(InkFormatError):
        parse_ink(bad)
