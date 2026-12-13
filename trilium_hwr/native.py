"""The Trilium-native test set: real Trilium strokes written from a fixed sentence list.

The author writes block N of native_sentences.txt in a handwriting note titled hwr-set-0N, one
sentence per row, in order, then exports the parent note as a zip. This module pairs each
detected line with its sentence. If the number of detected lines differs from the block's
sentence count, the note is reported, never guessed at.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources

from .ink import parse_ink
from .lines import Line, group_lines
from .trilium_export import ExportedNote

TITLE = re.compile(r"^hwr-set-0*(\d+)$", re.IGNORECASE)


class NativeSetMismatch(ValueError):
    pass


@dataclass
class LabelledLine:
    block: int
    index: int        # 1-based position in the block
    text: str
    line: Line


def load_sentences(text: str | None = None) -> dict[int, list[str]]:
    """Block number -> sentences, from native_sentences.txt (or the given text)."""
    if text is None:
        text = resources.files(__package__).joinpath("native_sentences.txt").read_text(encoding="utf-8")
    blocks: dict[int, list[str]] = {}
    current = None
    for raw in text.splitlines():
        m = re.match(r"^## block (\d+)\s*$", raw)
        if m:
            current = int(m.group(1))
            blocks[current] = []
        elif raw.strip() and not raw.startswith("#"):
            if current is None:
                raise ValueError("sentence before the first '## block' header")
            blocks[current].append(raw.strip())
    return blocks


def label_note(note: ExportedNote, blocks: dict[int, list[str]]) -> list[LabelledLine]:
    m = TITLE.match(note.title.strip())
    if not m:
        raise NativeSetMismatch(f"{note.title!r} is not titled hwr-set-0N")
    block = int(m.group(1))
    if block not in blocks:
        raise NativeSetMismatch(f"{note.title!r}: there is no block {block}")
    sentences = blocks[block]
    lines = group_lines(parse_ink(note.content).pen_strokes())
    if len(lines) != len(sentences):
        raise NativeSetMismatch(
            f"{note.title!r}: {len(lines)} lines found, block {block} has {len(sentences)} sentences")
    return [LabelledLine(block=block, index=i + 1, text=s, line=l)
            for i, (s, l) in enumerate(zip(sentences, lines))]
