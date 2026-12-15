"""The Trilium-native test set: real Trilium strokes written from a fixed sentence list.

The author writes block N of native_sentences.txt in a handwriting note titled hwr-set-0N, one
sentence per row, in order, then exports the parent note as a zip.

Two ways to score it:
- line by line (`label_note`, used by `eval --native`): each detected line is paired with its
  sentence. If the number of detected lines differs from the block's row count, the note is
  reported, never guessed at.
- whole notes (`run_native`, the `native` command, v0.45.0): each note goes through the same path a
  Trilium note would (`recognise_note`: line grouping, then the recogniser) and its text is scored
  against the block's rows joined by a space. Nothing needs pairing, so a note the grouping splits
  wrong still gets a score; how many lines were found is printed beside it.

Blocks have a kind (v0.45.0): sentences (1-5), list (6-7: short rows such as "- oat milk") and
corrections (8). In a corrections row, "[word]" is written into a gap after the whole note is done
(a real late correction) and "~word~" is written and then struck through. The reference text keeps
"[word]" as the word and drops "~word~": whatever the recogniser reads from a struck-through word
counts as errors, which is what crossings-out cost the search text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from importlib import resources

from .ink import parse_ink
from .intervals import Counts
from .lines import Line, group_lines
from .trilium_export import ExportedNote

TITLE = re.compile(r"^hwr-set-0*(\d+)$", re.IGNORECASE)
HEADER = re.compile(r"^## block (\d+)(?:\s*\((\w+)\))?\s*$")
KINDS = ("sentences", "list", "corrections")


class NativeSetMismatch(ValueError):
    pass


@dataclass
class Block:
    number: int
    kind: str
    rows: list[str]            # as written in native_sentences.txt (with any [ ] / ~ ~ marks)

    @property
    def texts(self) -> list[str]:
        """The reference text of each row: what the note should say once it is written."""
        return [reference_text(r) for r in self.rows]


@dataclass
class LabelledLine:
    block: int
    index: int        # 1-based position in the block
    text: str
    line: Line


def reference_text(row: str) -> str:
    """'[word]' -> word (written in later); '~word~' -> nothing (struck through); spaces collapsed."""
    if row.count("~") % 2 or row.count("[") != row.count("]") or re.search(r"\[[^\]]*\[|\][^\[]*\]", row):
        raise ValueError(f"unbalanced [ ] or ~ ~ in {row!r}")
    text = re.sub(r"~[^~]*~", " ", row)
    text = re.sub(r"\[([^\]]*)\]", r"\1", text)
    return " ".join(text.split())


def load_blocks(text: str | None = None) -> dict[int, Block]:
    """Block number -> Block, from native_sentences.txt (or the given text)."""
    if text is None:
        text = resources.files(__package__).joinpath("native_sentences.txt").read_text(encoding="utf-8")
    blocks: dict[int, Block] = {}
    current = None
    for raw in text.splitlines():
        m = HEADER.match(raw)
        if m:
            kind = m.group(2) or "sentences"
            if kind not in KINDS:
                raise ValueError(f"block {m.group(1)}: unknown kind {kind!r} (known: {', '.join(KINDS)})")
            current = Block(int(m.group(1)), kind, [])
            blocks[current.number] = current
        elif raw.strip() and not raw.startswith("#"):
            if current is None:
                raise ValueError("sentence before the first '## block' header")
            row = raw.strip()
            if current.kind != "corrections" and re.search(r"[\[\]~]", row):
                raise ValueError(f"block {current.number}: [ ] and ~ ~ marks belong in a corrections block: {row!r}")
            reference_text(row)  # refuses unbalanced marks
            current.rows.append(row)
    return blocks


def load_sentences(text: str | None = None) -> dict[int, list[str]]:
    """Block number -> reference text of each row (marks resolved)."""
    return {n: b.texts for n, b in load_blocks(text).items()}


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


# ---- whole notes (v0.45.0) ----

@dataclass
class NoteScore:
    """One set note read whole, under each grouping."""
    title: str
    block: int
    kind: str
    rows: int
    reference: str
    counts: dict[str, Counts] = field(default_factory=dict)
    lines_found: dict[str, int] = field(default_factory=dict)
    text: dict[str, str] = field(default_factory=dict)
    line_errors: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def note_counts(reference: str, hypothesis: str) -> Counts:
    from . import score
    ref, hyp = score.normalise(reference), score.normalise(hypothesis)
    hits, queries = score.hit_rate(ref, hyp)
    return Counts(edits=score._edit_distance(ref, hyp), chars=len(ref),
                  word_edits=score._edit_distance(ref.split(), hyp.split()), words=len(ref.split()),
                  hits=hits, queries=queries)


def run_native(recogniser, notes: list[ExportedNote], groupings=("robust",), blocks: dict | None = None) -> dict:
    """{"scored": [NoteScore] in block order, "skipped": [(title, why)], "missing": [block numbers]}.
    A note's text joins its lines with a space (both sides through score.normalise), like the page test.
    The lines-found count is the grouping's own (also for a page recogniser, which gets the grouped lines)."""
    from .recognise import GROUPINGS, recognise_note
    unknown = [g for g in groupings if g not in GROUPINGS]
    if unknown:
        raise ValueError(f"unknown grouping(s): {', '.join(unknown)} (known: {', '.join(GROUPINGS)})")
    blocks = load_blocks() if blocks is None else blocks
    scored: dict[int, NoteScore] = {}
    skipped: list[tuple[str, str]] = []
    for note in notes:
        m = TITLE.match(note.title.strip())
        if not m:
            skipped.append((note.title, "not titled hwr-set-0N"))
            continue
        n = int(m.group(1))
        if n not in blocks:
            skipped.append((note.title, f"there is no block {n}"))
            continue
        if n in scored:
            skipped.append((note.title, f"a second note for block {n} (only the first is scored)"))
            continue
        b = blocks[n]
        try:
            strokes = parse_ink(note.content).pen_strokes()
        except ValueError as e:  # InkFormatError, or JSON that isn't JSON
            skipped.append((note.title, f"not a readable handwriting note ({e})"))
            continue
        s = NoteScore(title=note.title, block=n, kind=b.kind, rows=len(b.rows), reference=" ".join(b.texts))
        for g in groupings:
            nt = recognise_note(note.content, recogniser, note.title, group=GROUPINGS[g])
            hyp = " ".join(l.text for l in nt.lines if l.text)
            s.text[g] = hyp
            s.counts[g] = note_counts(s.reference, hyp)
            s.lines_found[g] = len(GROUPINGS[g](strokes))
            s.line_errors[g] = len(nt.errors)
            s.seconds[g] = nt.seconds
        scored[n] = s
    return {"scored": [scored[k] for k in sorted(scored)], "skipped": skipped,
            "missing": sorted(set(blocks) - set(scored))}


def _cell(c: Counts, found: int | None = None, rows: int | None = None) -> str:
    r = c.rates()
    lines = "" if found is None else f"  lines {found}/{rows}"
    return f"CER {r['cer']:.4f}  hit {r['hit_rate']:6.1%}{lines}"


def format_native(report: dict, groupings, show_text: bool = False) -> list[str]:
    from .pages import LABELS
    scored = report["scored"]
    width = 44
    out = ["note           kind         rows  " + "  ".join(f"{LABELS.get(g, g):<{width}}" for g in groupings)]
    for s in scored:
        out.append(f"{s.title:<14} {s.kind:<12} {s.rows:<5} " + "  ".join(
            f"{_cell(s.counts[g], s.lines_found[g], s.rows):<{width}}" for g in groupings))
        if show_text:
            for g in groupings:
                out.append(f"    {g}: {s.text[g] or '(no text recognised)'}")
    if scored:
        out.append("totals (CER = edits / reference characters over the notes; hit-rate = words of 4+ letters found; "
                   "split right = notes with as many lines as rows):")
        kinds = [k for k in KINDS if any(s.kind == k for s in scored)]
        for label, group in [(k, [s for s in scored if s.kind == k]) for k in kinds] + [("all", scored)]:
            cells = []
            for g in groupings:
                t = Counts()
                for s in group:
                    t.add(s.counts[g])
                right = sum(s.lines_found[g] == s.rows for s in group)
                cells.append(f"{_cell(t)}  split right {right}/{len(group)}")
            head = f"{label} ({len(group)} note{'s' if len(group) != 1 else ''}, {sum(s.rows for s in group)} rows)"
            out.append(f"  {head:<33}" + "  ".join(f"{c:<{width + 6}}" for c in cells))
    errors = sum(v for s in scored for v in s.line_errors.values())
    if errors:
        out.append(f"note: {errors} line(s) raised during recognition and were read as empty text")
    for title, why in report["skipped"]:
        out.append(f"not scored: {title!r}: {why}")
    if report["missing"]:
        out.append("blocks not written yet: " + ", ".join(str(b) for b in report["missing"]))
    return out


def native_json(report: dict) -> dict:
    def note(s: NoteScore) -> dict:
        return {"title": s.title, "block": s.block, "kind": s.kind, "rows": s.rows, "reference": s.reference,
                "groupings": {g: {"text": s.text[g], "lines_found": s.lines_found[g], "line_errors": s.line_errors[g],
                                  "seconds": round(s.seconds[g], 4),
                                  "counts": [s.counts[g].edits, s.counts[g].chars, s.counts[g].word_edits,
                                             s.counts[g].words, s.counts[g].hits, s.counts[g].queries],
                                  **s.counts[g].rates()}
                              for g in s.counts}}
    return {"counts_format": ["edits", "chars", "word_edits", "words", "hits", "queries"],
            "notes": [note(s) for s in report["scored"]],
            "skipped": [{"title": t, "why": w} for t, w in report["skipped"]], "missing_blocks": report["missing"]}
