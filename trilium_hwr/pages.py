"""v0.44.0: the page test as a command. Whole pages of real handwriting through the whole-note path.

Each form (one writer's lines) of an IAM-OnDB-shaped part is stacked into one page the way the
README's "Splitting a note into lines" test built them (jscheck.page_strokes: median line height 60
units, every line left-aligned at x 0, one line every `pitch` x 60 units), written out as a Trilium
note (ink.build_note) and read back through recognise_note with each line grouping. Simulated late
corrections move a share of the page's strokes to the end of the writing order, with
random.Random(crc32(form) ^ round(pitch x 100)), so a page always gets the same late strokes.

Per condition (late share x pitch) and grouping it reports page CER (edits over all pages / reference
characters; reference = the form's lines joined by one space, both sides through score.normalise),
the search hit-rate per page, and how many pages came out with the right number of lines. The
known-lines CER is the same pages read line by line from the true lines, strokes in their original
order (no grouping, no corrections): the floor a grouping can reach.

It reproduces the test; it doesn't tune anything. Every page is one form, so on a folder whose forms
are one writer each (the held-out IAM-OnDB writers) a paired interval over pages resamples writers.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

from . import score
from .evaluate import Item, group_items
from .ink import build_note
from .intervals import Counts, paired_bootstrap
from .jscheck import page_strokes
from .recognise import GROUPINGS, recognise_note

PITCHES = (1.0, 1.25, 1.5)
LATES = (0.0, 0.02, 0.05)
LABELS = {"robust": "robust (default)", "order": "writing order", "geometric": "height only"}


@dataclass
class PageRow:
    """One grouping under one condition: per-page counts, keyed by form."""
    pages: dict[str, Counts] = field(default_factory=dict)
    right: int = 0          # pages split into the right number of lines
    lines_found: int = 0
    errors: int = 0         # lines whose recognition raised (kept as empty text, as in recognise_note)

    def total(self) -> Counts:
        t = Counts()
        for c in self.pages.values():
            t.add(c)
        return t


def late_seed(form: str, pitch: float) -> int:
    return zlib.crc32(form.encode("utf-8")) ^ round(pitch * 100)


def page_note(rows: list[Item], pitch: float, late: float, form: str) -> str:
    lines = [[s.points for s in it.strokes] for it in rows]
    return build_note(page_strokes(lines, pitch=pitch, late=late, seed=late_seed(form, pitch)))


def _counts(ref: str, hyp: str) -> Counts:
    ref, hyp = score.normalise(ref), score.normalise(hyp)
    hits, queries = score.hit_rate(ref, hyp)
    return Counts(edits=score._edit_distance(ref, hyp), chars=len(ref), hits=hits, queries=queries)


def reference(rows: list[Item]) -> str:
    return " ".join(it.text for it in rows)


def known_lines(recogniser, forms: list[tuple[str, list[Item]]]) -> PageRow:
    row = PageRow()
    for form, rows in forms:
        hyp = " ".join(recogniser.recognise_line(it.strokes) for it in rows)
        row.pages[form] = _counts(reference(rows), hyp)
        row.right += 1
        row.lines_found += len(rows)
    return row


def run_condition(recogniser, forms: list[tuple[str, list[Item]]], pitch: float, late: float,
                  groupings: list[str]) -> dict[str, PageRow]:
    out = {g: PageRow() for g in groupings}
    for form, rows in forms:
        note = page_note(rows, pitch, late, form)
        for g in groupings:
            nt = recognise_note(note, recogniser, form, group=GROUPINGS[g])
            r = out[g]
            r.pages[form] = _counts(reference(rows), nt.text)
            r.lines_found += len(nt.lines)
            r.right += len(nt.lines) == len(rows)
            r.errors += len(nt.errors)
    return out


def run_page_test(recogniser, items: list[Item], pitches=PITCHES, lates=LATES,
                  groupings=tuple(GROUPINGS), progress=None) -> dict:
    """{"pages", "lines", "known": PageRow, "conditions": [(late, pitch, {grouping: PageRow})]}."""
    unknown = [g for g in groupings if g not in GROUPINGS]
    if unknown:
        raise ValueError(f"unknown grouping(s): {', '.join(unknown)} (known: {', '.join(GROUPINGS)})")
    forms = group_items(items)
    report = {"pages": len(forms), "lines": sum(len(r) for _, r in forms),
              "known": known_lines(recogniser, forms), "conditions": []}
    for late in lates:
        for pitch in pitches:
            rows = run_condition(recogniser, forms, pitch, late, list(groupings))
            report["conditions"].append((late, pitch, rows))
            if progress:
                progress(late, pitch, rows)
    return report


def _cell(row: PageRow, pages: int) -> str:
    t = row.total().rates()
    return f"{t['cer']:.4f} {t['hit_rate']:6.1%} ({row.right}/{pages})"


def format_report(report: dict, groupings, ci: bool = False, unit: str = "page") -> list[str]:
    n = report["pages"]
    k = report["known"].total().rates()
    out = [f"known lines (true lines, original stroke order, joined): CER {k['cer']:.4f}  "
           f"search hit-rate {k['hit_rate']:.1%}",
           "page CER, search hit-rate (pages split into the right number of lines):",
           "late  pitch  " + "  ".join(f"{LABELS.get(g, g):<26}" for g in groupings)]
    for late, pitch, rows in report["conditions"]:
        out.append(f"{late:<5.0%} {str(pitch):<6} " + "  ".join(f"{_cell(rows[g], n):<26}" for g in groupings))
    errors = sum(r.errors for _, _, rows in report["conditions"] for r in rows.values())
    if errors:
        out.append(f"note: {errors} line(s) raised during recognition and were read as empty text")
    if ci and len(groupings) > 1:
        first = groupings[0]
        out.append(f"{first} minus each other grouping, page CER, paired 95% bootstrap interval "
                   f"(resampling the {n} pages = {unit}s, 2000 draws, seed 20261213):")
        for late, pitch, rows in report["conditions"]:
            for g in groupings[1:]:
                d = paired_bootstrap(rows[first].pages, rows[g].pages)["cer"]
                excl = "yes" if d[4] < 0 or d[3] > 0 else "no"
                out.append(f"  late {late:.0%} pitch {pitch:g} vs {g}: {d[2] * 100:+.2f} "
                           f"[{d[3] * 100:+.2f}, {d[4] * 100:+.2f}] points (excludes 0: {excl})")
    return out


def report_json(report: dict) -> dict:
    """Plain JSON: per-page [edits, chars, hits, queries] for each condition and grouping, so any other
    comparison can be made later without re-running."""
    def row(r: PageRow) -> dict:
        t = r.total()
        return {"page_cer": t.rates()["cer"], "hit_rate": t.rates()["hit_rate"], "pages_right_line_count": r.right,
                "lines_found": r.lines_found, "line_errors": r.errors,
                "per_page": {f: [c.edits, c.chars, c.hits, c.queries] for f, c in sorted(r.pages.items())}}
    return {"pages": report["pages"], "lines": report["lines"], "known_lines": row(report["known"]),
            "conditions": [{"late": late, "pitch": pitch, "groupings": {g: row(r) for g, r in rows.items()}}
                           for late, pitch, rows in report["conditions"]]}
