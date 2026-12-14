"""The eval harness: run a recogniser over a test set, keep every hypothesis, score them.

Test sets are the ones pre-registered in eval.md: an IAM-OnDB part chosen by the database's
own task lists (never a random split), the Trilium-native set from a Trilium export, or BRUSH
(trilium_hwr/brush.py) as a second, held-out test set of other writers on a stylus tablet.
Hypotheses are written to a JSON-lines file first and scored second, so a run is never lost and
can be re-scored (e.g. with a lowercase variant, or after a scoring change) without re-running.

Scoring uses trilium_hwr.score (normalise, cer, wer, corpus_cer, hit_rate; written in
the 2026-12-09 pairing session). Two numbers come out of a run:
- strict corpus CER / WER over lines (the recogniser's accuracy);
- the search hit-rate per form or note (what a user feels): each form (IAM-OnDB) or note
  (Trilium-native set) is one searchable document; its lines' references and hypotheses are
  joined in line order, every distinct word of >= 4 letters in the reference is a query, and a
  hit means the recognised text holds that word (case-insensitive, whole word). Hits and queries
  are summed over all forms/notes (micro average).
Page recognisers (tesseract-page) are run once per form/note (run_pages) and scored per page;
the hit-rate is computed the same way, so line and page recognisers compare like for like there.
If score.py ever fails to import its functions, runs still complete and say so instead of
printing a number.
"""
from __future__ import annotations

import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, score
from .baselines import Recogniser, format_model_files
from .ink import Stroke
from .brush import iter_drawings
from .iamondb import LINE_ID, assign_by_lists, iter_samples, load_split_lists, parse_csr_lines
from .native import NativeSetMismatch, label_note, load_sentences
from .trilium_export import iter_handwriting_notes


@dataclass
class Item:
    id: str
    group: str        # IAM-OnDB form or Trilium note: the unit a search would return
    text: str
    strokes: list[Stroke]


@dataclass
class Result:
    id: str
    group: str
    ref: str
    hyp: str
    seconds: float
    error: str | None = None


class DataError(ValueError):
    pass


def iamondb_items(root: Path, splits: Path, part: str) -> tuple[list[Item], dict]:
    """Labelled lines of one official part. Lines in no list are counted, not used."""
    parts = load_split_lists(splits)
    if part not in parts:
        raise DataError(f"part {part!r} not found; the lists give {sorted(parts)}")
    skipped: list[str] = []
    items, unlisted = [], 0
    for s in iter_samples(root, skipped):
        where = assign_by_lists(s.line_id, parts)
        if where is None:
            unlisted += 1
        elif where == part:
            items.append(Item(id=s.line_id, group=s.form_id, text=s.text, strokes=s.strokes))
    return items, {"set": "iamondb", "part": part, "unlabelled_lines": len(skipped),
                   "lines_in_no_list": unlisted}


def native_items(export: Path) -> tuple[list[Item], dict]:
    """The Trilium-native set. Any note that doesn't pair cleanly stops the run (fix and
    re-export it): eval.md says flagged notes are fixed, never dropped silently."""
    blocks = load_sentences()
    items: list[Item] = []
    problems = []
    for note in iter_handwriting_notes(export):
        try:
            for l in label_note(note, blocks):
                items.append(Item(id=f"{note.title}#{l.index:02d}", group=note.title, text=l.text,
                                  strokes=l.line.strokes))
        except NativeSetMismatch as e:
            problems.append(str(e))
    if problems:
        raise DataError("fix these notes and export again:\n  " + "\n  ".join(problems))
    return items, {"set": "trilium-native", "notes": len({i.group for i in items})}


def brush_items(root: Path) -> tuple[list[Item], dict]:
    """Every readable BRUSH drawing (one sentence each). Each drawing is its own search document
    for the hit-rate: grouping a writer's sentences would let one recognised copy of a repeated
    word count for all of them. Unreadable files are counted and named, never silently dropped.
    v0.31.0: drawings on the BRUSH authors' own leave-out list (brush.AUTHORS_EXCLUDED) stay in;
    their ids are recorded so the summary can print the score without them beside the full one."""
    skipped: list[tuple[str, str]] = []
    items, writers, noted, excluded = [], set(), 0, []
    for d in iter_drawings(Path(root), skipped):
        items.append(Item(id=d.line_id, group=d.line_id, text=d.text, strokes=d.strokes))
        writers.add(d.writer)
        noted += bool(d.notes)
        if d.authors_excluded:
            excluded.append(d.line_id)
    if not items and not skipped:
        raise DataError(f"no BRUSH drawings under {root} (expect BRUSH/<writer>/<drawing> files)")
    return items, {"set": "brush", "part": "all", "writers": len(writers), "unreadable_files": len(skipped),
                   "unreadable_examples": [f"{f}: {why}" for f, why in skipped[:3]],
                   "drawings_with_label_notes": noted, "authors_excluded": len(excluded),
                   "authors_excluded_ids": excluded}


def run(recogniser: Recogniser, items: list[Item], jobs: int = 1) -> list[Result]:
    def one(item: Item) -> Result:
        t0 = time.perf_counter()
        try:
            hyp, err = recogniser.recognise_line(item.strokes), None
        except Exception as e:  # one bad line must not sink the run; it is counted
            hyp, err = "", f"{type(e).__name__}: {e}"[:300]
        return Result(item.id, item.group, item.text, hyp, time.perf_counter() - t0, err)

    if jobs <= 1:
        return [one(i) for i in items]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, items))


def group_items(items: list[Item]) -> list[tuple[str, list[Item]]]:
    """Items gathered per form/note, groups and their lines in id order (= line order)."""
    groups: dict[str, list[Item]] = {}
    for item in sorted(items, key=lambda i: i.id):
        groups.setdefault(item.group, []).append(item)
    return sorted(groups.items())


def run_pages(recogniser, items: list[Item], jobs: int = 1) -> list[Result]:
    """Page recognisers (unit "page"): one call per form/note with all its lines, one Result per
    page. The reference is the page's line labels joined in line order, so the page's CER also
    counts lines read in the wrong order or merged; the hit-rate is the same per-document measure
    as for line recognisers."""
    def one(group: tuple[str, list[Item]]) -> Result:
        name, rows = group
        t0 = time.perf_counter()
        try:
            hyp, err = recogniser.recognise_page([r.strokes for r in rows]), None
        except Exception as e:  # one bad page must not sink the run; it is counted
            hyp, err = "", f"{type(e).__name__}: {e}"[:300]
        return Result(name, name, "\n".join(r.text for r in rows), hyp, time.perf_counter() - t0, err)

    groups = group_items(items)
    if jobs <= 1:
        return [one(g) for g in groups]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, groups))


def write_results(path: Path, meta: dict, results: list[Result]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def read_results(path: Path) -> tuple[dict, list[Result]]:
    meta, results = {}, []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            row = json.loads(line)
            if n == 0 and "meta" in row:
                meta = row["meta"]
            else:
                results.append(Result(**row))
    return meta, results


def scorer_ready() -> bool:
    try:
        score.cer("a", "a")
        return True
    except NotImplementedError:
        return False


def score_results(results: list[Result]) -> dict | None:
    """Strict corpus CER and WER (both sides through score.normalise), or None until score.py
    is written. Corpus WER = sum of per-line word edits / total reference words."""
    if not scorer_ready():
        return None
    pairs = [(score.normalise(r.ref), score.normalise(r.hyp)) for r in results]
    words = [len(ref.split()) for ref, _ in pairs]
    word_edits = sum(score.wer(ref, hyp) * n for (ref, hyp), n in zip(pairs, words))
    return {"cer": score.corpus_cer(pairs), "wer": word_edits / max(sum(words), 1),
            "lines": len(pairs), "ref_chars": sum(len(r) for r, _ in pairs), "ref_words": sum(words)}


def hit_rate_by_group(results: list[Result]) -> dict | None:
    """Search hit-rate per form/note (see the module docstring), or None without score.py."""
    if not scorer_ready():
        return None
    groups: dict[str, list[Result]] = {}
    for r in sorted(results, key=lambda r: r.id):
        groups.setdefault(r.group, []).append(r)
    hits = queries = 0
    for rows in groups.values():
        h, q = score.hit_rate(" ".join(r.ref for r in rows), " ".join(r.hyp for r in rows))
        hits, queries = hits + h, queries + q
    return {"hits": hits, "queries": queries, "groups": len(groups),
            "rate": hits / queries if queries else 0.0}


def new_meta(recogniser: Recogniser, data: dict, jobs: int, limit: int | None) -> dict:
    return {"trilium_hwr": __version__, "recogniser": recogniser.describe(), "data": data,
            "unit": getattr(recogniser, "unit", "line"), "caveat": getattr(recogniser, "caveat", None),
            "jobs": jobs, "limit": limit, "machine": platform.platform(),
            "python": platform.python_version(),
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def all_failed(results) -> bool:
    """v0.30.0: every line/page ended in an error (nothing was recognised): such a run has no score."""
    return bool(results) and all(r.error for r in results)


def first_error(results) -> str:
    return next((r.error for r in results if r.error), "")[:160]


def summary(meta: dict, results: list[Result], results_path: str | None = None) -> str:
    """The short, copy-pasteable block a run prints (to paste into the issue or PR)."""
    data = meta.get("data", {})
    unit = meta.get("unit", "line")
    count = (f"lines: {len(results)}  groups: {len({r.group for r in results})}" if unit == "line" else
             f"pages: {len(results)} (one per form/note; each read whole)")
    lines = [f"trilium_hwr {meta.get('trilium_hwr')} eval  started {meta.get('started')}",
             f"recogniser: {meta.get('recogniser')}",
             "data: " + "  ".join(f"{k}={v}" for k, v in data.items() if not k.endswith("_ids")),
             count + (f"  (limited to the first {meta['limit']} {unit}s by id)" if meta.get("limit") else ""),
             f"machine: {meta.get('machine')}  python {meta.get('python')}  jobs={meta.get('jobs')}"]
    if meta.get("caveat"):
        lines.append(f"CAVEAT: {meta['caveat']}")
    if meta.get("models"):
        lines.extend(format_model_files(meta["models"]))
    errors = sum(1 for r in results if r.error)
    empty = sum(1 for r in results if not r.hyp and not r.error)
    lines.append(f"errors: {errors}  empty outputs: {empty}")
    failed = all_failed(results)
    if errors and not failed:
        lines.append(f"WARNING: {errors} of {len(results)} {unit}s failed and are scored as empty "
                     f"(first error: {first_error(results)})")
    if results:
        secs = sorted(r.seconds for r in results)
        p95 = secs[min(len(secs) - 1, int(0.95 * len(secs)))]
        lines.append(f"latency per {unit} (render + recognise): median {statistics.median(secs):.3f} s, "
                     f"p95 {p95:.3f} s")
    scored = None if failed else score_results(results)
    if failed:
        # v0.30.0: a run where nothing was recognised (no model download, broken install) is not a CER of 1.0
        lines.append(f"score: NOT SCORED - every {unit} failed before recognition (first error: "
                     f"{first_error(results)}); fix that and run again")
    elif scored is None:
        lines.append("score: NOT SCORED - trilium_hwr/score.py is unavailable"
                     + (f"; hypotheses saved in {results_path}, re-score later with "
                        f"`python -m trilium_hwr rescore {results_path}`" if results_path else ""))
    else:
        lines.append(f"strict CER {scored['cer']:.4f}  WER {scored['wer']:.4f}  "
                     f"({scored['ref_chars']} reference chars, {scored['ref_words']} words"
                     + ("; scored per page, lines joined in order" if unit == "page" else "") + ")")
        hits = hit_rate_by_group(results)
        lines.append(f"search hit-rate {hits['rate']:.1%}  ({hits['hits']}/{hits['queries']} distinct words "
                     f"of >= 4 letters found in their own form/note's recognised text, {hits['groups']} "
                     f"forms/notes; case-insensitive whole words)")
        lines.extend(without_authors_excluded(data, results))
    return "\n".join(lines)


def without_authors_excluded(data: dict, results: list[Result]) -> list[str]:
    """v0.31.0, BRUSH only: the score without the drawings the dataset's authors leave out of
    their own code (brush.AUTHORS_EXCLUDED), printed beside the full-set number, never instead."""
    ids = set(data.get("authors_excluded_ids") or ())
    hit = [r for r in results if r.id in ids]
    rest = [r for r in results if r.id not in ids]
    if not hit or not rest:
        return []
    s, h = score_results(rest), hit_rate_by_group(rest)
    return [f"beside it, without the {len(hit)} drawing(s) the BRUSH authors' own code leaves out "
            f"(helper.py; no reason given): strict CER {s['cer']:.4f}  WER {s['wer']:.4f}  "
            f"search hit-rate {h['rate']:.1%} ({len(rest)} drawings). The full-set number above is "
            f"the pre-registered one."]


# --- v0.33.0: the unseen-text subset ------------------------------------------------------------
# BRUSH has every writer write the same common words and phrase sets, so a writer-disjoint split is
# not text-disjoint: measured 2026-12-13 on the brush-as-iamondb folder, 3,298 of the 3,580 test
# lines (92.1%) have their exact text in some training line. The all-lines CER then measures
# "unseen writers, BRUSH text"; the lines whose text is in no training line measure "unseen writers
# AND unseen text", the number that says something about real notes. Decided before any test
# result existed (eval.md, 2026-12-13): report both, the subset with its line count beside it.

def part_texts(root: Path, splits: Path, part: str = "train") -> set[str]:
    """The label text of every line in one listed part, read from the ascii (CSR) files only, so
    no stroke file is parsed. A task list may name forms (every CSR line of the form) or single
    lines. Texts are compared exactly as parse_csr_lines gives them (stripped; case kept)."""
    parts = load_split_lists(Path(splits))
    if part not in parts:
        raise DataError(f"part {part!r} not found; the lists give {sorted(parts)}")
    listed = parts[part]
    texts: set[str] = set()
    for txt in Path(root).rglob("*.txt"):
        if "ascii" not in txt.parts:
            continue
        labels = parse_csr_lines(txt.read_text(encoding="utf-8", errors="replace"))
        if txt.stem in listed:
            texts.update(labels)
            continue
        for n, label in enumerate(labels, 1):
            line_id = f"{txt.stem}-{n:02d}"
            if line_id in listed and LINE_ID.match(line_id):
                texts.add(label)
    if not texts:
        raise DataError(f"no labelled {part} lines under {root} (ascii files named in its task list)")
    return texts


def novel_text_subset(results: list[Result], seen: set[str]) -> list[Result]:
    """The results whose reference text is in no line of `seen` (exact match after a strip)."""
    return [r for r in results if r.ref.strip() not in seen]


def novel_text_summary(meta: dict, results: list[Result], seen: set[str], part: str = "train") -> str:
    """The score on the unseen-text lines, printed AFTER the all-lines summary, never instead of it."""
    head = "unseen writers AND unseen text"
    if meta.get("unit", "line") != "line":
        return (f"{head}: not available for a page recogniser (one hypothesis per page can't be split "
                f"into lines); use the line recogniser's run (e.g. tesseract-line) for the like-for-like number")
    if all_failed(results):
        return f"{head}: NOT SCORED (every line failed before recognition)"
    keep = novel_text_subset(results, seen)
    lines = [f"{head}: {len(keep)} of {len(results)} lines have a text that is in no {part} line "
             f"({len(results) - len(keep)} share their exact text with a {part} line)"]
    if not keep:
        lines.append("  no line left to score")
        return "\n".join(lines)
    scored, hits = score_results(keep), hit_rate_by_group(keep)
    if scored is None:
        lines.append("  NOT SCORED - trilium_hwr/score.py is unavailable")
        return "\n".join(lines)
    lines.append(f"  strict CER {scored['cer']:.4f}  WER {scored['wer']:.4f}  ({scored['ref_chars']} reference "
                 f"chars, {scored['ref_words']} words, {len(keep)} lines)")
    lines.append(f"  search hit-rate {hits['rate']:.1%}  ({hits['hits']}/{hits['queries']} distinct words of >= 4 "
                 f"letters, counting only these lines, {hits['groups']} forms/notes)")
    lines.append(f"  small subset: always give the line count ({len(keep)}) beside this number")
    return "\n".join(lines)
