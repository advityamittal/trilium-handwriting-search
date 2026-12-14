"""v0.34.0: how sure is a number? 95% bootstrap intervals, resampling WRITERS, and a paired comparison.

Design decision, 2026-12-13, written before any model test number existed (eval.md has the dated
entry). Why it looks like this:
- The test set is 20 writers. Lines from one writer share a hand, so they are not independent:
  resampling lines would make the interval far too narrow. The unit we resample is the writer
  (a cluster bootstrap): draw 20 writers with replacement, recompute the corpus numbers from
  their summed counts, repeat. With few clusters the interval is rough, and the output says so.
- Corpus numbers are ratios of sums (CER = edits / reference characters, WER = word edits /
  reference words, hit-rate = hits / queries), so each writer is reduced to six counts once and
  a draw only adds counts: 2,000 draws over 20 writers take milliseconds, with no edit distance
  recomputed. The counts come from trilium_hwr.score, the same functions as the headline numbers.
- Percentile interval (2.5th and 97.5th of the draws), 2,000 draws, a fixed seed (20261213, the
  split's seed), so the same file always prints the same interval.
- A paired comparison (`compare A B`) draws the SAME writers for both runs in every draw, so the
  interval on "A minus B" removes the writer-to-writer spread both runs share. That is the honest
  form of "the model beats Tesseract by X": a difference with its interval, on the same lines.

Cluster unit: "writer" only where the 3-character id prefix IS a writer, i.e. a folder written by
`brush-as-iamondb` (it has BRUSH-AS-IAMONDB.json; writer codes a00..b69) or by
`graves-as-iamondb --deepwriting` (GRAVES-AS-IAMONDB.json with writer_ids true; codes m00..). On real IAM-OnDB that
prefix is a text category, not a writer, so there (and when the folder isn't known) the unit is
the form/note, which the output names.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from . import score

DRAWS = 2000
SEED = 20261213
LEVEL = 0.95
FEW_CLUSTERS = 10


@dataclass
class Counts:
    edits: int = 0
    chars: int = 0
    word_edits: int = 0
    words: int = 0
    hits: int = 0
    queries: int = 0

    def add(self, o: "Counts") -> None:
        self.edits += o.edits
        self.chars += o.chars
        self.word_edits += o.word_edits
        self.words += o.words
        self.hits += o.hits
        self.queries += o.queries

    def rates(self) -> dict:
        return {"cer": self.edits / self.chars if self.chars else 0.0,
                "wer": self.word_edits / self.words if self.words else 0.0,
                "hit_rate": self.hits / self.queries if self.queries else 0.0}


def is_brush_folder(folder) -> bool:
    return bool(folder) and (Path(folder) / "BRUSH-AS-IAMONDB.json").exists()


def is_graves_writer_folder(folder) -> bool:
    """v0.35.0: a `graves-as-iamondb --deepwriting` folder, whose 3-character prefix is a recovered
    writer (m00, m01, ...). Without --deepwriting the copy has no writer ids, so the form stays the unit."""
    if not folder:
        return False
    marker = Path(folder) / "GRAVES-AS-IAMONDB.json"
    if not marker.exists():
        return False
    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("writer_ids") is True
    except (OSError, ValueError):
        return False


def cluster_unit(folder) -> str:
    return "writer" if is_brush_folder(folder) or is_graves_writer_folder(folder) else "form/note"


def cluster_of(result, unit: str) -> str:
    """The writer code (id prefix before the first '-') or the form/note (the result's group)."""
    if unit == "writer":
        prefix = result.id.split("-", 1)[0]
        if len(prefix) != 3:
            raise ValueError(f"can't read a writer code from id {result.id!r}")
        return prefix
    return result.group


def cluster_counts(results, unit: str) -> dict[str, Counts]:
    """Six counts per cluster. Edits are counted per line (strict, through score.normalise) exactly
    as the headline CER/WER; the hit-rate is counted per form/note and the form's counts go to its
    cluster (a form never spans two writers)."""
    out: dict[str, Counts] = {}
    groups: dict[str, list] = {}
    for r in sorted(results, key=lambda r: r.id):
        ref, hyp = score.normalise(r.ref), score.normalise(r.hyp)
        n_words = len(ref.split())
        c = out.setdefault(cluster_of(r, unit), Counts())
        c.add(Counts(edits=score._edit_distance(ref, hyp), chars=len(ref),
                     word_edits=round(score.wer(ref, hyp) * n_words), words=n_words))
        groups.setdefault(r.group, []).append(r)
    for rows in groups.values():
        h, q = score.hit_rate(" ".join(r.ref for r in rows), " ".join(r.hyp for r in rows))
        out[cluster_of(rows[0], unit)].add(Counts(hits=h, queries=q))
    return out


def _percentiles(values: list[float], level: float = LEVEL) -> tuple[float, float]:
    v = sorted(values)
    lo_i = int((1 - level) / 2 * (len(v) - 1) + 0.5)
    hi_i = int((1 + level) / 2 * (len(v) - 1) + 0.5)
    return v[lo_i], v[hi_i]


def _draws(keys: list[str], draws: int, seed: int):
    rng = random.Random(seed)
    for _ in range(draws):
        yield [keys[rng.randrange(len(keys))] for _ in keys]


def bootstrap(counts: dict[str, Counts], draws: int = DRAWS, seed: int = SEED) -> dict:
    """{metric: (point, lo, hi)} for cer, wer, hit_rate, resampling clusters."""
    keys = sorted(counts)
    total = Counts()
    for c in counts.values():
        total.add(c)
    point = total.rates()
    samples: dict[str, list[float]] = {m: [] for m in point}
    for pick in _draws(keys, draws, seed):
        t = Counts()
        for k in pick:
            t.add(counts[k])
        for m, v in t.rates().items():
            samples[m].append(v)
    return {m: (point[m], *_percentiles(samples[m])) for m in point}


def paired_bootstrap(a: dict[str, Counts], b: dict[str, Counts], draws: int = DRAWS, seed: int = SEED) -> dict:
    """{metric: (a, b, a-b, lo, hi, share of draws with a<b, share with a>b)}, the same clusters drawn for both."""
    keys = sorted(a)
    if keys != sorted(b):
        raise ValueError("the two runs don't cover the same writers/forms")
    ta, tb = Counts(), Counts()
    for k in keys:
        ta.add(a[k])
        tb.add(b[k])
    pa, pb = ta.rates(), tb.rates()
    diffs: dict[str, list[float]] = {m: [] for m in pa}
    for pick in _draws(keys, draws, seed):
        da, db = Counts(), Counts()
        for k in pick:
            da.add(a[k])
            db.add(b[k])
        ra, rb = da.rates(), db.rates()
        for m in pa:
            diffs[m].append(ra[m] - rb[m])
    out = {}
    for m in pa:
        lo, hi = _percentiles(diffs[m])
        n = len(diffs[m])
        out[m] = (pa[m], pb[m], pa[m] - pb[m], lo, hi, sum(d < 0 for d in diffs[m]) / n,
                  sum(d > 0 for d in diffs[m]) / n)
    return out


def _how(unit: str, n: int, draws: int) -> str:
    rough = (f"; only {n} {unit}s, so the interval is rough" if n < FEW_CLUSTERS else "")
    return f"95% bootstrap interval, resampling the {n} {unit}s ({draws} draws, seed {SEED}){rough}"


def ci_lines(results, unit: str, label: str = "all lines", draws: int = DRAWS) -> list[str]:
    """Printed after a summary (never instead of it). Failed runs and page/line mixes are the
    caller's business; an empty run gives a one-line refusal."""
    if not results:
        return [f"interval ({label}): no lines"]
    counts = cluster_counts(results, unit)
    ci = bootstrap(counts, draws)
    return [f"interval ({label}): {_how(unit, len(counts), draws)}",
            f"  strict CER {ci['cer'][0]:.4f} [{ci['cer'][1]:.4f}, {ci['cer'][2]:.4f}]  "
            f"WER {ci['wer'][0]:.4f} [{ci['wer'][1]:.4f}, {ci['wer'][2]:.4f}]  "
            f"search hit-rate {ci['hit_rate'][0]:.1%} [{ci['hit_rate'][1]:.1%}, {ci['hit_rate'][2]:.1%}]"]


def compare_lines(a_meta, a, b_meta, b, unit: str, label: str = "all lines", draws: int = DRAWS) -> list[str]:
    """A vs B on the same lines: each number, A minus B with its paired interval, and how often A
    was better (lower CER/WER, higher hit-rate) over the draws."""
    ids_a, ids_b = {r.id for r in a}, {r.id for r in b}
    if not ids_a and not ids_b:
        return [f"compare ({label}): no lines"]
    if ids_a != ids_b:
        raise ValueError(f"the runs don't hold the same lines ({len(ids_a)} vs {len(ids_b)}, "
                         f"{len(ids_a & ids_b)} in both); compare runs of the same part")
    ca, cb = cluster_counts(a, unit), cluster_counts(b, unit)
    p = paired_bootstrap(ca, cb, draws)
    out = [f"compare ({label}, {len(a)} lines): A = {a_meta.get('recogniser')}",
           f"                 B = {b_meta.get('recogniser')}",
           f"  {_how(unit, len(ca), draws)}; the same {unit}s are drawn for A and B"]
    names = {"cer": "strict CER", "wer": "WER", "hit_rate": "search hit-rate"}
    for m, (va, vb, d, lo, hi, a_lower, a_higher) in p.items():
        pct = m == "hit_rate"
        f = (lambda x: f"{x:+.1%}") if pct else (lambda x: f"{x:+.4f}")
        g = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.4f}")
        better = a_higher if pct else a_lower   # lower CER/WER is better; higher hit-rate is better
        verdict = ("A better" if (hi < 0 if not pct else lo > 0) else
                   "B better" if (lo > 0 if not pct else hi < 0) else "no clear difference")
        out.append(f"  {names[m]}: A {g(va)}  B {g(vb)}  A-B {f(d)} [{f(lo)}, {f(hi)}]  "
                   f"A better in {better:.0%} of draws  -> {verdict} (interval excludes 0: "
                   f"{'yes' if lo > 0 or hi < 0 else 'no'})")
    return out
