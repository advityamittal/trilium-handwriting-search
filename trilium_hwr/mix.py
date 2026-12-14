"""Several IAM-OnDB-shaped folders -> one training folder, with a repeat factor per source.

Why (v0.36.0): the 2026-12-14 fine-tune ("mix1") trains on BRUSH train + the IAM-OnDB train lines
three times over, and picks its best epoch on BRUSH val1 + IAM val. That folder was made with a
one-off script on the author's Mac. This module makes the recipe one public command. Design
decision, 2026-12-14.

    python -m trilium_hwr mix-iamondb --source ../data/brush-iamondb 1 --source ../data/graves-split 3 --out ../data/mix1

What goes in:
  - `train`: every form listed in each source's trainset.txt, `repeat` times. Copy 0 keeps its form
    id; copy k (k >= 1) gets the letter suffix IAM-OnDB form ids allow ("m05-000" -> "m05-000a",
    "m05-000b", ...). The ink files are copied byte for byte and keep their line numbers; only the
    form part of the name changes.
  - `val1`: every form in each source's testset_v.txt, once (repeating validation lines would
    only re-weight the best-epoch pick, so it is never done).
  - test parts are NOT copied: testset_f.txt and testset_t.txt are written empty, so nothing can be
    scored on a mix by mistake. Score on each source's own folder.

Refused (nothing is written):
  - a form id that two sources share (e.g. two BRUSH conversions);
  - a repeat above 1 for a form that already has a letter suffix (the copies' names would clash);
  - a listed form whose ascii file or line files are missing, or whose label and line-file counts
    differ (labels are paired with line files by position, so a mismatch would mislabel ink);
  - task lists that name single lines instead of forms (only form lists are supported);
  - a mixed train part that holds a test (or val1) label of a source whose OWN train part held
    none of its test (or val1) labels. That keeps a text-disjoint split (graves-as-iamondb
    --deepwriting) text-disjoint after mixing. A source whose own train already shares labels
    with its test part (BRUSH: 92.1% of test lines) is reported, not refused: mixing can't make
    that property worse than the source already has it.

Output: the usual layout plus MIX-IAMONDB.json (sources with their marker files' sha256, repeat
factors, per-source line and form counts, the overlap report, and every new form's source form).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from .iamondb import FORM_FOLDER, LINE_ID, OFFICIAL_SPLIT_FILES, form_of, load_split_lists, parse_csr_lines

MARKER = "MIX-IAMONDB.json"
SOURCE_MARKERS = ("BRUSH-AS-IAMONDB.json", "GRAVES-AS-IAMONDB.json", MARKER)
MAX_REPEAT = 27                       # the original + copies suffixed a..z
FORM_ID_LETTERLESS = FORM_FOLDER      # a01-000 (no suffix letter)


class MixError(ValueError):
    """The sources can't be mixed as asked; nothing was written."""


class Source:
    """One IAM-OnDB-shaped folder: its forms per part, each form's files and labels."""

    def __init__(self, folder: Path, repeat: int):
        self.folder = Path(folder)
        self.repeat = repeat
        if not self.folder.is_dir():
            raise MixError(f"{self.folder}: not a folder")
        try:
            self.parts = load_split_lists(self.folder)
        except FileNotFoundError as e:
            raise MixError(str(e)) from None
        for part, ids in self.parts.items():
            lines = sorted(i for i in ids if LINE_ID.match(i))
            if lines:
                raise MixError(f"{self.folder}/{OFFICIAL_SPLIT_FILES[part]} names single lines ({lines[0]}, ...); "
                               "only form lists are supported")
        if not self.parts.get("train"):
            raise MixError(f"{self.folder}: the train part is empty or missing")
        self._ascii = {p.stem: p for p in self.folder.rglob("*.txt") if "ascii" in p.parts}
        self._lines: dict[str, list[Path]] = {}
        for p in self.folder.rglob("*.xml"):
            if "lineStrokes" in p.parts and LINE_ID.match(p.stem):
                self._lines.setdefault(form_of(p.stem), []).append(p)
        self._labels: dict[str, list[str]] = {}

    def forms(self, part: str) -> list[str]:
        return sorted(self.parts.get(part, ()))

    def labels(self, form: str) -> list[str]:
        if form not in self._labels:
            txt = self._ascii.get(form)
            if txt is None:
                raise MixError(f"{self.folder}: form {form} is listed but has no ascii file")
            labels = parse_csr_lines(txt.read_text(encoding="utf-8", errors="replace"))
            files = self._lines.get(form, [])
            if not files:
                raise MixError(f"{self.folder}: form {form} is listed but has no line files")
            if len(labels) != len(files):
                raise MixError(f"{self.folder}: form {form} has {len(labels)} labels but {len(files)} line files")
            self._labels[form] = labels
        return self._labels[form]

    def line_files(self, form: str) -> list[Path]:
        return sorted(self._lines[form], key=lambda p: p.stem)

    def texts(self, part: str) -> set[str]:
        return {t.strip() for f in self.forms(part) for t in self.labels(f)}

    def marker(self) -> dict | None:
        for name in SOURCE_MARKERS:
            p = self.folder / name
            if p.exists():
                return {"file": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        return None


def copy_name(form: str, k: int) -> str:
    """Copy k of a form: 0 keeps the id, k >= 1 adds the letter chr(ord('a') + k - 1)."""
    if k == 0:
        return form
    if not FORM_ID_LETTERLESS.match(form):
        raise MixError(f"form {form} already has a suffix letter; it can't be repeated")
    if k >= MAX_REPEAT:
        raise MixError(f"at most {MAX_REPEAT - 1} extra copies of a form")
    return form + chr(ord("a") + k - 1)


def plan(sources: list[Source]) -> tuple[dict[str, list[tuple[str, Source, str]]], dict]:
    """(part -> [(new form, source, source form)], overlap report). Raises MixError before any write."""
    for s in sources:
        if not 1 <= s.repeat < MAX_REPEAT:
            raise MixError(f"{s.folder}: repeat must be 1..{MAX_REPEAT - 1}, got {s.repeat}")
    owner: dict[str, Path] = {}
    for s in sources:
        for part in ("train", "val1"):
            for f in s.forms(part):
                if f in owner and owner[f] != s.folder:
                    raise MixError(f"form {f} is in both {owner[f]} and {s.folder}; form ids must be unique across sources")
                owner[f] = s.folder
    out: dict[str, list[tuple[str, Source, str]]] = {"train": [], "val1": []}
    for s in sources:
        for f in s.forms("train"):
            s.labels(f)
            for k in range(s.repeat):
                out["train"].append((copy_name(f, k), s, f))
        for f in s.forms("val1"):
            s.labels(f)
            out["val1"].append((f, s, f))
    names = Counter(n for part in out.values() for n, _, _ in part)
    clash = sorted(n for n, c in names.items() if c > 1)
    if clash:
        raise MixError(f"a copy's name clashes with another form: {clash[0]} (and {len(clash) - 1} more)")
    mixed_train = {t.strip() for _, s, f in out["train"] for t in s.labels(f)}
    report, problems = [], []
    for s in sources:
        own_train = s.texts("train")
        for part in ("val1", "test"):
            held = s.texts(part)
            if not held:
                continue
            own = len(held & own_train)
            mixed = len(held & mixed_train)
            disjoint_before = own == 0
            report.append({"source": str(s.folder), "part": part, "labels": len(held),
                           "in_own_train": own, "in_mixed_train": mixed, "text_disjoint_before": disjoint_before})
            if disjoint_before and mixed:
                problems.append(f"{mixed} of {len(held)} {part} labels of {s.folder} are in the mixed train part "
                                f"(its own train part had none)")
    if problems:
        raise MixError("the mix would break a text-disjoint split:\n  " + "\n  ".join(problems))
    return out, {"overlap": report}


def mix(sources: list[Source], out: Path) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; give a new folder")
    parts, report = plan(sources)
    out.mkdir(parents=True, exist_ok=True)
    lines, forms, origin = Counter(), Counter(), {}
    for part, rows in parts.items():
        for new, s, f in rows:
            prefix = new.split("-", 1)[0]
            sd = out / "lineStrokes-all" / "lineStrokes" / prefix / new
            ad = out / "ascii-all" / "ascii" / prefix / new
            sd.mkdir(parents=True, exist_ok=True)
            ad.mkdir(parents=True, exist_ok=True)
            files = s.line_files(f)
            for src in files:            # keep each line's number: labels pair with it, as in iter_samples
                shutil.copyfile(src, sd / f"{new}-{src.stem[-2:]}.xml")
            labels = s.labels(f)
            (ad / f"{new}.txt").write_text(f"Name: {new}\ncopy of {f} from {s.folder.name} (see {MARKER})\n\nCSR:\n\n"
                                           + "\n".join(labels) + "\n", encoding="utf-8")
            origin[new] = {"source": str(s.folder), "form": f}
            key = f"{s.folder}|{part}"
            lines[key] += len(labels)
            forms[key] += 1
    names = {"train": "trainset.txt", "val1": "testset_v.txt"}
    for part, name in names.items():
        (out / name).write_text("".join(n + "\n" for n in sorted(n for n, _, _ in parts[part])), encoding="utf-8")
    (out / "testset_f.txt").write_text("", encoding="utf-8")   # never a test part in a mix: score on the sources
    (out / "testset_t.txt").write_text("", encoding="utf-8")
    meta = {"what": "a training folder mixed from IAM-OnDB-shaped folders (mix-iamondb). Holds train and val1 only.",
            "sources": [{"folder": str(s.folder), "repeat": s.repeat, "marker": s.marker(),
                         "train_lines": sum(len(s.labels(f)) for f in s.forms("train")),
                         "train_forms": len(s.forms("train")),
                         "val1_lines": sum(len(s.labels(f)) for f in s.forms("val1")),
                         "val1_forms": len(s.forms("val1"))} for s in sources],
            "lines": {"train": sum(v for k, v in lines.items() if k.endswith("|train")),
                      "val1": sum(v for k, v in lines.items() if k.endswith("|val1"))},
            "forms": {p: len(parts[p]) for p in parts},
            "rule": "train = each source's train forms x repeat (copy k>=1 named form + letter); val1 = each source's "
                    "val1 forms once; no test part; refused if a text-disjoint source's val1/test labels reach train",
            **report, "form_origin": origin}
    (out / MARKER).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def cmd(args) -> int:
    sources = []
    try:
        for spec in args.source:
            if len(spec) > 2:
                raise MixError(f"--source takes FOLDER [REPEAT], got {spec}")
            try:
                repeat = int(spec[1]) if len(spec) == 2 else 1
            except ValueError:
                raise MixError(f"--source {spec[0]}: REPEAT must be a whole number, got {spec[1]!r}") from None
            sources.append(Source(Path(spec[0]), repeat))
        meta = mix(sources, Path(args.out))
    except (MixError, FileExistsError) as e:
        print(f"cannot mix: {e}")
        return 2
    print(f"mixed training folder at {args.out}")
    for s in meta["sources"]:
        print(f"  {s['folder']}: train {s['train_lines']} lines x{s['repeat']} = {s['train_lines'] * s['repeat']}, "
              f"val1 {s['val1_lines']} lines")
    print(f"lines:   train {meta['lines']['train']} / val1 {meta['lines']['val1']} / test none (score on each source's folder)")
    for r in meta["overlap"]:
        tag = "text-disjoint, kept" if r["text_disjoint_before"] else "already shared text with its own train"
        print(f"  {r['source']} {r['part']}: {r['in_mixed_train']} of {r['labels']} labels in the mixed train "
              f"({r['in_own_train']} in its own train; {tag})")
    print(f"next: python -m trilium_hwr train --iamondb {args.out} --splits {args.out} ...")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("mix-iamondb", help="mix IAM-OnDB-shaped folders into one training folder "
                                           "(train x repeat per source, val1 once, no test part)")
    p.add_argument("--source", nargs="+", action="append", required=True, metavar="FOLDER [REPEAT]",
                   help="an IAM-OnDB-shaped folder and how many times its train part goes in (default 1); "
                        "give --source once per folder")
    p.add_argument("--out", required=True, help="new, empty folder")
    p.set_defaults(func=cmd)
