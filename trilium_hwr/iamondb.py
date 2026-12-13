"""IAM-OnDB (IAM On-Line Handwriting Database) -> labelled strokes, timing dropped.

Layout after unpacking the downloads (as read by OnlineHTR, github.com/PellelNitram/OnlineHTR):
  <root>/lineStrokes-all/lineStrokes/a01/a01-000/a01-000u-01.xml   one text line's strokes
  <root>/ascii-all/ascii/a01/a01-000/a01-000u.txt                  the form's text; the lines
                                                                   after "CSR:" are the labels
A line id is <form>-<NN> (a01-000u-01); NN counts the non-empty CSR lines from 1.
Stroke XML: <StrokeSet><Stroke ...><Point x=".." y=".." time=".."/>...</Stroke>...</StrokeSet>.

Trilium saves no per-point timing, so `time` is dropped here; stroke order is kept. Coordinates
stay in IAM-OnDB's raw units with y pointing down, like Trilium's canvas (OnlineHTR flips y to
point up for its own model). Pressure is not recorded by IAM-OnDB: every point gets 0.5.

Splits must be writer-independent: no writer's lines in two parts. Use the database's own task
lists or a form -> writer map; there is deliberately no random-split fallback. The task lists are
the "IAM-OnDB-t1" set descriptors: trainset.txt, testset_v.txt, testset_t.txt, testset_f.txt,
one FORM id per line (a01-000u). Names and format read 2026-12-11 in a second, independent public
use of them (github.com/jan-auer/rnnlib-iam @ 7a94eae, README and iam_online.py, which maps each
listed form id to ascii/a01/a01-000/a01-000u.txt and its lineStrokes/...-NN.xml files); still to
be seen in the download itself. Published line counts per part are in PUBLISHED_LINES.

Writers (for `check_writer_independent`): original-xml-part.tar.gz holds, per form,
original/a01/a01-000/strokes<letter>.xml with <General><Form writerID=".."> (read the same day in
github.com/sjvasquez/handwriting-synthesis @ 5f58984, prepare_data.py, which takes the form id from
the file path, not from an attribute). `read_writer_map` accepts both.
"""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .ink import Stroke

LINE_ID = re.compile(r"^([a-z]\d{2})-(\d{3}[a-z]?)-(\d{2})$")
PRESSURE = 0.5


@dataclass
class Sample:
    line_id: str           # a01-000u-01
    form_id: str           # a01-000u
    text: str
    strokes: list[Stroke]


def parse_line_strokes(xml: str | bytes) -> list[Stroke]:
    """Strokes of one line file, in writing order. Points without x/y are skipped."""
    root = ET.fromstring(xml)
    stroke_set = root.find(".//StrokeSet")
    if stroke_set is None:
        raise ValueError("no StrokeSet element")
    strokes: list[Stroke] = []
    for i, el in enumerate(stroke_set.findall("Stroke")):
        pts = []
        for p in el.findall("Point"):
            try:
                pts.append((float(p.attrib["x"]), float(p.attrib["y"]), PRESSURE))
            except (KeyError, ValueError):
                continue
        if pts:
            strokes.append(Stroke(points=pts, width=1.0, id=f"s{i + 1}"))
    return strokes


SEPARATOR = re.compile(r"^%+$")


def parse_csr_lines(ascii_text: str) -> list[str]:
    """The non-empty lines after the "CSR:" marker, stripped. [] when there is no marker.
    A line made only of '%' is a separator, not a label (handwriting-synthesis turns
    "%%%%%%%%%%%" into a line break before counting lines; counting one as a label would shift
    every later line's text onto the wrong strokes)."""
    lines = [l.strip() for l in ascii_text.splitlines()]
    for i, line in enumerate(lines):
        if line == "CSR:":
            return [l for l in lines[i + 1:] if l and not SEPARATOR.match(l)]
    return []


def form_of(line_id: str) -> str:
    m = LINE_ID.match(line_id)
    if not m:
        raise ValueError(f"not an IAM-OnDB line id: {line_id!r}")
    return f"{m.group(1)}-{m.group(2)}"


def iter_samples(root: Path, skipped: list[str] | None = None) -> Iterator[Sample]:
    """Every labelled line under `root`, sorted by line id. Lines without a label (the
    database has a few, e.g. z01-000z-01..08) are left out and listed in `skipped`."""
    root = Path(root)
    texts = {p.stem: p for p in root.rglob("*.txt") if "ascii" in p.parts}
    csr_cache: dict[str, list[str]] = {}
    for xml_path in sorted(root.rglob("*.xml"), key=lambda p: p.stem):
        if "lineStrokes" not in xml_path.parts or not LINE_ID.match(xml_path.stem):
            continue
        line_id = xml_path.stem
        form_id = form_of(line_id)
        if form_id not in csr_cache:
            txt = texts.get(form_id)
            csr_cache[form_id] = parse_csr_lines(txt.read_text(encoding="utf-8", errors="replace")) if txt else []
        labels = csr_cache[form_id]
        n = int(line_id[-2:])
        strokes = parse_line_strokes(xml_path.read_bytes())
        if n > len(labels) or not strokes:
            if skipped is not None:
                skipped.append(line_id)
            continue
        yield Sample(line_id=line_id, form_id=form_id, text=labels[n - 1], strokes=strokes)


# --- writer-independent splits ---------------------------------------------------------------

OFFICIAL_SPLIT_FILES = {"train": "trainset.txt", "val1": "testset_v.txt",
                        "val2": "testset_t.txt", "test": "testset_f.txt"}

# Lines per part as published, for a sanity check only (iamondb-check prints ours beside them).
# Carbune et al. 2020 (arXiv 1902.10525): "5 363, 1 438, 1 518 and 3 859 written lines,
# respectively"; the database's download page: the test set "contains 3859 sequences".
PUBLISHED_LINES = {"train": 5363, "val1": 1438, "val2": 1518, "test": 3859}


def load_split_lists(split_dir: Path) -> dict[str, set[str]]:
    """Read the official task lists that exist in `split_dir`: part name -> ids listed (form ids
    or line ids, one per line; blank lines and '#' comments ignored)."""
    parts: dict[str, set[str]] = {}
    for part, name in OFFICIAL_SPLIT_FILES.items():
        path = Path(split_dir) / name
        if path.exists():
            ids = {l.split()[0] for l in path.read_text().splitlines()
                   if l.strip() and not l.lstrip().startswith("#")}
            parts[part] = ids
    if not parts:
        raise FileNotFoundError(f"none of {sorted(OFFICIAL_SPLIT_FILES.values())} in {split_dir}")
    return parts


def assign_by_lists(line_id: str, parts: dict[str, set[str]]) -> str | None:
    """Which listed part a line belongs to (by its line id or its form id), or None."""
    form = form_of(line_id)
    hits = [p for p, ids in parts.items() if line_id in ids or form in ids]
    if len(hits) > 1:
        raise ValueError(f"{line_id} is listed in more than one part: {hits}")
    return hits[0] if hits else None


def assign_by_writer(writer: str, fractions: dict[str, float], seed: str = "trilium-hwr") -> str:
    """Deterministic part for a writer: the same writer always lands in the same part."""
    total = sum(fractions.values())
    h = int(hashlib.sha256(f"{seed}:{writer}".encode()).hexdigest()[:12], 16) / float(1 << 48)
    acc = 0.0
    for part, frac in fractions.items():
        acc += frac / total
        if h < acc:
            return part
    return list(fractions)[-1]


STROKES_FILE = re.compile(r"^strokes([a-z]?)$")
FORM_FOLDER = re.compile(r"^[a-z]\d{2}-\d{3}$")


def form_from_original_path(path: Path) -> str | None:
    """original/a01/a01-000/strokesu.xml -> a01-000u (None if the path isn't shaped like that)."""
    m = STROKES_FILE.match(path.stem)
    if m and FORM_FOLDER.match(path.parent.name):
        return path.parent.name + m.group(1)
    return None


def read_writer_map(xml_dir: Path) -> dict[str, str]:
    """form id -> writer id from any XML under `xml_dir` holding <Form writerID=".."> (IAM-OnDB's
    original-xml-part files). The form id is the Form's `id` attribute when it has one, otherwise
    it comes from the path (original/a01/a01-000/strokesu.xml -> a01-000u)."""
    out: dict[str, str] = {}
    for path in Path(xml_dir).rglob("*.xml"):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for form in root.iter("Form"):
            wid = form.attrib.get("writerID")
            fid = form.attrib.get("id") or form_from_original_path(path)
            if fid and wid:
                out[fid] = wid
    return out


def form_alignment(root: Path) -> tuple[int, list[str]]:
    """Do the labels line up with the strokes? For every form with line-stroke files: the number
    of CSR label lines vs the number of line files. Returns (forms checked, forms that differ,
    as "form: N labels / M stroke files"). iter_samples pairs label k with file -k by position, so
    a form that differs is where a wrong label could hide."""
    root = Path(root)
    files: dict[str, int] = {}
    for p in root.rglob("*.xml"):
        if "lineStrokes" in p.parts and LINE_ID.match(p.stem):
            f = form_of(p.stem)
            files[f] = files.get(f, 0) + 1
    texts = {p.stem: p for p in root.rglob("*.txt") if "ascii" in p.parts}
    bad = []
    for form in sorted(files):
        txt = texts.get(form)
        n = len(parse_csr_lines(txt.read_text(encoding="utf-8", errors="replace"))) if txt else 0
        if n != files[form]:
            bad.append(f"{form}: {n} labels / {files[form]} stroke files")
    return len(files), bad


def check_writer_independent(assignments: dict[str, str], writer_of: dict[str, str]) -> list[str]:
    """Writers whose forms ended up in more than one part (empty list = independent).
    `assignments`: form id -> part; `writer_of`: form id -> writer."""
    parts_of: dict[str, set[str]] = {}
    for form, part in assignments.items():
        w = writer_of.get(form)
        if w is not None:
            parts_of.setdefault(w, set()).add(part)
    return sorted(w for w, ps in parts_of.items() if len(ps) > 1)
