"""IAM-OnDB lines in the Graves (2013) preprocessing ("Graves 6000") -> an IAM-OnDB-shaped folder.

Why (v0.35.0): the cross-dataset test (2026-12-13) and the writer-disjoint IAM split used for
fine-tuning (2026-12-14) were made on the author's Mac with one-off scripts. This module makes both
re-makeable from public code. Design decision, 2026-12-14.

Source: github.com/swechhasingh/Handwriting-synthesis, `data/strokes.npy` (sha256 f5666678...7d48)
and `data/sentences.txt` (sha256 35a7dd9c...a876): 6,000 IAM-OnDB text lines; each line is an array
of points [pen-up, dx, dy]. The file is a third-party copy of IAM-OnDB data, whose terms are
non-commercial research. It is never stored in this repository.

Conversion (as the 2026-12-13 pre-registration describes it):
  - x, y = cumulative sums of dx, dy, times SCALE (20), rounded; y is flipped (the source stores
    y pointing up; IAM-OnDB and our features have it pointing down);
  - column 0 == 1 ends a stroke AT that point (the point belongs to the stroke it ends).

Two modes:
  1. `graves-as-iamondb --strokes --sentences --out`: every line, in source order, 8 lines per form
     (750 forms "g00-000".."g00-749"), all in testset_f.txt. The copy carries no writer ids, so
     the forms are arbitrary 8-line "notes" and intervals fall back to the form as the unit.
  2. `... --deepwriting <dir>`: writer ids recovered by EXACT text match against DeepWriting's
     `texts` + `subject_labels` (Aksan et al. 2018; CC BY-NC-SA 4.0; built from IAM-OnDB), then a
     writer-disjoint AND text-disjoint split (rule below). One form per writer per part (one
     "note" per writer), split at 99 lines. Writer codes m00, m01, ... (never a00..b69, which
     brush-as-iamondb uses, so the two can be mixed into one training folder).

Split rule (mode 2, fixed 2026-12-14 before any training on it): writers = every subject that is a
candidate for some line, sorted by id (numbers as numbers), shuffled with Python's
random.Random(seed).shuffle: the first N_TEST are test, the next N_VAL val1, the rest train. A
line goes to a part only if ALL its candidate writers are in that part (IAM reuses texts across
writers, so one text can point at several people). Then train drops any line whose text is also
in val1 or test, and val1 drops any line whose text is in test. Lines with no candidate, or with
candidates in different parts, are not used. All counts go into GRAVES-AS-IAMONDB.json.
Texts are compared with every run of whitespace collapsed to one space (writer matching and the
text-disjoint rule alike). A line with several candidate writers is filed under the lowest id.

v0.39.0: this is exactly the procedure that made the split the 2026-12-14 fine-tune was trained
and tested on (a one-off script, saved as split JSON). v0.35.0-v0.38.0 shuffled with numpy's
default_rng(seed).permutation and compared stripped text, which gives a different split from the
same files (4,164 / 262 / 591 lines instead of 4,213 / 109 / 458). `--split-file` loads a saved
split instead of computing one, and says whether the computed split agrees with it. Every run
writes its own split as split.json in the same format.

Safety: strokes.npy is a pickled object array. It is read with brush.safe_unpickle (NumPy arrays
only; anything else is refused before it runs). DeepWriting's .npz members are read the same way,
and only `texts` and `subject_labels` are opened.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from .brush import safe_unpickle
from .brush_train import writer_code
from .ink import Stroke
from .iamondb import parse_csr_lines

SCALE = 20.0
LINES_PER_FORM = 8
MAX_LINES_PER_FORM = 99           # IAM-OnDB line ids have two digits
SPLIT_SEED = 20261213
N_TEST = 40
N_VAL = 12
FIRST_WRITER_CODE = 1200          # writer_code(1200) == "m00"
PARTS = {"train": "trainset.txt", "val1": "testset_v.txt", "test": "testset_f.txt"}
MARKER = "GRAVES-AS-IAMONDB.json"
MAX_FILE_BYTES = 200_000_000
SOURCE_SHA256 = {"strokes.npy": "f56666783a5b2b2e1ae4847436d6bef00adca91a42faceeca2b99996fa317d48",
                 "sentences.txt": "35a7dd9c8b159752580d62eb414ca3e365f49461582c29a1142d535633b8a876"}


class GravesFormatError(ValueError):
    """A file this reader doesn't understand (or refuses to load)."""


# --- reading -----------------------------------------------------------------------------------

def read_npy(data: bytes):
    """One .npy file's array. Object arrays go through the arrays-only unpickler; plain arrays
    are read without any unpickling."""
    if not data.startswith(b"\x93NUMPY"):
        raise GravesFormatError("not a .npy file")
    major = data[6]
    if major == 1:
        hlen, start = int.from_bytes(data[8:10], "little"), 10
    elif major in (2, 3):
        hlen, start = int.from_bytes(data[8:12], "little"), 12
    else:
        raise GravesFormatError(f".npy version {major} not understood")
    try:
        header = ast.literal_eval(data[start:start + hlen].decode("latin1"))
    except (ValueError, SyntaxError) as e:
        raise GravesFormatError(f"bad .npy header: {e}") from None
    if header.get("descr") in ("|O", "O"):
        arr = safe_unpickle(data[start + hlen:])
        if not isinstance(arr, (np.ndarray, list)):
            raise GravesFormatError(f"object array expected, got {type(arr).__name__}")
        return arr
    return np.load(io.BytesIO(data), allow_pickle=False)


def load_graves(strokes_path: Path, sentences_path: Path) -> tuple[list[np.ndarray], list[str], dict]:
    """(point arrays, texts, sha256 of both files). Refuses a count mismatch."""
    sp, tp = Path(strokes_path), Path(sentences_path)
    if sp.stat().st_size > MAX_FILE_BYTES:
        raise GravesFormatError(f"{sp} is larger than {MAX_FILE_BYTES} bytes; refused unread")
    raw = sp.read_bytes()
    text_raw = tp.read_bytes()
    arrays = [np.asarray(a, dtype=np.float64) for a in read_npy(raw)]
    texts = text_raw.decode("utf-8").splitlines()
    if len(arrays) != len(texts):
        raise GravesFormatError(f"{len(arrays)} stroke arrays but {len(texts)} text lines")
    for i, a in enumerate(arrays):
        if a.ndim != 2 or a.shape[1] != 3:
            raise GravesFormatError(f"line {i}: points have shape {a.shape}, expected (n, 3)")
    sha = {"strokes.npy": hashlib.sha256(raw).hexdigest(), "sentences.txt": hashlib.sha256(text_raw).hexdigest()}
    return arrays, texts, sha


def strokes_from_offsets(points: np.ndarray, scale: float = SCALE) -> list[list[tuple[int, int]]]:
    """[pen-up, dx, dy] rows -> strokes of absolute integer (x, y), y pointing down."""
    xs = np.rint(np.cumsum(points[:, 1]) * scale).astype(int)
    ys = np.rint(-np.cumsum(points[:, 2]) * scale).astype(int)
    strokes, cur = [], []
    for up, x, y in zip(points[:, 0], xs, ys):
        cur.append((int(x), int(y)))
        if up >= 0.5:
            strokes.append(cur)
            cur = []
    if cur:
        strokes.append(cur)
    return strokes


def as_ink(strokes: list[list[tuple[int, int]]]) -> list[Stroke]:
    return [Stroke(points=[(float(x), float(y), 0.5) for x, y in s], width=1.0, id=f"s{i + 1}")
            for i, s in enumerate(strokes)]


def _npz_member(z: zipfile.ZipFile, name: str):
    try:
        return read_npy(z.read(name + ".npy"))
    except KeyError:
        raise GravesFormatError(f"{z.filename}: no {name!r} array") from None


def load_deepwriting_writers(folder: Path) -> list[tuple[str, str]]:
    """(text, subject id) for every sample in every .npz under `folder` (training + validation)."""
    files = sorted(Path(folder).rglob("*.npz"))
    if not files:
        raise GravesFormatError(f"no .npz files under {folder}")
    pairs = []
    for f in files:
        if f.stat().st_size > MAX_FILE_BYTES:
            raise GravesFormatError(f"{f} is larger than {MAX_FILE_BYTES} bytes; refused unread")
        with zipfile.ZipFile(f) as z:
            texts = list(_npz_member(z, "texts"))
            subjects = list(_npz_member(z, "subject_labels"))
        if len(texts) != len(subjects):
            raise GravesFormatError(f"{f}: {len(texts)} texts but {len(subjects)} subject labels")
        for t, s in zip(texts, subjects):
            s = s.item() if hasattr(s, "item") else s
            if isinstance(s, (list, tuple, np.ndarray)):
                s = np.asarray(s).ravel()[0].item()
            if isinstance(s, float) and s.is_integer():
                s = int(s)
            pairs.append((str(t), str(s)))
    return pairs


# --- writers and the split ---------------------------------------------------------------------

def norm_text(t: str) -> str:
    """Whitespace runs -> one space, ends stripped: how texts are compared everywhere here."""
    return " ".join(str(t).split())


def writer_key(w: str):
    """Sort key for subject ids: numbers as numbers, then anything else as text."""
    return (0, int(w), "") if w.isdigit() else (1, 0, w)


def recover_writers(texts: list[str], pairs: list[tuple[str, str]]) -> list[frozenset[str]]:
    """For each Graves line, the subjects whose DeepWriting samples have exactly that text
    (compared with whitespace runs collapsed, see norm_text)."""
    by_text: dict[str, set[str]] = {}
    for t, s in pairs:
        by_text.setdefault(norm_text(t), set()).add(s)
    return [frozenset(by_text.get(norm_text(t), ())) for t in texts]


def shuffle_writers(writers, seed: int = SPLIT_SEED, n_test: int = N_TEST, n_val: int = N_VAL) -> dict[str, str]:
    """writer id -> part: ids sorted (numbers as numbers), random.Random(seed).shuffle, then the
    first n_test test, the next n_val val1, the rest train."""
    ordered = sorted(set(writers), key=writer_key)
    random.Random(seed).shuffle(ordered)
    return {w: "test" if k < n_test else "val1" if k < n_test + n_val else "train" for k, w in enumerate(ordered)}


def split_lines(texts: list[str], candidates: list[frozenset[str]], seed: int = SPLIT_SEED,
                n_test: int = N_TEST, n_val: int = N_VAL) -> tuple[list[str | None], dict[str, str], Counter]:
    """(part per line or None, part per writer, why-unused counts). The rule is in the module docstring."""
    part_of = shuffle_writers({w for c in candidates for w in c}, seed, n_test=n_test, n_val=n_val)
    part: list[str | None] = []
    why = Counter()
    for c in candidates:
        if not c:
            part.append(None); why["no writer match"] += 1
            continue
        ps = {part_of[w] for w in c}
        if len(ps) > 1:
            part.append(None); why["candidates in different parts"] += 1
            continue
        part.append(ps.pop())
    held = {"test": set(), "val1": set()}
    for t, p in zip(texts, part):
        if p in held:
            held[p].add(norm_text(t))
    for i, (t, p) in enumerate(zip(texts, part)):
        t = norm_text(t)
        if p == "train" and (t in held["val1"] or t in held["test"]):
            part[i] = None; why["train text also in val1/test"] += 1
        elif p == "val1" and t in held["test"]:
            part[i] = None; why["val1 text also in test"] += 1
    return part, part_of, why


SPLIT_FILE = "split.json"
SPLIT_RULE = ("writer ids from DeepWriting text match; 40 test / 12 val / rest train writers; a line goes to a part "
              "only if ALL its candidate writers are in that part; train drops any text in test or val, val drops "
              "any text in test; unmatched lines unused")
_FILE_PART = {"train": "train", "val1": "val", "test": "test", None: None}      # the split file says "val"


def _id_out(w: str):
    return int(w) if w.isdigit() else w


def split_json(parts: list[str | None], part_of: dict[str, str], seed: int) -> dict:
    """A split in the saved-split format: seed, rule, test/val writers, one part per source line."""
    by = lambda p: sorted((w for w, q in part_of.items() if q == p), key=writer_key)  # noqa: E731
    return {"seed": seed, "rule": SPLIT_RULE, "test_writers": [_id_out(w) for w in by("test")],
            "val_writers": [_id_out(w) for w in by("val1")], "part": [_FILE_PART[p] for p in parts]}


def parts_digest(parts: list[str | None]) -> str:
    """sha256 of the per-line parts alone (file spelling), so two splits can be compared by one hash."""
    return hashlib.sha256(json.dumps([_FILE_PART.get(p, p) for p in parts]).encode()).hexdigest()


def load_split_file(path: Path, n_lines: int) -> tuple[list[str | None], dict]:
    """(per-source-line parts, the whole JSON) of a saved split ("val" read as val1). Refuses a
    wrong length or an unknown part."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    parts = data.get("part") if isinstance(data, dict) else None
    if not isinstance(parts, list):
        raise GravesFormatError(f"{path}: no 'part' list")
    if len(parts) != n_lines:
        raise GravesFormatError(f"{path}: {len(parts)} parts but the source has {n_lines} lines")
    names = {"train": "train", "val": "val1", "val1": "val1", "test": "test", None: None}
    bad = sorted({repr(p) for p in parts if p not in names})
    if bad:
        raise GravesFormatError(f"{path}: unknown part(s) {', '.join(bad)}")
    return [names[p] for p in parts], data


# --- writing -----------------------------------------------------------------------------------

def _xml(strokes: list[list[tuple[int, int]]]) -> str:
    body = "".join("<Stroke>" + "".join(f'<Point x="{x}" y="{y}" time="0"/>' for x, y in s) + "</Stroke>"
                   for s in strokes)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<WhiteboardCaptureSession><StrokeSet>{body}</StrokeSet></WhiteboardCaptureSession>\n'


def _write_form(out: Path, form: str, rows: list[tuple[int, list, str]], note: str) -> dict[str, int]:
    prefix = form.split("-", 1)[0]
    sd = out / "lineStrokes-all" / "lineStrokes" / prefix / form
    ad = out / "ascii-all" / "ascii" / prefix / form
    sd.mkdir(parents=True, exist_ok=True)
    ad.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for k, (src, strokes, _) in enumerate(rows, 1):
        line_id = f"{form}-{k:02d}"
        (sd / f"{line_id}.xml").write_text(_xml(strokes), encoding="utf-8")
        mapping[line_id] = src
    (ad / f"{form}.txt").write_text(f"Name: {form}\n{note}\n\nCSR:\n\n" + "\n".join(t.strip() for _, _, t in rows) + "\n",
                                    encoding="utf-8")
    return mapping


def convert(strokes_path: Path, sentences_path: Path, out: Path, deepwriting: Path | None = None,
            seed: int = SPLIT_SEED, n_test: int = N_TEST, n_val: int = N_VAL, limit: int | None = None,
            split_file: Path | None = None) -> dict:
    out = Path(out)
    if split_file is not None and deepwriting is None:
        raise ValueError("--split-file needs --deepwriting (the writer ids group the lines into forms)")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; give a new folder")
    arrays, texts, sha = load_graves(strokes_path, sentences_path)
    if limit:
        arrays, texts = arrays[:limit], texts[:limit]
    loaded, loaded_json = load_split_file(split_file, len(texts)) if split_file is not None else (None, None)
    rows, skipped = [], []
    for i, (a, t) in enumerate(zip(arrays, texts)):
        s = strokes_from_offsets(a)
        if not t.strip() or not s:
            skipped.append(i)
            continue
        rows.append((i, s, t))
    out.mkdir(parents=True, exist_ok=True)
    lists = {p: [] for p in PARTS}
    mapping: dict[str, int] = {}
    meta = {"what": "IAM-OnDB lines in the Graves (2013) preprocessing, from a third-party copy, written out "
                    "shaped like IAM-OnDB. Not the official IAM-OnDB release.",
            "licence": "IAM-OnDB terms: non-commercial research. DeepWriting (if used for writer ids): CC BY-NC-SA 4.0.",
            "source_sha256": sha, "source_sha256_expected": SOURCE_SHA256,
            "source_matches_expected": sha == SOURCE_SHA256,
            "conversion": {"scale": SCALE, "y": "flipped (source y points up)",
                           "pen_up": "column 0 == 1 ends a stroke at that point"},
            "lines_in_source": len(texts), "skipped_empty": len(skipped)}
    if deepwriting is None:
        for g in range(0, len(rows), LINES_PER_FORM):
            form = f"g00-{g // LINES_PER_FORM:03d}"
            chunk = [(str(i), s, t) for i, s, t in rows[g:g + LINES_PER_FORM]]
            mapping.update(_write_form(out, form, chunk, "Graves 6000 group (no writer ids; see GRAVES-AS-IAMONDB.json)"))
            lists["test"].append(form)
        meta.update({"writer_ids": False, "lines": {"test": len(rows)}, "forms": {"test": len(lists["test"])},
                     "grouping": f"{LINES_PER_FORM} consecutive source lines per form, in source order"})
    else:
        pairs = load_deepwriting_writers(deepwriting)
        cands = recover_writers([t for _, _, t in rows], pairs)
        part, part_of, why = split_lines([t for _, _, t in rows], cands, seed, n_test, n_val)
        computed = [None] * len(texts)
        for (i, _, _), p in zip(rows, part):
            computed[i] = p
        split_meta = {"source": "computed", "parts_sha256": parts_digest(computed)}
        if loaded is not None:
            differ = sum(a != b for a, b in zip(computed, loaded))
            split_meta = {"source": f"split file {Path(split_file).name}", "parts_sha256": parts_digest(loaded),
                          "computed_parts_sha256": split_meta["parts_sha256"], "computed_lines_differing": differ}
            part = [loaded[i] for i, _, _ in rows]
            seen: dict[str, str] = {}
            for c, p in zip(cands, part):
                if p is None:
                    continue
                if not c:
                    raise GravesFormatError(f"{split_file}: a line with no DeepWriting writer is in {p}")
                for w in c:
                    if seen.setdefault(w, p) != p:
                        raise GravesFormatError(f"{split_file}: writer {w} has lines in {seen[w]} and {p}")
            part_of = seen
            why = Counter("not in the split file's parts" for p in part if p is None)
        writers = sorted(part_of, key=writer_key)
        every = sorted({w for c in cands for w in c}, key=writer_key)   # codes don't depend on the split
        code = {w: writer_code(FIRST_WRITER_CODE + i) for i, w in enumerate(every)}
        per = {}
        for (i, s, t), c, p in zip(rows, cands, part):
            if p is not None:
                w = min(c, key=writer_key)                    # several candidates, same part: the lowest id names it
                per.setdefault((p, w), []).append((str(i), s, t))
        lines, writers_used = Counter(), {p: set() for p in PARTS}
        for (p, w), wrows in sorted(per.items()):
            for k in range(0, len(wrows), MAX_LINES_PER_FORM):
                form = f"{code[w]}-{k // MAX_LINES_PER_FORM:03d}"     # each writer is in one part only
                mapping.update(_write_form(out, form, wrows[k:k + MAX_LINES_PER_FORM], f"writer {w} (DeepWriting subject id)"))
                lists[p].append(form)
            lines[p] += len(wrows)
            writers_used[p].add(w)
        n_single = sum(1 for c in cands if len(c) == 1)
        n_multi = sum(1 for c in cands if len(c) > 1)
        meta.update({"writer_ids": True, "writer_source": "exact text match against DeepWriting texts + subject_labels",
                     "deepwriting_samples": len(pairs),
                     "writer_match": {"one": n_single, "several": n_multi, "none": len(cands) - n_single - n_multi},
                     "split": {"seed": seed, "n_test": n_test, "n_val1": n_val, "writers_total": len(writers),
                               "rule": "random.Random(seed).shuffle over writers sorted by id (numbers as numbers): first "
                                       "test, then val1, rest train; a line needs ALL candidates in one part; train drops "
                                       "val1/test texts, val1 drops test texts; texts compared whitespace-collapsed",
                               **split_meta},
                     "lines": dict(lines), "unused": dict(why), "unused_total": sum(why.values()),
                     "writers_with_lines": {p: len(v) for p, v in writers_used.items()},
                     "forms": {p: len(v) for p, v in lists.items()},
                     "writer_codes": {code[w]: w for w in every}, "part_of_writer": {code[w]: part_of[w] for w in writers}})
    for p, name in PARTS.items():
        (out / name).write_text("".join(f + "\n" for f in sorted(lists[p])), encoding="utf-8")
    if deepwriting is not None:
        full = [None] * len(texts)
        for (i, _, _), p in zip(rows, part):
            full[i] = p
        sj = split_json(full, part_of, seed)
        if loaded_json is not None:                    # keep the loaded file's own header (writers without lines too)
            sj = {k: loaded_json.get(k, sj[k]) for k in ("seed", "rule", "test_writers", "val_writers")} | {"part": sj["part"]}
        (out / SPLIT_FILE).write_text(json.dumps(sj), encoding="utf-8")
    (out / "testset_t.txt").write_text("", encoding="utf-8")
    meta["line_to_source_index"] = mapping
    (out / MARKER).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def folder_texts(folder: Path) -> set[str]:
    """Every label in an IAM-OnDB-shaped folder (read from the ascii CSR files only; fast)."""
    out = set()
    for p in Path(folder).rglob("*.txt"):
        if "ascii" in p.parts:
            out.update(parse_csr_lines(p.read_text(encoding="utf-8", errors="replace")))
    return out


def overlap(folder_a: Path, folder_b: Path) -> tuple[int, int]:
    """(labels of A also in B, labels of A), exact match after stripping."""
    a = {t.strip() for t in folder_texts(folder_a)}
    b = {t.strip() for t in folder_texts(folder_b)}
    return len(a & b), len(a)


def cmd(args) -> int:
    meta = convert(Path(args.strokes), Path(args.sentences), Path(args.out),
                   deepwriting=Path(args.deepwriting) if args.deepwriting else None, seed=args.seed, limit=args.limit,
                   split_file=Path(args.split_file) if args.split_file else None)
    print(f"Graves 6000 -> IAM-OnDB-shaped folder at {args.out}")
    ok = "matches" if meta["source_matches_expected"] else "DOES NOT match"
    print(f"source: {meta['lines_in_source']} lines; sha256 {ok} the pre-registered files; {meta['skipped_empty']} empty left out")
    if meta["writer_ids"]:
        wm = meta["writer_match"]
        print(f"writers: {wm['one']} lines -> one writer, {wm['several']} -> several, {wm['none']} -> none "
              f"({meta['deepwriting_samples']} DeepWriting samples)")
        s = meta["split"]
        if "computed_lines_differing" in s:
            d = s["computed_lines_differing"]
            print(f"split:   loaded from {s['source'][len('split file '):]}; the split this command computes "
                  + ("agrees with it on every line" if d == 0 else f"DIFFERS from it on {d} lines") )
        else:
            print(f"split:   seed {s['seed']}, {s['writers_total']} writers ({s['n_test']} test / {s['n_val1']} val1 / rest train)")
        print(f"split parts sha256: {s['parts_sha256']} (also written as {SPLIT_FILE})")
        print("lines:   " + " / ".join(f"{p} {meta['lines'].get(p, 0)} ({meta['writers_with_lines'][p]} writers)" for p in PARTS)
              + f" / unused {meta['unused_total']}")
    else:
        print(f"lines:   test {meta['lines']['test']} in {meta['forms']['test']} forms of {LINES_PER_FORM} (no writer ids)")
    if args.check_overlap:
        for f in args.check_overlap:
            n, of = overlap(Path(args.out), Path(f))
            print(f"text overlap with {f}: {n} of {of} labels")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("graves-as-iamondb", help="write the Graves 6000 IAM-OnDB lines out shaped like IAM-OnDB "
                                                 "(all as test, or with --deepwriting a writer- and text-disjoint split)")
    p.add_argument("--strokes", required=True, help="strokes.npy from the Handwriting-synthesis copy")
    p.add_argument("--sentences", required=True, help="sentences.txt from the same copy")
    p.add_argument("--out", required=True, help="new, empty folder")
    p.add_argument("--deepwriting", help="folder with DeepWriting's .npz files: recover writer ids and split by writer")
    p.add_argument("--seed", type=int, default=SPLIT_SEED, help=f"writer-split seed (default {SPLIT_SEED})")
    p.add_argument("--split-file", help="with --deepwriting: use a saved split JSON (one part per source line, e.g. "
                                        "an earlier run's split.json) instead of computing one; prints whether they agree")
    p.add_argument("--check-overlap", nargs="*", metavar="FOLDER",
                   help="IAM-OnDB-shaped folders (e.g. brush-iamondb) to count exact label overlap with")
    p.add_argument("--limit", type=int, help="testing only: the first N source lines")
    p.set_defaults(func=cmd)
