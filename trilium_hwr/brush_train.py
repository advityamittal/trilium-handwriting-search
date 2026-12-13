"""BRUSH as the TRAINING set: write it out shaped like IAM-OnDB so `train`, `eval` and `run` work unchanged.

Why (v0.32.0, decided 2026-12-13): IAM-OnDB's only
download host (fki.tic.heia-fr.ch) has served an expired TLS certificate since 2026-07-29 (checked
from the author's Mac 2026-12-13 21:15 UTC: Let's Encrypt R12, notAfter Jul 29 12:58:21 2026 GMT). We do
not download around a broken certificate, and registration there sends a password. BRUSH (170
writers, stylus on a tablet; non-commercial research licence) is the data we can get, so it becomes
train + validation + test, split by WRITER so no test writer is ever seen in training.

Pre-registered split (written before any training on BRUSH, 2026-12-13): writers are ordered by
BRUSH's numeric writer id, shuffled with numpy default_rng(SPLIT_SEED); the first N_TEST writers are
"test", the next N_VAL are "val1", the rest "train". 20 test writers matches the BRUSH paper's own
writer-disjoint test size (Kotani et al. 2020, sec. 4). Only original drawings are used (never the
_resample20/_resample25 copies). Drawings on the BRUSH authors' own leave-out list and unreadable
files are left out of every part and counted.

Output, as `synthetic.write_set` lays out IAM-OnDB:
  <out>/lineStrokes-all/lineStrokes/<w>/<w>-<page>/<w>-<page>-<nn>.xml
  <out>/ascii-all/ascii/<w>/<w>-<page>/<w>-<page>.txt     (CSR block, one line per drawing)
  <out>/trainset.txt, testset_v.txt, testset_f.txt         (form ids per part)
  <out>/BRUSH-AS-IAMONDB.json                              (the mapping, counts, split, seed)
Writer codes are a00..a99, b00..b69 (IAM-OnDB's line-id pattern takes a letter and two digits).
Coordinates are BRUSH pixels x 10, rounded (IAM-OnDB-like integers; our features normalise scale).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .brush import drawing_files, find_root, load_drawing, on_authors_list, BrushFormatError

SPLIT_SEED = 20261213
N_TEST = 20
N_VAL = 15
LINES_PER_FORM = 10
SCALE = 10.0
PARTS = {"train": "trainset.txt", "val1": "testset_v.txt", "test": "testset_f.txt"}


def writer_code(i: int) -> str:
    if not 0 <= i < 2600:
        raise ValueError("at most 2600 writers")
    return f"{chr(ord('a') + i // 100)}{i % 100:02d}"


def split_writers(writers: list[str], seed: int = SPLIT_SEED, n_test: int = N_TEST, n_val: int = N_VAL) -> dict[str, str]:
    """BRUSH writer id -> part. Deterministic; numeric ids sort as numbers."""
    key = lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s)  # noqa: E731
    ordered = sorted(set(writers), key=key)
    if len(ordered) < n_test + n_val + 1:
        n_test = max(1, len(ordered) // 5) if len(ordered) >= 3 else 0
        n_val = max(1, len(ordered) // 10) if len(ordered) >= 3 else 0
    perm = np.random.default_rng(seed).permutation(len(ordered))
    out = {}
    for rank, idx in enumerate(perm):
        out[ordered[idx]] = "test" if rank < n_test else "val1" if rank < n_test + n_val else "train"
    return out


def _xml(strokes) -> str:
    body = "".join("<Stroke>" + "".join(f'<Point x="{round(p[0] * SCALE)}" y="{round(p[1] * SCALE)}" time="0"/>'
                                         for p in s.points) + "</Stroke>" for s in strokes)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<WhiteboardCaptureSession><StrokeSet>{body}</StrokeSet></WhiteboardCaptureSession>\n'


def convert(root: Path, out: Path, seed: int = SPLIT_SEED, limit_per_writer: int | None = None) -> dict:
    root, out = find_root(Path(root)), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; give a new folder")
    files = drawing_files(root)
    writers = sorted({f.parent.name for f in files}, key=lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s))
    code = {w: writer_code(i) for i, w in enumerate(writers)}
    part_of = split_writers(writers, seed)
    per_writer: dict[str, list] = {}
    skipped, excluded = [], 0
    for f in files:
        w = f.parent.name
        if on_authors_list(w, f.name):
            excluded += 1
            continue
        if limit_per_writer and len(per_writer.get(w, [])) >= limit_per_writer:
            continue
        try:
            d = load_drawing(f)
        except (BrushFormatError, OSError) as e:
            skipped.append(f"{w}/{f.name}: {e}"[:200])
            continue
        if "\n" in d.text or not d.text.strip():
            skipped.append(f"{w}/{f.name}: unusable text")
            continue
        per_writer.setdefault(w, []).append((f.name, d))
    lists = {p: [] for p in PARTS}
    lines = Counter()
    mapping = {}
    for w, rows in per_writer.items():
        c = code[w]
        for page in range(0, len(rows), LINES_PER_FORM):
            form = f"{c}-{page // LINES_PER_FORM:03d}"
            chunk = rows[page:page + LINES_PER_FORM]
            sd = out / "lineStrokes-all" / "lineStrokes" / c / form
            sd.mkdir(parents=True, exist_ok=True)
            for k, (name, d) in enumerate(chunk, 1):
                line_id = f"{form}-{k:02d}"
                (sd / f"{line_id}.xml").write_text(_xml(d.strokes), encoding="utf-8")
                mapping[line_id] = f"{w}/{name}"
            ad = out / "ascii-all" / "ascii" / c / form
            ad.mkdir(parents=True, exist_ok=True)
            (ad / f"{form}.txt").write_text(f"Name: {form}\nBRUSH writer {w} (converted, see BRUSH-AS-IAMONDB.json)\n\nCSR:\n\n"
                                           + "\n".join(d.text for _, d in chunk) + "\n", encoding="utf-8")
            lists[part_of[w]].append(form)
            lines[part_of[w]] += len(chunk)
    for part, name in PARTS.items():
        (out / name).write_text("".join(f + "\n" for f in sorted(lists[part])), encoding="utf-8")
    (out / "testset_t.txt").write_text("", encoding="utf-8")   # IAM-OnDB's val2 list: no BRUSH writers in it, on purpose
    writers_per_part = Counter(part_of[w] for w in per_writer)
    meta = {
        "what": "BRUSH (Kotani, Tellex, Tompkin, ECCV 2020) written out shaped like IAM-OnDB. NOT IAM-OnDB.",
        "licence": "BRUSH: non-commercial research only (Brown CS copyright notice); cite the paper.",
        "split": {"seed": seed, "n_test_writers": writers_per_part["test"], "n_val1_writers": writers_per_part["val1"],
                  "n_train_writers": writers_per_part["train"], "rule": "numpy default_rng(seed).permutation over writers "
                  "sorted by numeric id: first test, then val1, rest train"},
        "lines": dict(lines), "forms": {p: len(v) for p, v in lists.items()},
        "authors_excluded_left_out": excluded, "skipped": len(skipped), "skipped_examples": skipped[:20],
        "writer_codes": {code[w]: w for w in writers}, "part_of_writer": {code[w]: part_of[w] for w in writers},
        "line_to_brush_file": mapping, "coordinate_scale": SCALE,
    }
    (out / "BRUSH-AS-IAMONDB.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def cmd(args) -> int:
    meta = convert(Path(args.root), Path(args.out), seed=args.seed, limit_per_writer=args.limit_per_writer)
    s = meta["split"]
    print(f"BRUSH -> IAM-OnDB-shaped folder at {args.out}")
    print(f"writers: train {s['n_train_writers']} / val1 {s['n_val1_writers']} / test {s['n_test_writers']} (seed {s['seed']}, writer-disjoint)")
    print(f"lines:   " + " / ".join(f"{p} {meta['lines'].get(p, 0)}" for p in PARTS))
    print(f"left out: {meta['authors_excluded_left_out']} on the BRUSH authors' list, {meta['skipped']} unreadable")
    print(f"next: python -m trilium_hwr run --iamondb {args.out} --stride4 --dry-run")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("brush-as-iamondb", help="write BRUSH out shaped like IAM-OnDB (writer-disjoint train/val1/test) "
                                                "so train/eval/run use it as the training set")
    p.add_argument("--root", required=True, help="the unzipped BRUSH download")
    p.add_argument("--out", required=True, help="new, empty folder")
    p.add_argument("--seed", type=int, default=SPLIT_SEED, help=f"writer-split seed (pre-registered: {SPLIT_SEED})")
    p.add_argument("--limit-per-writer", type=int, help="testing only: at most this many drawings per writer")
    p.set_defaults(func=cmd)
