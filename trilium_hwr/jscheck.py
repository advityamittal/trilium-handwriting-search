"""Does the exported recogniser give the same answer in JavaScript as in Python?

Trilium's OCR runs in its Node server (apps/server/src/services/ocr/, integration-notes.md), so a
recogniser shipped there would load through onnxruntime-node, and a browser or standalone build
would need onnxruntime-web (WebAssembly). Every number in eval.md comes from Python's onnxruntime.
This module writes a fixture -- the model, some line inputs, and the scores Python's onnxruntime
gives for them -- and js/ort-check.mjs runs the same model on the same inputs in onnxruntime-node
and onnxruntime-web and compares: output shapes, the largest score difference, and whether every
frame's best class (what greedy CTC decoding reads) is the same. It also times one forward pass.

What this is NOT: the Trilium `HandwritingProcessor` (milestone 6, the author's piece). ort-check.mjs
runs the model on features computed in Python; the whole pipeline in JavaScript is checked by the
v0.43.0 fixtures below.

v0.41.0: with `js-fixture --decoder beam ...` it also writes a decoder fixture (write_decoder_fixture):
each input's model scores, the decoder setting, the word list and the text Python's BeamDecoder gives,
and js/decode-check.mjs decodes the same scores with js/decode.mjs and compares the text.

v0.43.0: with `js-fixture --notes` it also writes the whole recogniser's fixtures, for the JavaScript
port of everything from a note's saved JSON to its text (js/features.mjs, js/note.mjs, js/recognise.mjs):
lines.fixture.json (each line's strokes, the sha256 of its Python features and the text OnnxCtcLine gives,
for js/e2e-check.mjs) and notes.fixture.json (whole notes in Trilium's format, the lines each grouping
makes of them as stroke indices, and the text recognise_note gives with each grouping, for
js/note-check.mjs). The notes are pages: a form's lines stacked at 1.25 line-heights, as written and
again with 2% of the strokes moved to the end of the writing order (simulated late corrections).

Fixture format (JSON, one file per model): float32 arrays are stored as base64 of their
little-endian bytes, so JavaScript reads back exactly the numbers Python used.
"""
from __future__ import annotations

import base64
import hashlib
import json
import random
import shutil
import statistics
import zlib
from pathlib import Path

import numpy as np

from . import __version__
from .features import FEATURES

FORMAT = "trilium-hwr-js-fixture/1"
DECODER_FORMAT = "trilium-hwr-js-decoder-fixture/1"
LINES_FORMAT = "trilium-hwr-js-lines-fixture/1"
NOTES_FORMAT = "trilium-hwr-js-notes-fixture/1"
PAGE_PITCH = 1.25      # line pitch of the fixture pages, in median line heights
LATE_SHARE = 0.02      # share of a page's strokes moved to the end for the "late" copy
# Lengths (in input points) for random inputs: the export's minimum (2), an odd length (the conv
# halves the frame rate), and lengths around real lines (synthetic lines: median ~730 points).
RANDOM_LENGTHS = (2, 3, 101, 400, 1000, 1600)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def unb64(s: str, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4").reshape(shape)


def random_inputs(lengths=RANDOM_LENGTHS, seed: int = 0) -> list[tuple[str, np.ndarray]]:
    """Feature rows shaped like real ones: small dx, dy steps and a pen lift every ~20 points."""
    rng = np.random.default_rng(seed)
    out = []
    for t in lengths:
        x = rng.normal(0, 0.05, size=(t, len(FEATURES))).astype(np.float32)
        x[:, 2] = (rng.random(t) < 0.05).astype(np.float32)
        out.append((f"random-{t}", x))
    return out


def item_inputs(items, limit: int) -> list[tuple[str, np.ndarray]]:
    """Features of the first `limit` usable lines (0 = all) of a test set (evaluate.*_items), computed by
    the same features.line_features the Python recogniser uses."""
    from .features import line_features
    out = []
    for it in items:
        x = line_features(it.strokes)
        if len(x) >= 2:
            out.append((it.id, x.astype(np.float32)))
        if limit and len(out) >= limit:
            break
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_fixture(model: Path, inputs: list[tuple[str, np.ndarray]], source: str) -> dict:
    """Run every input through Python's onnxruntime (1 thread) and record inputs and scores."""
    from .onnx_model import _ort, _session
    model = Path(model)
    sess = _session(model, threads=1)
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    cases = []
    for case_id, x in inputs:
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or len(x) < 2:
            raise ValueError(f"{case_id}: features must be (T >= 2, {len(FEATURES)}), got {x.shape}")
        scores = sess.run([out.name], {inp.name: x[None].astype(np.float32)})[0]
        cases.append({"id": case_id, "x_shape": [1, *x.shape], "x": b64(x),
                      "scores_shape": list(scores.shape), "scores": b64(scores)})
    return {"format": FORMAT, "trilium_hwr": __version__, "model": model.name,
            "model_sha256": _sha256(model), "model_bytes": model.stat().st_size,
            "python_onnxruntime": _ort().__version__, "input": inp.name, "output": out.name,
            "source": source, "cases": cases}


def write_fixtures(models: list[Path], inputs: list[tuple[str, np.ndarray]], source: str, out_dir: Path) -> list[Path]:
    """Copy each model (and its alphabet) into out_dir and write `<stem>.fixture.json` beside it."""
    from .onnx_model import charset_path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for m in models:
        m = Path(m)
        dest = out_dir / m.name
        if dest.resolve() != m.resolve():
            shutil.copyfile(m, dest)
            if charset_path(m).exists():
                shutil.copyfile(charset_path(m), charset_path(dest))
        fx = make_fixture(dest, inputs, source)
        path = out_dir / (dest.stem + ".fixture.json")
        path.write_text(json.dumps(fx), encoding="utf-8")
        written.append(path)
    return written


def read_fixture(path: Path) -> dict:
    fx = json.loads(Path(path).read_text(encoding="utf-8"))
    if fx.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} fixture")
    return fx


def compare(fx: dict, got: dict[str, np.ndarray], atol: float = 1e-3) -> dict:
    """The same comparison js/ort-check.mjs makes, in Python (used by the tests on the Python
    side, so both sides agree on what 'the same' means). `got` maps case id -> scores (1, T', C).
    Pass = every output has the right shape and no frame's best class differs (greedy CTC decoding
    reads only the best class, so the decoded text is then identical). A frame only counts as
    different when Python's top-2 margin there is above atol (a near-tie may flip on rounding
    without changing anything real). The largest score difference is reported beside it;
    `scores_within_atol` says whether it stays under atol (int8 kernels differ between runtimes, so
    their scores may drift further than fp32's without changing a single best class)."""
    worst, flips, frames, bad_shapes = 0.0, 0, 0, []
    for c in fx["cases"]:
        ref = unb64(c["scores"], c["scores_shape"])
        g = got[c["id"]]
        if list(g.shape) != list(ref.shape):
            bad_shapes.append(c["id"])
            continue
        worst = max(worst, float(np.max(np.abs(g - ref))) if ref.size else 0.0)
        top2 = np.sort(ref[0], axis=-1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
        differ = ref[0].argmax(-1) != g[0].argmax(-1)
        flips += int(np.sum(differ & (margin > atol)))
        frames += ref.shape[1]
    ok = not bad_shapes and flips == 0
    return {"ok": ok, "max_abs_diff": worst, "scores_within_atol": worst <= atol, "argmax_flips": flips,
            "frames": frames, "bad_shapes": bad_shapes}


def fixture_scores(fx: dict) -> list[tuple[str, np.ndarray]]:
    """A model fixture's cases as (id, (T', C) scores): the scores Python's onnxruntime gave."""
    return [(c["id"], unb64(c["scores"], c["scores_shape"])[0]) for c in fx["cases"]]


def write_decoder_fixture(cases: list[tuple[str, np.ndarray]], decoder, out_dir: Path, model_name: str,
                          source: str) -> Path:
    """For js/decode-check.mjs: every case's (T, C) scores decoded by Python's BeamDecoder.
    Writes decoder.scores.f32 (float32, little-endian, cases one after another), decoder.fixture.json
    (alphabet, setting, Python's text per case) and, with a word list, decoder.lexicon.tsv (the
    file's bytes, so JavaScript reads exactly the list Python read)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chars = decoder.charset.chars
    c_count = decoder.charset.num_classes
    lines, arrays = [], []
    for case_id, s in cases:
        s = np.asarray(s, dtype=np.float32)
        if s.ndim != 2 or s.shape[1] != c_count:
            raise ValueError(f"{case_id}: scores must be (T, {c_count}), got {s.shape}")
        arrays.append(s)
        lines.append({"id": case_id, "T": int(s.shape[0]), "py": decoder.decode(s)})
    flat = np.concatenate(arrays) if arrays else np.zeros((0, c_count), dtype=np.float32)
    flat.astype("<f4").tofile(out_dir / "decoder.scores.f32")
    cfg = decoder.config
    fx = {"format": DECODER_FORMAT, "trilium_hwr": __version__, "model": model_name, "source": source,
          "chars": chars, "C": c_count,
          "config": {"beam_width": cfg.beam_width, "alpha": cfg.alpha, "beta": cfg.beta,
                     "oov_penalty": cfg.oov_penalty, "prune": cfg.prune},
          "lexicon": None, "lexicon_sha256": None, "lines": lines}
    if decoder.lexicon is not None:
        shutil.copyfile(decoder.lexicon.path, out_dir / "decoder.lexicon.tsv")
        fx["lexicon"], fx["lexicon_sha256"] = "decoder.lexicon.tsv", decoder.lexicon.sha256
    path = out_dir / "decoder.fixture.json"
    path.write_text(json.dumps(fx), encoding="utf-8")
    return path


def _decoder_json(decoder, out_dir: Path) -> tuple[dict | None, str | None, str | None]:
    """The decoder setting as the JavaScript checks read it, and the word list copied into out_dir."""
    if decoder is None:
        return None, None, None
    cfg = decoder.config
    setting = {"beam_width": cfg.beam_width, "alpha": cfg.alpha, "beta": cfg.beta,
               "oov_penalty": cfg.oov_penalty, "prune": cfg.prune}
    if decoder.lexicon is None:
        return setting, None, None
    dest = out_dir / "decoder.lexicon.tsv"
    if Path(decoder.lexicon.path).resolve() != dest.resolve():
        shutil.copyfile(decoder.lexicon.path, dest)
    return setting, dest.name, decoder.lexicon.sha256


def page_strokes(lines: list[list[list[tuple]]], pitch: float = PAGE_PITCH, late: float = 0.0,
                 seed: int = 0) -> list[list[tuple[float, float, float]]]:
    """Lines (each a list of strokes, each a list of (x, y[, pressure]) points) stacked into one page,
    as in the page tests: scaled so the median line height is 60 units, every line left-aligned at x 0
    and placed `pitch` x 60 below the one before. With late > 0, int(late x strokes) strokes, chosen by
    random.Random(seed), are moved to the end of the writing order (simulated late corrections)."""
    def ys(line):
        return [p[1] for s in line for p in s]
    k = 60.0 / statistics.median(max(max(ys(l)) - min(ys(l)), 1e-6) for l in lines)
    page = []
    for i, line in enumerate(lines):
        x0 = min(p[0] for s in line for p in s)
        y0 = min(ys(line))
        for s in line:
            page.append([((p[0] - x0) * k, (p[1] - y0) * k + i * pitch * 60.0, p[2] if len(p) > 2 else 0.5)
                         for p in s])
    if late > 0:
        moved = sorted(random.Random(seed).sample(range(len(page)), int(late * len(page))))
        gone = set(moved)
        page = [s for j, s in enumerate(page) if j not in gone] + [page[j] for j in moved]
    return page


def form_pages(forms: list[tuple[str, list[list[list[tuple]]]]], late: float = LATE_SHARE) -> list[tuple[str, str]]:
    """(title, note content) per form, as written and with `late` of its strokes added late (seeded by
    the form's name, so the same form always gets the same late strokes)."""
    from .ink import build_note
    out = []
    for name, lines in forms:
        out.append((name, build_note(page_strokes(lines))))
        if late > 0:
            seed = zlib.crc32(name.encode("utf-8")) ^ 125
            out.append((f"{name} ({late:.0%} late)", build_note(page_strokes(lines, late=late, seed=seed))))
    return out


def _features_sha256(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def write_note_fixtures(recogniser, line_items, notes: list[tuple[str, str]], out_dir: Path,
                        source: str) -> list[Path]:
    """For js/e2e-check.mjs and js/note-check.mjs. `recogniser` is an OnnxCtcLine whose model file is
    in out_dir (its decoder, if any, is written down and its word list copied); `line_items` are
    evaluate.Item lines; `notes` are (title, content) pairs (form_pages)."""
    from .features import line_features
    from .ink import parse_ink
    from .onnx_model import charset_path
    from .recognise import GROUPINGS, recognise_note
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = Path(recogniser.model)
    if model.resolve().parent != out_dir.resolve():
        raise ValueError(f"{model} must be in {out_dir}: the JavaScript checks load it from there")
    decoder, lexicon, lexicon_sha = _decoder_json(recogniser.decoder, out_dir)
    head = {"trilium_hwr": __version__, "model": model.name, "charset": charset_path(model).name,
            "step": recogniser.step, "decoder": decoder, "lexicon": lexicon, "lexicon_sha256": lexicon_sha,
            "source": source}
    lines = []
    for it in line_items:
        x = line_features(it.strokes, step=recogniser.step)
        text, conf, frames = recogniser.recognise_line_with_confidence(it.strokes)
        lines.append({"id": it.id, "strokes": [[list(p) for p in s.points] for s in it.strokes], "n": int(len(x)),
                      "feat_sha256": _features_sha256(x), "py": text, "conf": conf, "frames": frames})
    lines_path = out_dir / "lines.fixture.json"
    lines_path.write_text(json.dumps({"format": LINES_FORMAT, **head, "lines": lines}), encoding="utf-8")
    note_rows = []
    for title, content in notes:
        pen = parse_ink(content).pen_strokes()
        index = {id(s): j for j, s in enumerate(pen)}
        row = {"title": title, "content": content, "strokes": len(pen), "groups": {}, "py": {}, "conf": {}}
        for name, group in GROUPINGS.items():
            row["groups"][name] = [[index[id(s)] for s in line.strokes] for line in group(pen)]
            note = recognise_note(content, recogniser, title, group=group)
            row["py"][name], row["conf"][name] = note.text, note.confidence
        note_rows.append(row)
    notes_path = out_dir / "notes.fixture.json"
    notes_path.write_text(json.dumps({"format": NOTES_FORMAT, **head, "groupings": list(GROUPINGS),
                                      "notes": note_rows}), encoding="utf-8")
    return [lines_path, notes_path]
