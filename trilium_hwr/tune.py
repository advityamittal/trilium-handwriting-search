"""decode-tune: choose the beam decoder's setting on a validation part, never on a test part.

v0.38.0, design decision 2026-12-14 (written before any real decoding result existed):

1. The ONNX model runs ONCE over every line of the validation part (`--part`, default val1; a part
   whose name doesn't start with "val" is refused) and each line's log-probabilities are kept.
2. Reference rows: greedy decoding, and beam search with no word list.
3. Grid at `--beam-width` (default 16): every lm-weight x word-bonus x oov-penalty.
   Pick: the lowest strict CER; among settings within 0.0005 of it, the higher search hit-rate;
   then the smaller lm-weight, word-bonus and oov-penalty (the weakest prior that does the job).
4. Beam widths (`--widths`, default 4,8,16,32) at that setting. Pick: the lowest CER; among widths
   within 0.0005 of it, the smallest (decoding time matters inside Trilium).
5. Print every row, the chosen setting, and the one `eval` command to run on each test part with
   it; write every row to `--out` (JSON) with the model's and the word list's sha256.

The decoding work is split across `--jobs` worker processes (started with "spawn", which is safe on
macOS); each worker receives its lines' scores once and decodes them for every setting.
Numbers printed here are validation numbers for choosing a setting, not results.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import __version__, evaluate
from .charset import Charset
from .decode import BeamConfig, BeamDecoder, Lexicon, LexiconError, load_lexicon, log_softmax

TIE = 0.0005
ALPHAS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
BETAS = (0.0, 1.0, 2.0, 3.0, 5.0)
OOV_PENALTIES = (0.0, 2.5)
WIDTHS = (4, 8, 16, 32)


def pick_setting(rows: list[dict]) -> dict:
    """Step 3's rule: lowest CER; within TIE of it, higher hit-rate; then the weakest prior."""
    best = min(r["cer"] for r in rows)
    near = [r for r in rows if r["cer"] <= best + TIE]
    return min(near, key=lambda r: (-r["hit_rate"], r["alpha"], r["beta"], r["oov_penalty"]))


def pick_width(rows: list[dict]) -> dict:
    """Step 4's rule: lowest CER; within TIE of it, the smallest beam width."""
    best = min(r["cer"] for r in rows)
    return min((r for r in rows if r["cer"] <= best + TIE), key=lambda r: r["beam_width"])


def _decode_chunk(payload) -> list[list[tuple[str, float]]]:
    """Worker: decode a chunk of lines for every setting -> per setting, (hypothesis, seconds) per line."""
    chars, lexicon, settings, scores = payload
    charset = Charset(chars)
    out = []
    for cfg, use_lexicon in settings:
        dec = BeamDecoder(charset, lexicon if use_lexicon else None, cfg)
        rows = []
        for s in scores:
            t0 = time.perf_counter()
            hyp = dec.decode(s) if s is not None else ""
            rows.append((hyp, time.perf_counter() - t0))
        out.append(rows)
    return out


def decode_all(charset: Charset, lexicon: Lexicon | None, settings: list[tuple[BeamConfig, bool]],
               scores: list[np.ndarray | None], jobs: int = 1) -> list[list[tuple[str, float]]]:
    """Every setting over every line, in line order."""
    if jobs <= 1 or len(scores) < 2:
        return _decode_chunk((charset.chars, lexicon, settings, scores))
    jobs = min(jobs, len(scores))
    chunks = [list(range(j, len(scores), jobs)) for j in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_decode_chunk, [(charset.chars, lexicon, settings, [scores[i] for i in idx])
                                              for idx in chunks]))
    merged: list[list[tuple[str, float] | None]] = [[None] * len(scores) for _ in settings]
    for idx, part in zip(chunks, parts):
        for k, rows in enumerate(part):
            for i, row in zip(idx, rows):
                merged[k][i] = row
    return merged  # type: ignore[return-value]


def _score(items: list[evaluate.Item], rows: list[tuple[str, float]]) -> dict:
    results = [evaluate.Result(it.id, it.group, it.text, hyp, sec) for it, (hyp, sec) in zip(items, rows)]
    s, h = evaluate.score_results(results), evaluate.hit_rate_by_group(results)
    secs = sorted(sec for _, sec in rows)
    return {"cer": s["cer"], "wer": s["wer"], "hit_rate": h["rate"], "hits": h["hits"], "queries": h["queries"],
            "ms_per_line": 1000 * sum(secs) / max(len(secs), 1)}


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _row_text(r: dict) -> str:
    what = r["decoder"] if r["decoder"] != "beam+words" else (
        f"lm {r['alpha']:<5g} bonus {r['beta']:<4g} oov {r['oov_penalty']:<4g}")
    return (f"  {what:<34} width {r.get('beam_width', '-')!s:<3} CER {r['cer']:.4f}  WER {r['wer']:.4f}  "
            f"hit-rate {r['hit_rate']:.1%}  {r['ms_per_line']:.1f} ms/line")


def cmd_decode_tune(args) -> int:
    part = args.part
    if not part.startswith("val"):
        print(f"decode-tune only runs on a validation part (val1, val2, ...), not {part!r}: the setting is "
              f"chosen on validation lines and the test part is decoded once, with `eval`, afterwards")
        return 2
    if not evaluate.scorer_ready():
        print("NOT SCORED - trilium_hwr/score.py is unavailable")
        return 2
    try:
        lexicon = load_lexicon(args.lexicon)
        alphas, betas, oovs = _floats(args.alphas), _floats(args.betas), _floats(args.oov_penalties)
        widths = tuple(int(w) for w in _floats(args.widths))
        if not (alphas and betas and oovs and widths):
            raise ValueError("--alphas, --betas, --oov-penalties and --widths each need at least one value")
        grid = [BeamConfig(args.beam_width, a, b, o, args.prune) for a in alphas for b in betas for o in oovs]
        for g in grid + [BeamConfig(w, 0, 0, 0, args.prune) for w in widths]:
            g.check()
        items, data = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits or args.iamondb), part)
        from .onnx_model import OnnxCtcLine
        rec = OnnxCtcLine(args.model)
        BeamDecoder(rec.charset, lexicon, grid[0])   # alphabet has a space?
    except (LexiconError, ValueError, FileNotFoundError, evaluate.DataError) as e:
        print(str(e))
        return 2
    if not items:
        print(f"no lines in part {part!r}")
        return 2
    items.sort(key=lambda i: i.id)
    if args.limit:
        items = items[: args.limit]

    from .features import line_features

    def one(item):
        x = line_features(item.strokes, step=rec.step)
        return None if len(x) == 0 else log_softmax(rec.scores(x)).astype(np.float32)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        scores = list(pool.map(one, items))
    net_s = time.perf_counter() - t0

    rows: list[dict] = []
    greedy = [(rec.charset.decode_greedy(s.argmax(axis=-1).tolist()) if s is not None else "", 0.0) for s in scores]
    rows.append({"decoder": "greedy", **_score(items, greedy)})
    plain = decode_all(rec.charset, None, [(BeamConfig(args.beam_width, 0, 0, 0, args.prune), False)], scores, args.jobs)
    rows.append({"decoder": "beam", **asdict(BeamConfig(args.beam_width, 0, 0, 0, args.prune)), **_score(items, plain[0])})

    t1 = time.perf_counter()
    out = decode_all(rec.charset, lexicon, [(g, True) for g in grid], scores, args.jobs)
    grid_rows = [{"decoder": "beam+words", **asdict(g), **_score(items, o)} for g, o in zip(grid, out)]
    chosen = pick_setting(grid_rows)
    wcfg = [BeamConfig(w, chosen["alpha"], chosen["beta"], chosen["oov_penalty"], args.prune) for w in widths]
    wout = decode_all(rec.charset, lexicon, [(g, True) for g in wcfg], scores, args.jobs)
    width_rows = [{"decoder": "beam+words", **asdict(g), **_score(items, o)} for g, o in zip(wcfg, wout)]
    final = pick_width(width_rows)
    decode_s = time.perf_counter() - t1

    lines = [f"trilium_hwr {__version__} decode-tune  started {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"model: {args.model} (sha256 {_sha256(Path(args.model))[:16]})",
             f"word list: {args.lexicon} ({len(lexicon)} words, sha256 {lexicon.sha256[:16]})",
             f"data: {args.iamondb} part {part}: {len(items)} lines, {len({i.group for i in items})} forms"
             + (f" (limited to the first {args.limit} by id)" if args.limit else ""),
             f"machine: {platform.platform()}  python {platform.python_version()}  jobs={args.jobs}  "
             f"network pass {net_s:.0f} s, decoding {decode_s:.0f} s",
             "VALIDATION numbers for choosing a setting; not results.",
             "reference:"] + [_row_text(r) for r in rows] + \
            [f"grid at width {args.beam_width} ({len(grid_rows)} settings), best 10 by CER:"] + \
            [_row_text(r) for r in sorted(grid_rows, key=lambda r: r["cer"])[:10]] + \
            [f"chosen (lowest CER; within {TIE} -> higher hit-rate, then smaller weights): "
             f"lm-weight {chosen['alpha']:g}, word-bonus {chosen['beta']:g}, oov-penalty {chosen['oov_penalty']:g}",
             "beam widths at that setting:"] + [_row_text(r) for r in width_rows] + \
            [f"chosen width {final['beam_width']} (lowest CER; within {TIE} -> smallest)",
             f"vs greedy on {part}: CER {rows[0]['cer']:.4f} -> {final['cer']:.4f}, "
             f"hit-rate {rows[0]['hit_rate']:.1%} -> {final['hit_rate']:.1%}",
             "frozen setting; decode each test part ONCE with:",
             f"  python -m trilium_hwr eval --model {args.model} --iamondb <test folder> --splits <test folder> "
             f"--part test --decoder beam --lexicon {args.lexicon} --beam-width {final['beam_width']} "
             f"--lm-weight {final['alpha']:g} --word-bonus {final['beta']:g} --oov-penalty {final['oov_penalty']:g} "
             f"--prune {args.prune:g} --ci"]
    out_path = Path(args.out) if args.out else Path("results") / f"decode-tune-{Path(args.model).stem}-{part}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "trilium_hwr": __version__, "model": args.model, "model_sha256": _sha256(Path(args.model)),
        "lexicon": args.lexicon, "lexicon_sha256": lexicon.sha256, "lexicon_header": lexicon.header,
        "data": {**data, "folder": args.iamondb, "lines": len(items), "limit": args.limit},
        "rule": {"tie": TIE, "grid": "lowest CER; within tie: higher hit-rate, then smaller alpha, beta, oov_penalty",
                 "width": "lowest CER; within tie: smallest width"},
        "reference": rows, "grid": grid_rows, "widths": width_rows,
        "chosen": {k: final[k] for k in ("beam_width", "alpha", "beta", "oov_penalty", "prune")},
        "machine": platform.platform(), "python": platform.python_version()}, indent=1), encoding="utf-8")
    lines.append(f"all rows: {out_path}")
    print("\n".join(lines))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("decode-tune", help="choose the beam decoder's setting on a validation part "
                                           "(never test); prints the eval command for the test part")
    p.add_argument("--model", required=True, help="an ONNX CTC model (its .charset.json beside it)")
    p.add_argument("--iamondb", required=True, help="IAM-OnDB-shaped folder holding the validation part")
    p.add_argument("--splits", help="its task lists (default: the --iamondb folder)")
    p.add_argument("--part", default="val1", help="validation part (default val1; test parts are refused)")
    p.add_argument("--lexicon", required=True, help="word list from make-lexicon")
    p.add_argument("--beam-width", type=int, default=16, help="width for the weight grid (default 16)")
    p.add_argument("--alphas", default=",".join(f"{a:g}" for a in ALPHAS), help="lm-weights to try")
    p.add_argument("--betas", default=",".join(f"{b:g}" for b in BETAS), help="word bonuses to try")
    p.add_argument("--oov-penalties", default=",".join(f"{o:g}" for o in OOV_PENALTIES), help="oov penalties to try")
    p.add_argument("--widths", default=",".join(str(w) for w in WIDTHS), help="beam widths tried at the chosen weights")
    p.add_argument("--prune", type=float, default=-10.0, help="per-frame log-probability floor (default -10)")
    p.add_argument("--jobs", type=int, default=4, help="worker processes for decoding (default 4)")
    p.add_argument("--limit", type=int, help="only the first N lines by id (smoke runs)")
    p.add_argument("--out", help="JSON file for every row (default results/decode-tune-<model>-<part>.json)")
    p.set_defaults(func=cmd_decode_tune)
