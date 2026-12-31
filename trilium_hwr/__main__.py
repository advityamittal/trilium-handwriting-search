"""Command line: data checks that run where the data is (the author's computer for IAM-OnDB).

  python -m trilium_hwr iamondb-check --root ./data/iamondb [--splits DIR [--writers DIR]] [--render 3 --out ./renders]
  python -m trilium_hwr native-check export.zip
  python -m trilium_hwr brush-check --root ./data/brush [--charset models/run1/model.charset.json] [--render 3]
  python -m trilium_hwr eval --baseline tesseract-line --iamondb ./data/iamondb --splits DIR --part test
  python -m trilium_hwr eval --baseline tesseract-line --native hwr-set.zip
  python -m trilium_hwr eval --baseline tesseract-page --iamondb ./data/iamondb --splits DIR --part test
  .venv-xhtr/bin/python -m trilium_hwr eval --baseline xournalpp-htr --native hwr-set.zip   (own environment: requirements-xhtr.txt)
  python -m trilium_hwr eval --baseline vlm-line --iamondb ./data/iamondb --splits DIR --part test   (Ollama running locally)
  python -m trilium_hwr eval --model models/run1/model.onnx --brush ./data/brush   (held-out: other writers, stylus tablet)
  python -m trilium_hwr make-lexicon --out ./data/lexicon-en-50k.tsv   (general English word list; requirements-decode.txt)
  python -m trilium_hwr decode-tune --model m.onnx --iamondb ./data/mix1 --lexicon ./data/lexicon-en-50k.tsv   (validation only)
  python -m trilium_hwr eval --model m.onnx ... --decoder beam --lexicon L --beam-width 16 --lm-weight A --word-bonus B
  python -m trilium_hwr rescore results/<run>.jsonl [--novel-text-only] [--ci] [--iamondb <folder>]
  python -m trilium_hwr compare results/A.jsonl results/B.jsonl [--novel-text-only] [--iamondb <folder>]   (A minus B, paired interval)
  python -m trilium_hwr features-check --iamondb ./data/iamondb --splits DIR --part train [--augment-preview 6]
  python -m trilium_hwr recognise note.json|export.zip [--baseline tesseract-line | --model m.onnx]
  python -m trilium_hwr pages --model m.onnx --iamondb DIR [--part test] [--decoder beam --lexicon L ...] [--ci]
      (the page test: whole pages of each form, three line groupings, simulated late corrections)
  python -m trilium_hwr native hwr-set.zip --model m.onnx [--decoder beam --lexicon L ...] [--grouping robust,geometric]
      (the Trilium-native set, each note read whole: CER, search hit-rate and lines found per note and overall)
  python -m trilium_hwr bench model.onnx [--int8]
  python -m trilium_hwr js-fixture model.onnx [--int8] --out js-check [--iamondb DIR --splits DIR --part test] [--notes]
      [--decoder beam --lexicon L ...]
      then: cd js && npm ci && node ort-check.mjs ../js-check   (same scores in onnxruntime-node / -web?)
            node decode-check.mjs ../js-check                  (with --decoder beam: same text from js/decode.mjs?)
  python -m trilium_hwr train --iamondb ./data/iamondb --splits DIR [--model-module trilium_hwr.model:build] --out models/run1 [--augment] [--init models/synth] [--resume]
      [--aug-slant 0.3 --aug-stretch 0.1 --aug-rotate 0.05 --aug-jitter 0]   (ranges picked with --augment-preview)
  python -m trilium_hwr synth --out ./data/synth --writers 40 --lines-per-writer 50   (font strokes, not handwriting)
  python -m trilium_hwr doctor [--iamondb ./data/iamondb --splits DIR] [--native hwr-set.zip] [--brush ./data/brush] [--init models/synth]   (check this computer first)
  python -m trilium_hwr run --iamondb ./data/iamondb [--out runs/mac1] [--brush ./data/brush] [--pretrain | --stride4] [--resume] [--dry-run]
      (all of the above in SHIP.md's order, one SUMMARY.txt to paste back; trilium_hwr/macrun.py)

Each prints a short, copy-pasteable summary. eval saves every hypothesis first, then prints strict
CER/WER and the search hit-rate (trilium_hwr/score.py, written on 2026-12-09).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from . import evaluate, intervals
from .augment import AugmentConfig
from .baselines import RecogniserUnavailable, get_baseline
from .brush import AUTHORS_EXCLUDED, iter_drawings
from .iamondb import (PUBLISHED_LINES, assign_by_lists, check_writer_independent, form_alignment,
                      iter_samples, load_split_lists, read_writer_map)
from .native import NativeSetMismatch, label_note, load_sentences
from .render import render_strokes
from .trilium_export import iter_handwriting_notes


def cmd_iamondb_check(args) -> int:
    skipped: list[str] = []
    samples = list(iter_samples(Path(args.root), skipped))
    print(f"trilium_hwr {__version__} iamondb-check root={args.root}")
    print(f"labelled lines: {len(samples)}  forms: {len({s.form_id for s in samples})}  "
          f"skipped (no label / no strokes): {len(skipped)}")
    if samples:
        chars = sum(len(s.text) for s in samples)
        pts = sum(len(st.points) for s in samples for st in s.strokes)
        print(f"characters: {chars}  mean chars/line: {chars / len(samples):.1f}  "
              f"mean points/line: {pts / len(samples):.0f}")
        ltr = sum(1 for s in samples if s.strokes[0].bbox()[0] < s.strokes[-1].bbox()[2]) / len(samples)
        print(f"first stroke left of last stroke: {ltr:.1%} (expect ~100% for left-to-right writing)")
    checked, misaligned = form_alignment(Path(args.root))
    print(f"label/stroke alignment: {checked - len(misaligned)}/{checked} forms have as many CSR label "
          f"lines as line-stroke files" + (f"; differ: {', '.join(misaligned[:8])}"
                                           + (" ..." if len(misaligned) > 8 else "") if misaligned else ""))
    if args.splits:
        parts = load_split_lists(Path(args.splits))
        counts = Counter(assign_by_lists(s.line_id, parts) or "unlisted" for s in samples)
        print("split (official lists): " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        print("published (Carbune et al. 2020; test also on the download page): " + "  ".join(
            f"{k}={v}" + ("" if counts.get(k, 0) == v else f" (ours {counts.get(k, 0) - v:+d})")
            for k, v in PUBLISHED_LINES.items()))
        if args.writers:
            writer_of = read_writer_map(Path(args.writers))
            forms = {s.form_id: assign_by_lists(s.line_id, parts) for s in samples}
            listed = {f: part for f, part in forms.items() if part}
            known = {f: part for f, part in listed.items() if f in writer_of}
            shared = check_writer_independent(known, writer_of)
            per_part = Counter(part for _, part in {(writer_of[f], part) for f, part in known.items()})
            print(f"writers: {len(writer_of)} forms mapped from {args.writers}; {len(known)}/{len(listed)} listed forms "
                  f"have a writer; writers per part: " + "  ".join(f"{k}={per_part[k]}" for k in sorted(per_part)))
            print("writer-independent: " + ("yes, no writer in two parts" if not shared else
                                            f"NO, {len(shared)} writers in more than one part: {', '.join(shared[:10])}"))
    if args.render:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for s in samples[: args.render]:
            render_strokes(s.strokes, height=96).save(out / f"{s.line_id}.png")
            print(f"rendered {s.line_id}.png  label: {s.text}")
    return 0


def cmd_native_check(args) -> int:
    blocks = load_sentences()
    notes = iter_handwriting_notes(args.export)
    print(f"trilium_hwr {__version__} native-check {args.export}: {len(notes)} handwriting notes")
    ok = bad = 0
    for note in notes:
        try:
            labelled = label_note(note, blocks)
            ok += len(labelled)
            print(f"  OK  {note.title}: {len(labelled)} lines")
        except NativeSetMismatch as e:
            bad += 1
            print(f"  ??  {e}")
    print(f"labelled lines: {ok}  notes needing a look: {bad}")
    if bad:
        print("a note whose row count differs: if every row is written once, the line splitter got it wrong; "
              "leave it, `native` scores it whole (only `eval --native`, line by line, needs it to pair)")
    return 0 if bad == 0 else 1


def cmd_eval(args) -> int:
    if getattr(args, "novel_text_only", False) and not args.iamondb:   # a flag mistake: say so before loading anything
        print("--novel-text-only needs --iamondb (the train part's texts come from its task lists)")
        return 2
    try:
        if args.iamondb:
            if not args.splits:
                print("--splits is required with --iamondb (official task lists; no random split)")
                return 2
            items, data = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits), args.part)
        elif getattr(args, "brush", None):
            items, data = evaluate.brush_items(Path(args.brush))
        else:
            items, data = evaluate.native_items(Path(args.native))
    except (evaluate.DataError, FileNotFoundError) as e:
        print(f"data problem: {e}")
        return 2
    if not items:
        print("no lines to evaluate")
        return 2
    items.sort(key=lambda i: i.id)
    try:
        rec = _recogniser(args)
    except (RecogniserUnavailable, FileNotFoundError, ValueError) as e:
        print(str(e))
        return 2
    page = getattr(rec, "unit", "line") == "page"
    charset = getattr(rec, "charset", None)
    seen = None
    if getattr(args, "novel_text_only", False):
        try:
            seen = evaluate.part_texts(Path(args.iamondb), Path(args.splits), "train")
        except (evaluate.DataError, FileNotFoundError) as e:
            print(f"data problem: {e}")
            return 2
    if args.limit:  # whole forms/notes for a page recogniser, lines otherwise
        if page:
            keep = {g for g, _ in evaluate.group_items(items)[: args.limit]}
            items = [i for i in items if i.group in keep]
        else:
            items = items[: args.limit]
    if charset is not None:  # characters a CTC model can never output count as errors; say how many
        data = {**data, **alphabet_coverage(charset, [i.text for i in items])}
    meta = evaluate.new_meta(rec, data, args.jobs, args.limit)
    if getattr(rec, "decoder", None) is not None:
        meta["decoder"] = rec.decoder.settings()
    results = evaluate.run_pages(rec, items, jobs=args.jobs) if page else evaluate.run(rec, items, jobs=args.jobs)
    if hasattr(rec, "model_files"):  # after the run: models download on first use
        meta["models"] = rec.model_files()
    label = Path(args.model).stem if getattr(args, "model", None) else args.baseline
    out = Path(args.out) if args.out else Path("results") / (
        f"{label}-{data['set']}-{data.get('part', 'all')}.jsonl")
    evaluate.write_results(out, meta, results)
    print(evaluate.summary(meta, results, str(out)))
    if seen is not None:
        print(evaluate.novel_text_summary(meta, results, seen))
    if getattr(args, "ci", False):
        print(ci_block(meta, results, seen, args.iamondb))
    return 1 if evaluate.all_failed(results) else 0   # v0.30.0: nothing recognised = a failed step, not a score


def alphabet_coverage(charset, texts: list[str], top: int = 8) -> dict:
    """How many reference characters lie outside a model's alphabet (it can never output them)."""
    total = sum(len(t) for t in texts)
    outside = Counter(c for t in texts for c in t if c not in charset.chars)
    n = sum(outside.values())
    share = n / total if total else 0.0
    return {"ref_chars_outside_alphabet": f"{n}/{total} ({share:.2%})",
            "outside_top": "".join(c for c, _ in outside.most_common(top)) or "-"}


def cmd_brush_check(args) -> int:
    """Count and spot-check BRUSH before using it as a held-out test set."""
    skipped: list[tuple[str, str]] = []
    drawings = list(iter_drawings(Path(args.root), skipped))
    print(f"trilium_hwr {__version__} brush-check root={args.root}")
    writers = Counter(d.writer for d in drawings)
    print(f"drawings: {len(drawings)}  writers: {len(writers)}  unreadable files: {len(skipped)}"
          + (f"  (published: 27,649 samples by 170 writers)"))
    for f, why in skipped[:5]:
        print(f"  unreadable {f}: {why}")
    if drawings:
        chars = sum(len(d.text) for d in drawings)
        pts = sum(len(s.points) for d in drawings for s in d.strokes)
        strokes = sum(len(d.strokes) for d in drawings)
        print(f"characters: {chars}  mean chars/line: {chars / len(drawings):.1f}  mean points/line: "
              f"{pts / len(drawings):.0f}  mean strokes/line: {strokes / len(drawings):.1f}")
        ltr = sum(1 for d in drawings if d.strokes[0].bbox()[0] < d.strokes[-1].bbox()[2]) / len(drawings)
        print(f"first stroke left of last stroke: {ltr:.1%} (expect ~100% for left-to-right writing)")
        ys = sorted(min(s.bbox()[1] for s in d.strokes) for d in drawings)
        ye = sorted(max(s.bbox()[3] for s in d.strokes) for d in drawings)
        print(f"ink top/bottom y, medians: {ys[len(ys) // 2]:.0f} / {ye[len(ye) // 2]:.0f} px "
              f"(README: a 120 x 748 px box, y down, baseline at 100)")
        excl = [d.line_id for d in drawings if d.authors_excluded]
        print(f"on the BRUSH authors' own leave-out list (helper.py, no reason given): {len(excl)} of "
              f"{len(AUTHORS_EXCLUDED)} found" + (f": {', '.join(excl)}" if excl else "")
              + "; kept in the full-set score, eval also prints the score without them")
        noted = Counter(n.split(" ")[0] + " " + n.split(" ")[1] for d in drawings for n in d.notes)
        print("label checks: " + (", ".join(f"{k}: {v}" for k, v in noted.most_common()) or
                                  "every label array is N x len(sentence), eos is 0/1"))
        texts = Counter(d.text for d in drawings)
        print(f"distinct sentences: {len(texts)}  most repeated: {texts.most_common(1)[0][1]}x")
        freq = Counter(c for d in drawings for c in d.text)
        print("characters used: " + "".join(sorted(freq)))
        if args.charset:
            from .charset import Charset
            cs = Charset.from_json(Path(args.charset).read_text(encoding="utf-8"))
            cov = alphabet_coverage(cs, [d.text for d in drawings])
            print(f"outside {args.charset}'s alphabet: {cov['ref_chars_outside_alphabet']} of reference "
                  f"characters; most common: {cov['outside_top']}")
    if args.render:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for d in drawings[: args.render]:
            render_strokes(d.strokes, height=96).save(out / f"{d.line_id}.png")
            print(f"rendered {d.line_id}.png  label: {d.text}")
    return 0 if drawings else 1


def cmd_features_check(args) -> int:
    """Feature statistics on real lines: input for the model design (design decision, 2026-12-10)."""
    import statistics as st

    from .charset import Charset
    from .dataset import length_batches, make_examples, padding_share
    try:
        if args.iamondb:
            if not args.splits:
                print("--splits is required with --iamondb (official task lists; no random split)")
                return 2
            items, data = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits), args.part)
        elif getattr(args, "brush", None):
            items, data = evaluate.brush_items(Path(args.brush))
        else:
            items, data = evaluate.native_items(Path(args.native))
    except (evaluate.DataError, FileNotFoundError) as e:
        print(f"data problem: {e}")
        return 2
    if not items:
        print("no lines")
        return 2
    lines = [(i.id, i.text, i.strokes) for i in items]
    charset = Charset.from_texts(t for _, t, _ in lines)
    print(f"trilium_hwr {__version__} features-check  step={args.step} line-heights")
    print("data: " + "  ".join(f"{k}={v}" for k, v in data.items()))
    print(f"lines: {len(lines)}  alphabet: {len(charset.chars)} characters (+ blank)")
    for stride in (1, 2, 4):
        examples, skipped = make_examples(lines, charset, step=args.step, frame_stride=stride)
        if stride == 1:
            pts = [len(e.x) for e in examples]
            per_char = [len(e.x) / max(len(e.text), 1) for e in examples]
            print(f"points per line: median {st.median(pts):.0f}  max {max(pts)}  "
                  f"points per character: median {st.median(per_char):.1f}")
            batches = length_batches(pts, 32)
            print(f"padding in length-grouped batches of 32: {padding_share(examples, batches):.1%}")
        print(f"frame stride {stride}: {len(skipped)} lines too short for CTC")
    if args.augment_preview:
        return _augment_preview(lines, args)
    return 0


def _augment_preview(lines, args) -> int:
    """Draw the first --preview-lines lines (by id) as the model sees them, each followed by
    --augment-preview augmented versions, one PNG per line, so the augmentation ranges can be judged
    by eye before choosing them (design decision, 2026-12-10). Seeded; the ranges come from the flags."""
    import re

    from .augment import preview
    from .features import line_features, reconstruct
    from .ink import Stroke
    from .render import render_page
    cfg = AugmentConfig(slant=args.slant, stretch=args.stretch, rotate=args.rotate, jitter=args.jitter,
                        seed=args.seed)
    out = Path(args.preview_out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"augment preview: {cfg.describe()}  (training defaults: {AugmentConfig().describe()})")
    report = [f"trilium_hwr {__version__} augment preview: {cfg.describe()}",
              "row 1 = the line as the model sees it (resampled, height-normalised); rows 2.. = augmented;",
              "every row is drawn at the same height, so a rotation shows as a tilt, not as a size change"]
    made = 0
    for line_id, text, strokes in sorted(lines, key=lambda l: l[0])[: args.preview_lines]:
        x = line_features(strokes, step=args.step)
        if len(x) < 2:
            continue
        rows = preview(x, cfg, args.augment_preview, seed=args.seed + made)
        drawn = [[Stroke(points=[(px, py, 0.5) for px, py in s], width=1.0) for s in reconstruct(r)] for r, _ in rows]
        name = re.sub(r"[^A-Za-z0-9._-]", "_", line_id) + ".png"
        render_page(drawn, line_height=72, gap=24, pen_px=2).save(out / name)
        report.append(f"{name}  label: {text}")
        for k, (_, p) in enumerate(rows[1:], start=2):
            report.append(f"  row {k}: slant {p['slant']:+.3f}  stretch {p['stretch']:.3f}  rotate {p['rotate']:+.3f} rad")
        print(f"wrote {out / name}  ({len(rows)} rows)  label: {text}")
        made += 1
    (out / "preview.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {out / 'preview.txt'} (each row's slant, stretch and rotation)")
    print(f"to train with these ranges: train ... --augment --aug-slant {cfg.slant} --aug-stretch {cfg.stretch} "
          f"--aug-rotate {cfg.rotate} --aug-jitter {cfg.jitter}")
    if not made:
        print("no line long enough to draw")
        return 2
    return 0


DECODER_FLAGS = ("lexicon", "beam_width", "lm_weight", "word_bonus", "oov_penalty", "prune")


def _decoder(args, charset):
    """v0.38.0: --decoder beam [--lexicon FILE --lm-weight A --word-bonus B ...] -> a BeamDecoder;
    greedy (the default) -> None. Beam flags without --decoder beam are refused, not ignored."""
    given = [f for f in DECODER_FLAGS if getattr(args, f, None) is not None]
    if getattr(args, "decoder", "greedy") != "beam":
        if given:
            raise ValueError("--" + ", --".join(f.replace("_", "-") for f in given) + " need --decoder beam")
        return None
    from .decode import BeamConfig, BeamDecoder, load_lexicon
    lexicon = load_lexicon(args.lexicon) if args.lexicon else None
    if lexicon is None and (args.lm_weight or args.oov_penalty):
        raise ValueError("--lm-weight and --oov-penalty need --lexicon (a word list from make-lexicon)")
    cfg = BeamConfig(beam_width=args.beam_width if args.beam_width is not None else 16,
                     alpha=args.lm_weight or 0.0, beta=args.word_bonus or 0.0,
                     oov_penalty=args.oov_penalty or 0.0, prune=args.prune if args.prune is not None else -10.0)
    return BeamDecoder(charset, lexicon, cfg)


def _recogniser(args):
    """--model PATH (an ONNX CTC model) or --baseline NAME."""
    if getattr(args, "model", None):
        from .onnx_model import OnnxCtcLine
        rec = OnnxCtcLine(args.model)
        rec.decoder = _decoder(args, rec.charset)
        return rec
    if getattr(args, "decoder", "greedy") != "greedy" or any(getattr(args, f, None) is not None for f in DECODER_FLAGS):
        raise ValueError("--decoder and the beam flags need --model (an ONNX CTC model)")
    kwargs = {}
    if args.baseline.startswith("tesseract") and args.tesseract:
        kwargs = {"binary": args.tesseract}
    elif args.baseline == "xournalpp-htr":
        kwargs = {"line_pt": args.xhtr_line_pt, "exact": args.xhtr_exact}
        if args.xhtr_pipeline:
            kwargs["pipeline"] = args.xhtr_pipeline
    elif args.baseline == "vlm-line":
        kwargs = {"model": args.vlm_model, "url": args.vlm_url, "height": args.vlm_height}
    return get_baseline(args.baseline, **kwargs)


def _add_baseline_flags(p) -> None:
    from .baselines import VLM_MODEL, VLM_URL, XHTR_LINE_PT
    p.add_argument("--tesseract", help="path to the tesseract binary")
    p.add_argument("--xhtr-line-pt", type=float, default=XHTR_LINE_PT,
                   help=f"xournalpp-htr: scale each line to this height in points (default {XHTR_LINE_PT:g})")
    p.add_argument("--xhtr-exact", action="store_true",
                   help="xournalpp-htr: run their own compute_predictions per line (slow; same models)")
    p.add_argument("--xhtr-pipeline", help="xournalpp-htr: another of their pipelines (default: online detector + "
                                           "SimpleHTR-OnDB + beam search with word list)")
    p.add_argument("--vlm-model", default=VLM_MODEL, help=f"vlm-line: an Ollama vision model (default {VLM_MODEL})")
    p.add_argument("--vlm-url", default=VLM_URL, help=f"vlm-line: the Ollama server (default {VLM_URL})")
    p.add_argument("--vlm-height", type=int, default=96, help="vlm-line: draw each line this many px tall (default 96)")


def cmd_recognise(args) -> int:
    """Each handwriting note -> the text that would be stored as its OCR text."""
    from .ink import InkFormatError
    from .recognise import GROUPINGS, format_note, recognise_note
    try:
        rec = _recogniser(args)
        notes = iter_handwriting_notes(args.path)
    except (RecogniserUnavailable, FileNotFoundError, ValueError, KeyError) as e:
        print(str(e))
        return 2
    print(f"trilium_hwr {__version__} recognise {args.path}: {len(notes)} handwriting note(s)")
    print(f"recogniser: {rec.describe()}")
    bad = 0
    for note in notes:
        try:
            print(format_note(recognise_note(note.content, rec, title=note.title, group=GROUPINGS[args.grouping])))
        except InkFormatError as e:
            bad += 1
            print(f"== {note.title}: not a readable handwriting note ({e})")
    if hasattr(rec, "model_files"):
        from .baselines import format_model_files
        for line in format_model_files(rec.model_files()):
            print(line)
    return 0 if bad == 0 else 1


def cmd_bench(args) -> int:
    """Size and CPU latency of an ONNX recogniser (optionally also its int8 version)."""
    from .onnx_model import bench, format_bench, quantise_int8
    lengths = tuple(int(x) for x in args.lengths.split(","))
    try:
        result = bench(Path(args.model), lengths, runs=args.runs, threads=args.threads)
        quantised = None
        if args.int8:
            q = Path(args.model).with_name(Path(args.model).stem + ".int8.onnx")
            quantise_int8(Path(args.model), q)
            quantised = bench(q, lengths, runs=args.runs, threads=args.threads)
    except (RecogniserUnavailable, FileNotFoundError) as e:
        print(str(e))
        return 2
    print(f"trilium_hwr {__version__} bench")
    print(format_bench(result, quantised))
    return 0


AUG_FLAGS = ("slant", "stretch", "rotate", "jitter")


def _train_augment(args) -> tuple[AugmentConfig | None, str | None]:
    """--augment plus optional --aug-slant/--aug-stretch/--aug-rotate/--aug-jitter -> the
    AugmentConfig training uses (None = off), or a reason to refuse. A range flag without --augment
    is refused rather than ignored, so a run never silently trains without the ranges asked for."""
    given = {k: getattr(args, f"aug_{k}") for k in AUG_FLAGS if getattr(args, f"aug_{k}") is not None}
    if not args.augment:
        if given:
            flags = ", ".join(f"--aug-{k}" for k in given)
            return None, f"use {flags} together with --augment (augmentation is off without it)"
        return None, None
    for k, v in given.items():
        if v < 0:
            return None, f"--aug-{k} must be 0 or more (it is a +/- range), got {v}"
    if given.get("stretch", 0.0) >= 1:
        return None, f"--aug-stretch must be below 1 (the sideways scale is 1 +/- stretch), got {given['stretch']}"
    return AugmentConfig(seed=args.seed, **given), None


def cmd_train(args) -> int:
    """Train a model (built by --model-module) on IAM-OnDB's train part, pick the best epoch on
    val1, export ONNX. Runs where the data is (the author's Mac)."""
    from .charset import Charset
    from .dataset import make_examples
    from .train import TrainConfig, _torch, export_onnx, fit, load_factory, load_warm_start
    augment, problem = _train_augment(args)
    if problem:
        print(f"cannot start: {problem}")
        return 2
    try:
        factory = load_factory(args.model_module)
        train_items, data = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits), "train")
        val_items, _ = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits), args.val_part)
    except (ValueError, ImportError, AttributeError, evaluate.DataError, FileNotFoundError) as e:
        print(f"cannot start: {e}")
        return 2
    if not train_items or not val_items:
        print(f"no labelled lines in the train part ({len(train_items)}) or the {args.val_part} part ({len(val_items)}): "
              "no usable lines to train or validate on")
        return 2
    charset = Charset.from_texts(i.text for i in train_items)
    _torch().manual_seed(args.seed)  # v0.27.0: --seed also fixes the initial weights (they were unseeded before)
    model = factory(charset.num_classes, 3)
    stride = getattr(model, "frame_stride", 1)
    train, skipped_t = make_examples([(i.id, i.text, i.strokes) for i in train_items], charset, frame_stride=stride)
    val, skipped_v = make_examples([(i.id, i.text, i.strokes) for i in val_items], charset, frame_stride=stride)
    print(f"trilium_hwr {__version__} train  model={args.model_module}  frame stride {stride}  "
          f"parameters {sum(p.numel() for p in model.parameters()):,}")
    print(f"train lines: {len(train)} (skipped {len(skipped_t)})  {args.val_part} lines: {len(val)} "
          f"(skipped {len(skipped_v)})  alphabet: {len(charset.chars)} + blank")
    if not train or not val:
        print("no usable lines to train or validate on (see the skipped counts above)")
        return 2
    if args.init:
        try:
            ws = load_warm_start(model, Path(args.init), charset)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            print(f"cannot start: --init {args.init}: {e}")
            return 2
        print(f"init from {args.init}: {ws.copied} tensors copied, {ws.remapped} output tensors remapped by character; "
              f"{ws.carried_chars} of {len(charset.chars)} characters known to the checkpoint"
              + (f", new: {ws.new_chars!r}" if ws.new_chars else ""))
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                      seed=args.seed, device=args.device, augment=augment)
    try:
        history = fit(model, train, val, charset, Path(args.out), cfg,
                      meta={"model_module": args.model_module, "init": args.init, "version": __version__},
                      resume=args.resume)
    except ValueError as e:
        if not str(e).startswith("cannot resume"):
            raise
        print(e)
        return 2
    best = min(history, key=lambda h: h.val_cer if h.val_cer is not None else h.val_loss)
    path = export_onnx(model, charset, Path(args.out) / "model.onnx")
    print(f"best epoch {best.epoch} of {len(history)} by {best.selected_by}: val loss {best.val_loss:.4f}"
          + (f"  val CER {best.val_cer:.4f}" if best.val_cer is not None else ""))
    print(f"exported {path} ({path.stat().st_size / 1e6:.2f} MB); next: python -m trilium_hwr eval --model {path} ...")
    return 0


def cmd_synth(args) -> int:
    """Synthetic font-stroke set shaped like IAM-OnDB (+ a Trilium export zip of whole notes)."""
    from .synthetic import FONTS, make_lines, synth_meta, write_notes_zip, write_set
    fonts = tuple(f.strip() for f in args.fonts.split(",")) if args.fonts else FONTS
    out = Path(args.out)
    try:
        lines, styles = make_lines(args.writers, args.lines_per_writer, seed=args.seed, fonts=fonts)
    except (ValueError, ImportError) as e:
        print(f"cannot start: {e}")
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty: choose a new folder (a set is never mixed with an older one)")
        return 2
    forms = write_set(out, lines, synth_meta(__version__, args.writers, args.lines_per_writer, args.seed, fonts, styles))
    notes = write_notes_zip(out / "trilium-notes.zip", lines, args.notes) if args.notes else 0
    print(f"trilium_hwr {__version__} synth -> {out}  SYNTHETIC: Hershey font strokes, not handwriting; never a result")
    by_font = Counter(s.font for s in styles.values())
    print(f"writers: {args.writers} (" + ", ".join(f"{f}={n}" for f, n in sorted(by_font.items())) + f")  seed {args.seed}")
    print(f"lines: {len(lines)}  characters: {sum(len(l.text) for l in lines)}  "
          f"alphabet: {len({c for l in lines for c in l.text})}  "
          f"points/line: median {sorted(sum(len(s) for s in l.strokes) for l in lines)[len(lines) // 2]}")
    parts = Counter(l.part for l in lines)
    writers = {p: len({l.writer for l in lines if l.part == p}) for p in parts}
    print("split by writer: " + "  ".join(f"{p}={writers.get(p, 0)} writers/{parts.get(p, 0)} lines/{forms[p]} forms"
                                         for p in ("train", "val1", "test")))
    if notes:
        print(f"notes: {out / 'trilium-notes.zip'} ({notes} whole notes for `recognise`)")
    print(f"use it like IAM-OnDB: --iamondb {out} --splits {out}")
    return 0


def cmd_doctor(args) -> int:
    """Check this computer before the first real run: packages, Tesseract, xournalpp_htr and its
    models, the data folders. Reads only; nothing is downloaded or written."""
    from .doctor import report, run
    checks, code = run(args.iamondb, args.splits, args.native, init=args.init, model_module=args.model_module,
                       brush=args.brush)
    print(report(checks, args.iamondb, args.native, init=args.init, brush=args.brush))
    return code


def cmd_js_fixture(args) -> int:
    """Write fixtures for js/ort-check.mjs: the model (and its int8 copy with --int8), line inputs,
    and the scores Python's onnxruntime gives for them."""
    from .jscheck import item_inputs, random_inputs, write_fixtures
    from .onnx_model import quantise_int8
    model = Path(args.model)
    if not model.exists():
        print(f"{model} not found")
        return 2
    try:
        if args.iamondb:
            items, _ = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits or args.iamondb), args.part)
            inputs = item_inputs(items, args.limit)
            source = f"{args.part} part of {args.iamondb} (first {len(inputs)} usable lines)"
            if not inputs:
                print(f"no usable lines in the {args.part} part of {args.iamondb}")
                return 2
        else:
            inputs = random_inputs()
            source = "random feature rows (seed 0), lengths " + ",".join(str(len(x)) for _, x in inputs)
        models = [model]
        if args.int8:
            q = Path(args.out) / (model.stem + ".int8.onnx")
            Path(args.out).mkdir(parents=True, exist_ok=True)
            models.append(quantise_int8(model, q))
        decoder = None
        if getattr(args, "decoder", "greedy") == "beam" or any(getattr(args, f, None) is not None for f in DECODER_FLAGS):
            from .charset import Charset
            from .onnx_model import charset_path
            decoder = _decoder(args, Charset.from_json(charset_path(model).read_text(encoding="utf-8")))
        written = write_fixtures(models, inputs, source, Path(args.out))
        if decoder is not None:   # v0.41.0: the decoder fixture uses the last model's scores (the int8 copy with --int8)
            from .jscheck import fixture_scores, read_fixture, write_decoder_fixture
            written.append(write_decoder_fixture(fixture_scores(read_fixture(written[-1])), decoder, Path(args.out),
                                                 models[-1].name, source))
        if args.notes:            # v0.43.0: the whole recogniser, note JSON -> text, with the last model
            from .jscheck import form_pages, write_note_fixtures
            from .onnx_model import OnnxCtcLine
            line_items, forms, note_source = _note_fixture_sources(args)
            rec = OnnxCtcLine(Path(args.out) / models[-1].name, decoder=decoder)
            written.extend(write_note_fixtures(rec, line_items, form_pages(forms), Path(args.out), note_source))
    except (RecogniserUnavailable, evaluate.DataError, FileNotFoundError, ValueError) as e:
        print(f"cannot write fixtures: {e}")
        return 2
    print(f"trilium_hwr {__version__} js-fixture: {len(inputs)} inputs ({source})")
    for w in written:
        print(f"  {w}")
    print(f"next: cd js && npm ci && node ort-check.mjs {Path(args.out).resolve()}")
    if decoder is not None:
        print(f"      node decode-check.mjs {Path(args.out).resolve()}   (decoder: {decoder.describe()}, scores of {models[-1].name})")
    if args.notes:
        how = decoder.describe() if decoder is not None else "greedy decoding"
        print(f"      node e2e-check.mjs {Path(args.out).resolve()} [--web]    (lines: strokes -> text, {models[-1].name}, {how})")
        print(f"      node note-check.mjs {Path(args.out).resolve()} [--web]   (whole notes: note JSON -> lines -> text)")
    return 0


def _note_fixture_sources(args):
    """js-fixture --notes: the lines for e2e-check (the first --limit lines, 0 = all) and the forms
    whose pages become notes for note-check (every form of the part), from --iamondb, or else from
    synthetic font ink (4 writers x 10 lines; a parity check only, never a result)."""
    if args.iamondb:
        items, _ = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits or args.iamondb), args.part)
        items = [it for it in items if it.strokes]
        source = f"{args.part} part of {args.iamondb}"
    else:
        from .ink import Stroke
        from .synthetic import make_lines
        synth, _ = make_lines(4, 10, seed=0)
        items = [evaluate.Item(id=l.line_id, group=l.form_id, text=l.text,
                               strokes=[Stroke(points=[(x, y, 0.5) for x, y in s], width=1.0) for s in l.strokes])
                 for l in synth]
        source = "synthetic font ink (4 writers x 10 lines, seed 0): a parity check, not handwriting"
    if not items:
        raise ValueError(f"no lines with ink in {source}")
    forms: dict[str, list] = {}
    for it in sorted(items, key=lambda it: it.id):
        forms.setdefault(it.group, []).append([[tuple(p) for p in s.points] for s in it.strokes])
    line_items = items if args.limit == 0 else items[:args.limit]
    return line_items, sorted(forms.items()), source


def cmd_rescore(args) -> int:
    meta, results = evaluate.read_results(Path(args.results))
    seen = None
    if args.novel_text_only:
        if not args.iamondb:
            print("--novel-text-only needs --iamondb: the IAM-OnDB-shaped folder the run was scored on "
                  "(its train part's texts are the ones left out)")
            return 2
        try:
            seen = evaluate.part_texts(Path(args.iamondb), Path(args.splits or args.iamondb), "train")
        except (evaluate.DataError, FileNotFoundError) as e:
            print(f"data problem: {e}")
            return 2
    print(evaluate.summary(meta, results, args.results))
    if seen is not None:
        print(evaluate.novel_text_summary(meta, results, seen))
    if args.ci:
        print(ci_block(meta, results, seen, args.iamondb))
    return 0


def ci_block(meta, results, seen, folder) -> str:
    """v0.34.0: 95% intervals, printed after the summary (and the unseen-text block), never instead."""
    if evaluate.all_failed(results):
        return "interval: NOT SCORED (every line failed before recognition)"
    if not evaluate.scorer_ready():
        return "interval: NOT SCORED - trilium_hwr/score.py is unavailable"
    unit = intervals.cluster_unit(folder)
    lines = intervals.ci_lines(results, unit, "all " + ("pages" if meta.get("unit") == "page" else "lines"))
    if seen is not None and meta.get("unit", "line") == "line":
        lines += intervals.ci_lines(evaluate.novel_text_subset(results, seen), unit, "unseen writers AND unseen text")
    if unit != "writer":
        lines.append("  (resampled by form/note: give --iamondb with a brush-as-iamondb folder, or a graves-as-iamondb --deepwriting one, to resample by writer)")
    return "\n".join(lines)


def cmd_compare(args) -> int:
    """v0.34.0: two saved runs of the same lines, A minus B with a paired 95% interval (same writers drawn)."""
    a_meta, a = evaluate.read_results(Path(args.a))
    b_meta, b = evaluate.read_results(Path(args.b))
    for name, meta, rows in (("A", a_meta, a), ("B", b_meta, b)):
        if meta.get("unit", "line") != "line":
            print(f"{name} is a page run: compare needs two line runs (one hypothesis per line)")
            return 2
        if evaluate.all_failed(rows):
            print(f"{name}: every line failed before recognition; nothing to compare")
            return 2
    if not evaluate.scorer_ready():
        print("NOT SCORED - trilium_hwr/score.py is unavailable")
        return 2
    seen = None
    if args.novel_text_only:
        if not args.iamondb:
            print("--novel-text-only needs --iamondb: the IAM-OnDB-shaped folder both runs were scored on")
            return 2
        try:
            seen = evaluate.part_texts(Path(args.iamondb), Path(args.splits or args.iamondb), "train")
        except (evaluate.DataError, FileNotFoundError) as e:
            print(f"data problem: {e}")
            return 2
    unit = intervals.cluster_unit(args.iamondb)
    print(f"trilium_hwr {__version__} compare  A={args.a}  B={args.b}")
    try:
        lines = intervals.compare_lines(a_meta, a, b_meta, b, unit)
        if seen is not None:
            lines += intervals.compare_lines(a_meta, evaluate.novel_text_subset(a, seen), b_meta,
                                             evaluate.novel_text_subset(b, seen), unit,
                                             "unseen writers AND unseen text")
    except ValueError as e:
        print(f"can't compare: {e}")
        return 2
    print("\n".join(lines))
    if unit != "writer":
        print("  (resampled by form/note: give --iamondb with a brush-as-iamondb folder, or a graves-as-iamondb --deepwriting one, to resample by writer)")
    return 0


def cmd_pages(args) -> int:
    """v0.44.0: the page test (trilium_hwr/pages.py), one command: each form of a part as one page, at each
    line spacing and late-stroke share, read with each line grouping; page CER, hit-rate, pages split right."""
    from .pages import format_report, report_json, run_page_test
    try:
        pitches = [float(v) for v in args.pitch.split(",")]
        lates = [float(v) for v in args.late.split(",")]
        groupings = [g.strip() for g in args.grouping.split(",")]
    except ValueError:
        print("--pitch and --late take comma-separated numbers, e.g. --pitch 1.0,1.25,1.5 --late 0,0.02")
        return 2
    if any(p <= 0 for p in pitches) or any(not 0 <= l < 1 for l in lates):
        print("--pitch values must be above 0 and --late values in [0, 1)")
        return 2
    try:
        rec = _recogniser(args)
        items, data = evaluate.iamondb_items(Path(args.iamondb), Path(args.splits or args.iamondb), args.part)
    except (RecogniserUnavailable, evaluate.DataError, FileNotFoundError, ValueError) as e:
        print(str(e))
        return 2
    if getattr(rec, "unit", "line") == "page":
        print("pages needs a line recogniser (--model, tesseract-line or xournalpp-htr): it compares line groupings")
        return 2
    if args.limit:
        keep = {g for g, _ in evaluate.group_items(items)[: args.limit]}
        items = [i for i in items if i.group in keep]
    if not items:
        print("no lines to build pages from")
        return 2
    unit = intervals.cluster_unit(args.iamondb)
    unit = "writer" if unit == "writer" else "form"
    print(f"trilium_hwr {__version__} pages: {args.part} part of {args.iamondb}, {rec.describe()}")
    try:
        report = run_page_test(rec, items, pitches, lates, groupings)
    except ValueError as e:
        print(str(e))
        return 2
    print(f"{report['pages']} pages / {report['lines']} lines (one page per form; built pages: left-aligned, "
          f"one line every pitch x median line height; late = share of strokes moved to the end of the writing order)")
    print("\n".join(format_report(report, groupings, ci=args.ci, unit=unit)))
    if args.out:
        import json
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = evaluate.new_meta(rec, data, 1, args.limit)
        if getattr(rec, "decoder", None) is not None:
            meta["decoder"] = rec.decoder.settings()
        out.write_text(json.dumps({"meta": meta, **report_json(report)}, indent=1), encoding="utf-8")
        print(f"saved: {out}")
    return 0


def cmd_native(args) -> int:
    """v0.45.0: the Trilium-native set end to end. Each hwr-set-0N note is read whole, as Trilium would read it
    (line grouping, then the recogniser), and scored against its block's rows; nothing has to pair line by line."""
    from .ink import InkFormatError
    from .native import format_native, native_json, run_native
    groupings = [g.strip() for g in args.grouping.split(",") if g.strip()]
    try:
        rec = _recogniser(args)
        notes = iter_handwriting_notes(args.export)
    except (RecogniserUnavailable, FileNotFoundError, ValueError, KeyError) as e:
        print(str(e))
        return 2
    try:
        report = run_native(rec, notes, groupings)
    except (ValueError, InkFormatError) as e:
        print(str(e))
        return 2
    print(f"trilium_hwr {__version__} native {args.export}: {len(report['scored'])} set note(s) scored, "
          f"{rec.describe()}")
    if not report["scored"]:
        print("no hwr-set-0N notes to score (docs/native-set.md says how to write and export them)")
        for title, why in report["skipped"]:
            print(f"not scored: {title!r}: {why}")
        return 2
    print("\n".join(format_native(report, groupings, show_text=args.show_text)))
    if args.out:
        import json
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = evaluate.new_meta(rec, {"set": "trilium-native", "export": str(args.export)}, 1, None)
        if getattr(rec, "decoder", None) is not None:
            meta["decoder"] = rec.decoder.settings()
        out.write_text(json.dumps({"meta": meta, **native_json(report)}, indent=1), encoding="utf-8")
        print(f"saved: {out}")
    if hasattr(rec, "model_files"):
        from .baselines import format_model_files
        for line in format_model_files(rec.model_files()):
            print(line)
    return 0


AUG_DEFAULTS = AugmentConfig()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m trilium_hwr")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("iamondb-check", help="count and spot-check IAM-OnDB lines")
    a.add_argument("--root", required=True)
    a.add_argument("--splits", help="folder holding the official task lists")
    a.add_argument("--writers", help="folder of original-xml-part (form -> writer) to check the lists are "
                                     "writer-independent; needs --splits")
    a.add_argument("--render", type=int, default=0, help="save this many lines as PNGs")
    a.add_argument("--out", default="renders")
    a.set_defaults(func=cmd_iamondb_check)
    n = sub.add_parser("native-check", help="pair the Trilium-native notes with their sentences")
    n.add_argument("export", help="Trilium export .zip (or one note's .json)")
    n.set_defaults(func=cmd_native_check)
    bc = sub.add_parser("brush-check", help="count and spot-check BRUSH (held-out test set; never trained on)")
    bc.add_argument("--root", required=True, help="the unzipped BRUSH download (BRUSH/<writer>/<drawing> files)")
    bc.add_argument("--charset", help="a model's .charset.json: how many reference characters it cannot output")
    bc.add_argument("--render", type=int, default=0, help="save this many lines as PNGs")
    bc.add_argument("--out", default="renders")
    bc.set_defaults(func=cmd_brush_check)
    e = sub.add_parser("eval", help="run a recogniser over a test set and print the summary")
    src = e.add_mutually_exclusive_group(required=True)
    src.add_argument("--iamondb", help="IAM-OnDB root (lineStrokes-all/, ascii-all/)")
    src.add_argument("--native", help="Trilium export .zip holding the hwr-set-0N notes")
    src.add_argument("--brush", help="the unzipped BRUSH download: a held-out test set (other writers, stylus tablet)")
    e.add_argument("--splits", help="folder holding IAM-OnDB's task lists")
    e.add_argument("--part", default="test", help="which listed part (default: test)")
    e.add_argument("--baseline", default="tesseract-line",
                   help="tesseract-line (default; one line at a time), tesseract-page (whole form/note) or "
                        "xournalpp-htr (Xournal++'s handwriting recognition; in its own environment, see requirements-xhtr.txt) "
                        "or vlm-line (a vision-language model in a local Ollama server)")
    e.add_argument("--model", help="an ONNX CTC model instead of a baseline (its .charset.json beside it)")
    _add_baseline_flags(e)
    e.add_argument("--decoder", choices=("greedy", "beam"), default="greedy",
                   help="with --model: greedy (default) or CTC prefix beam search (v0.38.0)")
    e.add_argument("--lexicon", help="with --decoder beam: word list from make-lexicon")
    e.add_argument("--beam-width", type=int, help="with --decoder beam: beams kept per frame (default 16)")
    e.add_argument("--lm-weight", type=float, help="with --lexicon: weight of the word-list log-probability (from decode-tune)")
    e.add_argument("--word-bonus", type=float, help="with --decoder beam: bonus per word (from decode-tune)")
    e.add_argument("--oov-penalty", type=float, help="with --lexicon: extra cost of a word not in the list (from decode-tune)")
    e.add_argument("--prune", type=float, help="with --decoder beam: per-frame log-probability floor (default -10)")
    e.add_argument("--jobs", type=int, default=4)
    e.add_argument("--limit", type=int, help="only the first N lines by id (smoke runs)")
    e.add_argument("--out", help="where to save hypotheses (.jsonl)")
    e.add_argument("--novel-text-only", action="store_true",
                   help="also print the score on only the lines whose exact text is in no train line "
                        "(\"unseen writers AND unseen text\"; needs --iamondb; every line is still run and saved)")
    e.add_argument("--ci", action="store_true",
                   help="also print 95%% bootstrap intervals (resampling writers on a brush-as-iamondb folder, "
                        "else forms/notes; 2000 draws, fixed seed)")
    e.set_defaults(func=cmd_eval)
    fc = sub.add_parser("features-check", help="stroke-feature statistics on real lines (model design input)")
    fsrc = fc.add_mutually_exclusive_group(required=True)
    fsrc.add_argument("--iamondb", help="IAM-OnDB root (lineStrokes-all/, ascii-all/)")
    fsrc.add_argument("--native", help="Trilium export .zip holding the hwr-set-0N notes")
    fsrc.add_argument("--brush", help="the unzipped BRUSH download (statistics only; never used for training)")
    fc.add_argument("--splits", help="folder holding IAM-OnDB's task lists")
    fc.add_argument("--part", default="train", help="which listed part (default: train)")
    fc.add_argument("--step", type=float, default=0.05, help="resampling step in line-heights")
    fc.add_argument("--augment-preview", type=int, default=0, metavar="N",
                    help="also draw N augmented versions of a few lines to PNGs (to judge the ranges by eye)")
    fc.add_argument("--preview-lines", type=int, default=3, help="how many lines to draw (first by id; default 3)")
    fc.add_argument("--preview-out", default="augment-preview", help="folder for the PNGs (default: augment-preview)")
    fc.add_argument("--seed", type=int, default=0, help="preview seed (same seed, same pictures)")
    fc.add_argument("--slant", type=float, default=AUG_DEFAULTS.slant, help="preview slant range (+/-)")
    fc.add_argument("--stretch", type=float, default=AUG_DEFAULTS.stretch, help="preview stretch range (+/-)")
    fc.add_argument("--rotate", type=float, default=AUG_DEFAULTS.rotate, help="preview rotation range (+/- rad)")
    fc.add_argument("--jitter", type=float, default=AUG_DEFAULTS.jitter, help="preview per-point jitter (s.d.)")
    fc.set_defaults(func=cmd_features_check)
    rc = sub.add_parser("recognise", help="print the text each handwriting note would get")
    rc.add_argument("path", help="Trilium export .zip or one note's .json")
    rc.add_argument("--baseline", default="tesseract-line",
                    help="tesseract-line (default), tesseract-page (whole note at once) or xournalpp-htr")
    rc.add_argument("--model", help="an ONNX CTC model instead of a baseline")
    rc.add_argument("--grouping", choices=("robust", "order", "geometric"), default="robust",
                    help="how strokes are split into lines: robust (default: writing order, checked against "
                         "geometry, late corrections put back), order (writing order only) or geometric "
                         "(height only, for ink whose stroke order means nothing or lists of very short lines)")
    _add_baseline_flags(rc)
    rc.set_defaults(func=cmd_recognise)
    pg = sub.add_parser("pages", help="the page test: each form as one page, line groupings x spacing x late strokes")
    pg.add_argument("--iamondb", required=True, help="an IAM-OnDB-shaped folder (e.g. a graves-as-iamondb --deepwriting one)")
    pg.add_argument("--splits", help="its task lists (default: the --iamondb folder)")
    pg.add_argument("--part", default="test", help="which listed part (default: test)")
    pg.add_argument("--baseline", default="tesseract-line", help="a line baseline instead of --model")
    pg.add_argument("--model", help="an ONNX CTC model (its .charset.json beside it)")
    _add_baseline_flags(pg)
    pg.add_argument("--decoder", choices=("greedy", "beam"), default="greedy", help="with --model: greedy (default) or beam")
    pg.add_argument("--lexicon", help="with --decoder beam: word list from make-lexicon")
    pg.add_argument("--beam-width", type=int, help="with --decoder beam: beams kept per frame (default 16)")
    pg.add_argument("--lm-weight", type=float, help="with --lexicon: weight of the word-list log-probability")
    pg.add_argument("--word-bonus", type=float, help="with --decoder beam: bonus per word")
    pg.add_argument("--oov-penalty", type=float, help="with --lexicon: extra cost of a word not in the list")
    pg.add_argument("--prune", type=float, help="with --decoder beam: per-frame log-probability floor (default -10)")
    pg.add_argument("--pitch", default="1.0,1.25,1.5", help="line spacings in median line heights (default 1.0,1.25,1.5)")
    pg.add_argument("--late", default="0,0.02,0.05",
                    help="shares of strokes moved to the end of the writing order (default 0,0.02,0.05)")
    pg.add_argument("--grouping", default="robust,order,geometric",
                    help="groupings to compare (default robust,order,geometric; with --ci the first is compared with the rest)")
    pg.add_argument("--limit", type=int, help="only the first N forms (smoke runs)")
    pg.add_argument("--ci", action="store_true",
                    help="also print the first grouping minus each other one, page CER, with a paired 95%% interval")
    pg.add_argument("--out", help="save per-page counts (.json)")
    pg.set_defaults(func=cmd_pages)
    nv = sub.add_parser("native", help="the Trilium-native set, each note read whole: CER, hit-rate, lines found")
    nv.add_argument("export", help="Trilium export .zip holding the hwr-set-0N notes (docs/native-set.md)")
    nv.add_argument("--baseline", default="tesseract-line",
                    help="tesseract-line (default), tesseract-page (whole note at once) or xournalpp-htr")
    nv.add_argument("--model", help="an ONNX CTC model instead of a baseline (its .charset.json beside it)")
    _add_baseline_flags(nv)
    nv.add_argument("--decoder", choices=("greedy", "beam"), default="greedy", help="with --model: greedy (default) or beam")
    nv.add_argument("--lexicon", help="with --decoder beam: word list from make-lexicon")
    nv.add_argument("--beam-width", type=int, help="with --decoder beam: beams kept per frame (default 16)")
    nv.add_argument("--lm-weight", type=float, help="with --lexicon: weight of the word-list log-probability")
    nv.add_argument("--word-bonus", type=float, help="with --decoder beam: bonus per word")
    nv.add_argument("--oov-penalty", type=float, help="with --lexicon: extra cost of a word not in the list")
    nv.add_argument("--prune", type=float, help="with --decoder beam: per-frame log-probability floor (default -10)")
    nv.add_argument("--grouping", default="robust",
                    help="line grouping(s), comma-separated: robust (default), order, geometric; "
                         "e.g. robust,geometric to compare them on list notes")
    nv.add_argument("--show-text", action="store_true", help="also print each note's recognised text")
    nv.add_argument("--out", help="save each note's text and counts (.json)")
    nv.set_defaults(func=cmd_native)
    b = sub.add_parser("bench", help="size and CPU latency of an ONNX recogniser")
    b.add_argument("model")
    b.add_argument("--lengths", default="100,400,1000", help="sequence lengths in points (comma-separated)")
    b.add_argument("--runs", type=int, default=20)
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--int8", action="store_true", help="also quantise to int8 and bench that")
    b.set_defaults(func=cmd_bench)
    t = sub.add_parser("train", help="train a CTC model on IAM-OnDB (needs requirements-train.txt)")
    t.add_argument("--iamondb", required=True, help="IAM-OnDB root (lineStrokes-all/, ascii-all/)")
    t.add_argument("--splits", required=True, help="folder holding IAM-OnDB's task lists")
    t.add_argument("--model-module", default="trilium_hwr.model:build",
                   help="factory 'package.module:build' -> torch module (default: trilium_hwr.model:build, "
                        "the BiLSTM-CTC recogniser; trilium_hwr.model:build_small for quick CPU checks)")
    t.add_argument("--init", help="start from an earlier train run's --out folder (best.pt + model.charset.json), "
                                  "e.g. synthetic pre-training; same architecture, output rows matched by character")
    t.add_argument("--val-part", default="val1", help="listed part used to pick the best epoch (default: val1)")
    t.add_argument("--out", default="models/run")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-3, help="Adam learning rate (default 3e-3; gradients clipped at 5.0)")
    t.add_argument("--patience", type=int, default=10,
                   help="epochs without a better val1 CER before stopping (default 10; CTC can sit on a plateau for several)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cpu", help="cpu, mps (Apple silicon) or cuda")
    t.add_argument("--resume", action="store_true",
                   help="continue a stopped run from --out/last.pt (saved after every epoch); refused if that run "
                        "had other data or settings; without last.pt it starts from epoch 1")
    t.add_argument("--augment", action="store_true",
                   help="augment training lines (random slant, stretch, small rotation; trilium_hwr/augment.py); off by default")
    t.add_argument("--aug-slant", type=float, help=f"with --augment: slant range (+/-; default {AUG_DEFAULTS.slant})")
    t.add_argument("--aug-stretch", type=float,
                   help=f"with --augment: sideways stretch range (+/-, below 1; default {AUG_DEFAULTS.stretch})")
    t.add_argument("--aug-rotate", type=float, help=f"with --augment: rotation range (+/- rad; default {AUG_DEFAULTS.rotate})")
    t.add_argument("--aug-jitter", type=float, help=f"with --augment: per-point jitter (s.d.; default {AUG_DEFAULTS.jitter})")
    t.set_defaults(func=cmd_train)
    sy = sub.add_parser("synth", help="synthetic font-stroke set shaped like IAM-OnDB (pipeline proof; not handwriting)")
    sy.add_argument("--out", required=True, help="new, empty folder")
    sy.add_argument("--writers", type=int, default=40, help="synthetic writers, 1..100 (one font + style each)")
    sy.add_argument("--lines-per-writer", type=int, default=50)
    sy.add_argument("--seed", type=int, default=0)
    sy.add_argument("--fonts", help="comma-separated Hershey fonts (default: futural,rowmans,scripts,cursive)")
    sy.add_argument("--notes", type=int, default=5, help="also write this many forms as Trilium notes (0 = none)")
    sy.set_defaults(func=cmd_synth)
    d = sub.add_parser("doctor", help="check this computer before the first real run (reads only, no network)")
    d.add_argument("--iamondb", help="IAM-OnDB folder to check (lineStrokes-all/, ascii-all/)")
    d.add_argument("--splits", help="folder holding IAM-OnDB's task lists (default: the --iamondb folder)")
    d.add_argument("--native", help="Trilium export .zip holding the hwr-set-0N notes")
    d.add_argument("--brush", help="the unzipped BRUSH download (held-out test set) to check")
    d.add_argument("--init", help="a finished train run's --out folder you mean to pass to train --init "
                                  "(checks best.pt + model.charset.json, and that the checkpoint fits the model)")
    d.add_argument("--model-module", default=None,
                   help="with --init: the factory you will train with (default: the one the run recorded, "
                        "else trilium_hwr.model:build)")
    d.set_defaults(func=cmd_doctor)
    j = sub.add_parser("js-fixture", help="fixtures for js/ort-check.mjs: same scores in onnxruntime-node and -web?")
    j.add_argument("model", help="an exported ONNX recogniser (its .charset.json beside it)")
    j.add_argument("--out", default="js-check", help="folder for the model copies and fixtures")
    j.add_argument("--int8", action="store_true", help="also quantise to int8 (as bench --int8) and check that copy")
    j.add_argument("--iamondb", help="take real line inputs from this IAM-OnDB-shaped folder (default: random rows)")
    j.add_argument("--splits", help="its task lists (default: the --iamondb folder)")
    j.add_argument("--part", default="test")
    j.add_argument("--limit", type=int, default=20, help="lines to take (default 20; 0 = every line)")
    j.add_argument("--notes", action="store_true",
                   help="also write lines + notes fixtures for js/e2e-check.mjs and js/note-check.mjs (v0.43.0): "
                        "the whole recogniser in JavaScript, note JSON -> text, with the last model and the decoder")
    j.add_argument("--decoder", choices=("greedy", "beam"), default="greedy",
                   help="beam: also write a decoder fixture for js/decode-check.mjs (v0.41.0), with the flags below")
    j.add_argument("--lexicon", help="with --decoder beam: word list from make-lexicon")
    j.add_argument("--beam-width", type=int, help="with --decoder beam: beams kept per frame (default 16)")
    j.add_argument("--lm-weight", type=float, help="with --lexicon: weight of the word-list log-probability")
    j.add_argument("--word-bonus", type=float, help="with --decoder beam: bonus per word")
    j.add_argument("--oov-penalty", type=float, help="with --lexicon: extra cost of a word not in the list")
    j.add_argument("--prune", type=float, help="with --decoder beam: per-frame log-probability floor (default -10)")
    j.set_defaults(func=cmd_js_fixture)
    r = sub.add_parser("rescore", help="print the summary of a saved run again (re-scored)")
    r.add_argument("results")
    r.add_argument("--novel-text-only", action="store_true",
                   help="also print the score on only the lines whose exact text is in no train line of --iamondb")
    r.add_argument("--iamondb", help="with --novel-text-only: the IAM-OnDB-shaped folder the run was scored on")
    r.add_argument("--splits", help="its task lists (default: the --iamondb folder)")
    r.add_argument("--ci", action="store_true",
                   help="also print 95%% bootstrap intervals (by writer when --iamondb is a brush-as-iamondb folder)")
    r.set_defaults(func=cmd_rescore)
    c = sub.add_parser("compare", help="two saved line runs of the same lines: A minus B with a paired 95%% interval")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--novel-text-only", action="store_true",
                   help="also compare on only the lines whose exact text is in no train line of --iamondb")
    c.add_argument("--iamondb", help="the IAM-OnDB-shaped folder both runs were scored on (a brush-as-iamondb "
                                     "folder makes the writer the resampled unit)")
    c.add_argument("--splits", help="its task lists (default: the --iamondb folder)")
    c.set_defaults(func=cmd_compare)
    from .devicecheck import add_parser as add_device_check
    add_device_check(sub)
    from .brush_train import add_parser as add_brush_train
    add_brush_train(sub)
    from .graves import add_parser as add_graves
    add_graves(sub)
    from .mix import add_parser as add_mix
    add_mix(sub)
    from .decode import add_parser as add_decode
    add_decode(sub)
    from .tune import add_parser as add_tune
    add_tune(sub)
    m = sub.add_parser("run", help="the whole Mac session in one command: doctor, checks, baselines, train, "
                                   "evals, JS checks; one SUMMARY.txt to paste back")
    m.add_argument("--iamondb", required=True, help="IAM-OnDB root (lineStrokes-all/, ascii-all/)")
    m.add_argument("--splits", help="folder holding IAM-OnDB's task lists (default: the --iamondb folder)")
    m.add_argument("--out", default="runs/mac1", help="new folder for logs, results, models (default runs/mac1)")
    m.add_argument("--device", default="auto", help="training device: auto (mps if available and macOS 15+, else cpu), cpu, mps, cuda")
    m.add_argument("--epochs", type=int, default=50, help="train --epochs (default 50, as train)")
    m.add_argument("--model-module", default="trilium_hwr.model:build", help="train --model-module (default: the recogniser)")
    m.add_argument("--jobs", type=int, default=4, help="eval --jobs")
    m.add_argument("--brush", help="also the BRUSH held-out steps (unzipped BRUSH download)")
    m.add_argument("--pretrain", action="store_true",
                   help="synthetic pre-training first (synth 100 x 200, train on it, doctor --init, train --init); "
                        "off by default")
    m.add_argument("--stride4", action="store_true",
                   help="also train the same recogniser at frame stride 4 (last step, optional), so stride 2 vs 4 is "
                        "chosen on val1; off by default; not with --pretrain")
    m.add_argument("--xhtr-python", help="the Python of xournalpp-htr's own environment (default: .venv-xhtr/bin/python "
                                         "if it exists, else this Python); see requirements-xhtr.txt")
    m.add_argument("--resume", action="store_true", help="continue a stopped run in --out; finished steps are kept")
    m.add_argument("--dry-run", action="store_true", help="print the steps (and what would be skipped) and stop")
    m.set_defaults(func=cmd_run)
    return p


def cmd_run(args) -> int:
    from .macrun import cmd_run as run
    return run(args)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
