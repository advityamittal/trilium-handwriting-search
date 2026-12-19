# Research log

The full experiment history: every version, run and number, with how it was produced. The short overview is in the [README](../README.md).


Research and prototype for making Trilium's handwriting notes searchable: recognise the ink
into text and store it where Trilium's OCR text already goes, so search finds what you wrote by
hand. Feature discussion upstream: https://github.com/TriliumNext/Trilium/issues/13102

Status: v0.46.0 adds a confidence number per line and per note: the mean over the model's output frames of the best class's probability, the same in Python (`recognise_note`) and JavaScript (`recogniseNote`), so an OCR result can carry one ("How sure is it?", below). It isn't calibrated and nothing is measured with it yet. v0.45.0 makes the Trilium-native test set one command: `native` reads each `hwr-set-0N` note whole, the way a Trilium note would be read (line splitting, then the recogniser, optionally the word list), and prints CER, search hit-rate and lines found per note and for sentences, lists, corrections and all notes. A note the line splitter gets wrong is still scored, not refused. The set gains two list notes (rows of a word or two, the known hard case for line splitting) and a note with real corrections (words added into gaps afterwards, words struck through); docs/native-set.md. Nothing measured on it yet: the set has to be written in Trilium first. v0.44.0 adds `pages`, the page test below ("Splitting a note into lines") as one command: every line spacing, late-stroke share and line grouping, with page CER, search hit-rate, pages split right and the known-lines CER. v0.43.0 runs the whole recogniser in JavaScript: a note's saved JSON in, the text for search out, with the same line splitting, features, model and word-list decoding as Python, and checks that it gives Python's text exactly (`js-fixture --notes` + `js/e2e-check.mjs` + `js/note-check.mjs`; "Using it from JavaScript", below: identical on all 21 held-out writers' pages, about 3 ms per line in Node). v0.42.0 splits whole notes into lines by writing order checked against geometry, and puts strokes added later back where they belong: on whole pages of held-out writers' real handwriting it splits 21 of 21 pages right at every spacing, and with 2% of the strokes added late (simulated corrections) page CER stays within 0.6 points of perfectly split lines (6.0-6.4% with the word list, against 10-15% for the earlier grouping; "Splitting a note into lines", below). v0.41.0 adds the word-list decoder in JavaScript (`js/decode.mjs`) and a check that it gives the Python decoder's text line for line (`js-fixture --decoder beam` + `js/decode-check.mjs`; docs/decoding.md). v0.40.1 notes that `graves-as-iamondb --deepwriting` reproduces the fine-tune's IAM-OnDB split on the real files (split.json byte-identical). v0.40.0 adds the word-list decoder's test results ("Results", below): 5.9% CER and 82% search hit-rate on the held-out IAM-OnDB writers, better than greedy, xournalpp-htr and Tesseract on paired intervals. v0.39.0 made `graves-as-iamondb --deepwriting` use the exact procedure that made the IAM-OnDB split the 2026-12-14 fine-tune was trained and tested on, and adds `--split-file` (below). v0.38.0 added an optional word-list beam decoder (`eval --decoder beam`, below): CTC prefix beam search scored with a general English word list, with its weights chosen on validation lines only (`decode-tune`); greedy decoding stays the default until it is measured on test. v0.37.0 added the first test results ("Results", below): the recogniser fine-tuned on BRUSH + IAM-OnDB lines reads held-out IAM-OnDB writers at 7.0% CER (int8, 1.05 MB) and held-out BRUSH writers at 1.9%. v0.36.0 added `mix-iamondb` (below): several IAM-OnDB-shaped folders mixed into one training folder, with a repeat factor per source, refusing anything that would put a text-disjoint test set's text into training. v0.35.0 added `graves-as-iamondb`: 6,000 IAM-OnDB lines from a public third-party copy, written out as a cross-dataset test set, or (with DeepWriting's writer ids) split by writer AND text so they can be trained on without touching their test writers.
v0.34.1 — trained on BRUSH, writer-disjoint (v0.32.0, because IAM-OnDB's host certificate expired
2026-07-29; the first real run on the author's Mac has produced its first test numbers, and a Results section
follows once the intervals are computed). v0.34.1 makes the xournalpp-htr baseline run with matplotlib's
windowless Agg backend, so `eval --jobs N` works on macOS. v0.33.0 adds the "unseen writers
AND unseen text" score (`--novel-text-only`, below); v0.34.0 adds 95% intervals that resample writers
(`--ci`) and a paired model-vs-baseline comparison (`compare`), below. Reader for Trilium's saved ink format, line grouping, rendering, IAM-OnDB
adapter (writer-independent splits), a BRUSH reader (v0.22.0) and `brush-as-iamondb` (v0.32.0), Trilium export reader, the Trilium-native test set
(sentence list + checker), the eval harness with two Tesseract baselines (the engine behind
Trilium's OCR: each line on its own, or each whole form/note at once) and the handwriting
recognition that ships for Xournal++ (`xournalpp-htr`, optional), the model-independent training plumbing (stroke
features, CTC alphabet, batching), whole-note recognition (`recognise`: the text a note would
get), a shell for any ONNX CTC recogniser with a size + CPU-latency benchmark (`bench`), the
training loop around any CTC model module (`train`), and a synthetic ink generator (`synth`:
single-stroke font text shaped like IAM-OnDB, so the whole pipeline runs without the real data),
a check that the exported model gives the same scores in JavaScript (`js-fixture` + `js/ort-check.mjs`: onnxruntime-node, which Trilium's Node server would load, and onnxruntime-web; v0.23.0), a check of what onnxruntime-node would add to a Trilium build once trimmed to one platform, and that the trimmed copy still runs the model (`js/bundle-check.mjs`, v0.25.0), the whole recogniser in JavaScript, note JSON to text (`js/note.mjs`, `js/features.mjs`, `js/recognise.mjs`, v0.43.0),
a pre-flight check of the computer and the data (`doctor`), a one-minute check that training works on the Mac's GPU with the CPU's numbers and how long an epoch takes (`device-check`, v0.28.0; training itself ~7.7x faster on the CPU since v0.28.0, same numbers), the whole Mac session as one resumable command with one summary to paste back (`run`, v0.26.0; training resumes from its last finished epoch, `train --resume`, v0.27.0), optional training-time augmentation (`train --augment`, off by default, ranges settable with `--aug-*`) with a picture preview of it (`features-check --augment-preview`), and scoring (`score.py`, pair-coded: strict CER/WER and a per-note search hit-rate).
The recogniser (`trilium_hwr/model.py`, new in v0.16.0): a bidirectional LSTM over the pen
movements, trained with CTC (design and reasons:
see the module docstring). Trained on real handwriting since 2026-12-13; test numbers are in
"Results" below.

## Results (2026-12-14)
The model: the stride-4 recogniser (conv + 3 x BiLSTM 128 + CTC, ~1.0 M parameters, greedy decoding,
no word list), trained on BRUSH (135 writers), then fine-tuned on BRUSH + IAM-OnDB lines (IAM train
x3, with augmentation; `mix-iamondb`). The best epoch was picked on validation writers only; each test
set was scored once. The int8 file is 1.05 MB and reads a 400-point line in ~1.6 ms on one Apple M3
core (fp32 4.29 MB, ~3.2 ms).

IAM-OnDB lines, 21 held-out writers (458 lines, no writer and no line text shared with training;
from the public Graves-preprocessed copy, writer ids recovered from DeepWriting; the split was made by
a one-off script; since v0.39.0 `graves-as-iamondb --deepwriting` reproduces it, with a split.json
byte-identical to the script's on the real files):

| recogniser | CER | WER | search hit-rate |
|---|---|---|---|
| this model, int8 | **7.0%** | 28.7% | **71.9%** |
| this model, fp32 | 6.9% | 28.5% | 72.3% |
| same model before fine-tuning (BRUSH only), fp32 | 23.0% | 75.3% | 31.7% |
| xournalpp-htr (trained on IAM-OnDB) | 14.6% | 43.9% | 71.4% |
| Tesseract, line by line on rendered ink | 40.8% | 79.2% | 27.7% |

BRUSH, 20 held-out writers (3,580 lines):

| recogniser | CER | WER | search hit-rate |
|---|---|---|---|
| this model, int8 | **1.9%** | 10.8% | **91.9%** |
| this model, fp32 | 1.9% | 10.8% | 91.8% |
| same model before fine-tuning (BRUSH only), fp32 | 2.4% | 13.6% | 89.0% |
| xournalpp-htr | 33.2% | 107.1% | 36.9% |
| Tesseract, line by line on rendered ink | 45.2% | 118.8% | 19.5% |

### With the word list (v0.38.0 decoder)
Same int8 model, same lines, decoded with the word-list beam decoder instead of greedy. The setting was
picked by `decode-tune` on validation lines only (3,019 lines, ~96% BRUSH) and frozen before either
test set was decoded once: beam width 8, lm-weight 0.35, word-bonus 3, oov-penalty 2.5, prune -10,
the 50,000-word `make-lexicon` list (sha256 9f712418ec4a4ed91bbf8da148ea90a5e7530c8fcbf2e60c1df942411b899cef).
On validation it took greedy's 3.61% CER to 3.35% and the hit-rate from 84.3% to 87.0%. Brackets are
95% intervals resampling writers (`--ci`; 21 IAM-OnDB writers, 20 BRUSH writers).

| test set | decoding | CER | WER | search hit-rate |
|---|---|---|---|---|
| IAM-OnDB, 21 writers | greedy | 7.0% | 28.7% | 71.9% |
| IAM-OnDB, 21 writers | **word list** | **5.9%** [4.2, 8.5] | **24.8%** [20.1, 30.8] | **81.7%** [73.6, 88.0] |
| BRUSH, 20 writers | greedy | 1.86% | 10.8% | 91.9% |
| BRUSH, 20 writers | **word list** | **1.81%** [1.52, 2.10] | 10.7% [9.3, 12.2] | **93.4%** [91.5, 95.1] |

Paired differences (`compare`: the same writers drawn for both runs in every draw; A minus B, 95%
interval):

| A vs B | test set | CER | WER | search hit-rate |
|---|---|---|---|---|
| word list vs greedy | IAM-OnDB | -1.04 [-1.44, -0.60] | -3.9 [-6.4, -1.0] | +9.8 [+7.1, +12.3] |
| word list vs xournalpp-htr | IAM-OnDB | -8.6 [-12.4, -5.2] | -19.1 [-28.8, -10.7] | +10.3 [+5.2, +15.7] |
| word list vs Tesseract (line) | IAM-OnDB | -34.9 [-42.9, -26.9] | -54.4 | +54.0 [+44.4, +62.8] |
| word list vs greedy | BRUSH | -0.05 [-0.16, +0.04] | no clear difference | +1.5 [+1.0, +2.2] |

(percentage points). On IAM-OnDB the word list is better than greedy, xournalpp-htr and Tesseract on
all three numbers (every interval shown excludes 0). On BRUSH it finds more search words but the CER
difference is not clear. Median time per IAM-OnDB line in the eval harness (render + recognise +
decode, 4 jobs): 9 ms; the decoding alone ~1.2 ms per line at width 8.

Greedy stays the default: the decoder needs a word list (English only; the 50k list is ~0.85 MB, ~240
KB gzipped), and its weights were chosen on mostly-BRUSH validation lines. Turn it on
(`--decoder beam`) for English prose, where it finds about 10 more search words in every 100.

How to read these:
- CER is strict (case and punctuation count). The search hit-rate is the share of distinct words of 4+
  letters in each form that appear, as whole words, in that form's recognised text. WER above 100%
  means more wrong words were output than the reference has.
- BRUSH has every writer write the same phrase sets, so 92% of its test lines repeat the text of a
  training line (written by someone else). The BRUSH number flatters; the IAM-OnDB table, with no
  shared text, is the honest one. Near-duplicates: 4 of the 458 IAM test lines have at least half
  their word 4-grams somewhere in the training text.
- xournalpp-htr's models were trained on IAM-OnDB (all writers), so in the IAM-OnDB table it is
  probably not held out; on BRUSH it is. It reads rendered word images, so it doesn't use stroke order.
  Tesseract is the engine behind Trilium's OCR, here run on rendered, cut-out lines.
- Training data and augmentation changed together in the fine-tune, so the gain can't be split
  between them.
- For context only (different, larger test split): on the official IAM-OnDB test set, Carbune et al.
  2020 (IJDAR) report 11.5% CER for Graves et al.'s BLSTM, and 5.9% for their own model without a
  language model, 4.0% with one. This model (7.0% greedy, 5.9% with a unigram word list, on a
  different and smaller split) is in the same range as published BLSTM-CTC recognisers, not state of
  the art.
- Not measured yet: handwriting written in Trilium itself (docs/native-set.md; `native` scores it in one
  command once it's written). The greedy rows above
  have no intervals printed here; the word-list rows and the paired differences do.
- The trained weights are not published: BRUSH and IAM-OnDB are licensed for non-commercial research
  only.

### Splitting a note into lines (v0.42.0)
A note is read line by line, so its strokes are grouped into lines first, and the recogniser reads
each line's strokes in writing order. To test that on real handwriting, each held-out IAM-OnDB
writer's lines (the 458 above) were stacked into one page, left-aligned, one line every 1.0, 1.25 or
1.5 median line heights (21 pages), and read through the whole-note path (`recognise_note`) with the
fine-tuned int8 model. Corrections were simulated by moving 2% or 5% of each page's strokes to the end
of the writing order. Three groupings were compared:
- height only (`group_lines_geometric`, the default up to v0.41.x);
- writing order (`group_lines_order`): a new line is a jump back left and down (or well up);
- robust (`group_lines`, the default from v0.42.0): writing order gives the line seeds, then every
  stroke is checked against the height of the nearby ink in its line and moved to another line if it
  sits more than 2 letter heights off (so a correction goes back to the line it was written on), and
  inside each line a stroke that jumped back more than 4 letter heights is read at its x position
  instead of at the end (details in `trilium_hwr/lines.py`).
Every parameter was chosen on pages built the same way from training and validation writers; the
test pages were read once, with the pass rule written down first: as written, at least 19 of 21
pages split right and page CER within 1 point of the known-lines CER; with 2% late strokes, lower
page CER than both other groupings and within 1.5 points of the known-lines CER; both decoders.

Page CER, greedy / word list (pages split right, of 21):

| strokes | line spacing | height only | writing order | robust (default) |
|---|---|---|---|---|
| as written | 1.0 | 12.04% / 11.22% (5) | 6.87% / 5.90% (21) | **7.01% / 6.05% (21)** |
| as written | 1.25 | 8.08% / 7.19% (10) | 6.68% / 5.74% (21) | **6.76% / 5.85% (21)** |
| as written | 1.5 | 7.33% / 6.40% (10) | 6.66% / 5.72% (21) | **6.68% / 5.77% (21)** |
| 2% late | 1.0 | 15.40% / 14.88% (5) | 12.69% / 12.06% (6) | **7.31% / 6.35% (21)** |
| 2% late | 1.25 | 12.19% / 11.25% (10) | 12.81% / 12.05% (6) | **6.96% / 6.10% (21)** |
| 2% late | 1.5 | 11.12% / 10.17% (10) | 13.40% / 12.55% (5) | **6.92% / 5.97% (21)** |
| 5% late | 1.0 | 22.11% / 21.76% (5) | 18.10% / 17.66% (3) | **8.61% / 7.62% (14)** |
| 5% late | 1.25 | 18.61% / 18.04% (10) | 17.81% / 17.40% (4) | **7.75% / 6.92% (18)** |
| 5% late | 1.5 | 17.81% / 17.07% (10) | 18.24% / 17.71% (3) | **7.65% / 6.68% (19)** |

Known-lines CER (each true line read on its own, strokes in their original order, the lines joined):
6.76% greedy, 5.75% with the word list. The robust grouping passes every rule (5% late had no rule).
Writing order alone passed an earlier pre-registered test on pages written in order (all 21 pages
at every spacing, also with the lines written in a random order), but falls apart once a few strokes
come later, which is why it isn't the default. At spacing 1.25, robust minus height only, paired over
the 21 writers (2,000 resamples, 95% interval, computed after the test): -1.32 [-2.20, -0.64] CER
points greedy and -1.34 [-2.29, -0.63] with the word list as written; -5.24 [-7.18, -3.69] and
-5.15 [-7.07, -3.68] with 2% late strokes.
- The late strokes are simulated (a random share moved to the end of the writing order); real
  corrections are not random. The pages are built (left-aligned, fixed spacing): no indents, margins,
  drawings, columns or rotated text. Real Trilium pages (docs/native-set.md) are still the deciding
  test. The table above came from a one-off script on the author's Mac; since v0.44.0 the same test is
  one command (below), which builds the pages the same way (checked against a restatement of that
  script) but has not been re-run on the real files yet.
- Known limits, seen on hand-made and synthetic ink (not measured on real handwriting): lines of only a
  word or two, as in a list, can be joined with the next line (too narrow to start a line by writing
  order, too few strokes to stand alone); a whole word added later to the right of an earlier line
  stays with the line being written when it was added. Ink whose stroke order means nothing, or a
  list whose rows don't touch, can use the height-only grouping: `recognise --grouping geometric`.
  The native set's two list notes measure this on real Trilium ink (`native --grouping robust,geometric`).

The page test in one command (v0.44.0), on the folder `graves-as-iamondb --deepwriting` writes (one
form per held-out writer, so the paired interval resamples writers):

    python -m trilium_hwr pages --model m.int8.onnx --iamondb ./data/graves-split --ci --out pages-greedy.json
    python -m trilium_hwr pages --model m.int8.onnx --iamondb ./data/graves-split --ci --out pages-beam.json \
        --decoder beam --lexicon ./data/lexicon-en-50k.tsv --beam-width 8 --lm-weight 0.35 --word-bonus 3 --oov-penalty 2.5

It prints the known-lines CER and, for each late-stroke share (`--late`, default 0,0.02,0.05) and line
spacing (`--pitch`, default 1.0,1.25,1.5), each grouping's page CER, search hit-rate and pages split
right; `--ci` adds the first grouping (robust) minus each other one with a paired 95% interval, and
`--out` keeps per-page counts. The search hit-rate on whole pages is new in this command and not
measured yet.
  Both cases are in tests/test_lines_order.py.

## Layout
- `trilium_hwr/ink.py` — parse a handwriting note's saved JSON into strokes (port of Trilium's
  `decodePoints`; checked against a note made by Trilium's own encoder).
- `trilium_hwr/lines.py` — group strokes into text lines (writing-order seeds checked against
  geometry, late strokes put back in place, since v0.42.0; the writing-order step alone is
  `group_lines_order` and the height-only grouping `group_lines_geometric`).
- `trilium_hwr/render.py` — draw strokes as an image.
- `trilium_hwr/score.py` — strict CER / WER, corpus CER and the search hit-rate (pair-coded).
- `trilium_hwr/iamondb.py` — IAM-OnDB lines -> strokes + labels (timing dropped), official
  task lists or a writer map for writer-independent splits.
- `trilium_hwr/brush.py` — BRUSH (Brown University stylus handwriting, 170 writers) -> strokes +
  sentences, read with an unpickler that only accepts NumPy arrays.
- `trilium_hwr/brush_train.py` — `brush-as-iamondb` (v0.32.0): BRUSH written out shaped like IAM-OnDB,
  split by writer (pre-registered seed 20261213), so it is the training, validation and test data.
- `trilium_hwr/graves.py` — `graves-as-iamondb` (v0.35.0): the Graves 6000 IAM-OnDB lines shaped like
  IAM-OnDB, all as test, or with recovered writer ids split by writer and text (seed 20261213; v0.39.0:
  the split's exact procedure, `split.json`, `--split-file`).
- `trilium_hwr/mix.py` — `mix-iamondb` (v0.36.0): several IAM-OnDB-shaped folders -> one training
  folder (train x repeat per source, val1 once, no test part).
- `trilium_hwr/trilium_export.py` — handwriting notes out of a Trilium export zip.
- `trilium_hwr/native.py`, `native_sentences.txt`, `docs/native-set.md` — the Trilium-native
  test set: 130 rows in 8 notes written in Trilium (sentences, lists, corrections), paired line by
  line (`native-check`, `eval --native`) or read whole and scored per note (`native`, v0.45.0).
- `trilium_hwr/baselines.py` — baseline recognisers (`tesseract-line`, `tesseract-page`,
  `xournalpp-htr`).
- `trilium_hwr/evaluate.py` — run a recogniser over a test set, save every hypothesis, score.
- `trilium_hwr/intervals.py` — 95% bootstrap intervals resampling writers, and the paired comparison (v0.34.0).
- `trilium_hwr/features.py` — strokes -> (dx, dy, pen-up) rows, resampled by distance, size-normalised.
- `trilium_hwr/charset.py` — the CTC alphabet (blank = 0) and greedy decoding.
- `trilium_hwr/decode.py` — `make-lexicon` and the word-list CTC prefix beam decoder (v0.38.0; `docs/decoding.md`).
- `trilium_hwr/tune.py` — `decode-tune` (v0.38.0): picks the decoder's weights and beam width on a validation part, never test.
- `trilium_hwr/dataset.py` — lines -> examples, padded batches grouped by length.
- `trilium_hwr/recognise.py` — a whole note -> its lines -> the text that would be stored for search.
- `trilium_hwr/pages.py` — `pages` (v0.44.0): the page test (each form as one page, line groupings x
  spacing x simulated late strokes; page CER, hit-rate, pages split right, known-lines CER).
- `trilium_hwr/onnx_model.py` — run any CTC recogniser exported to ONNX (contract in the file),
  int8 quantisation (constant-folded first, so the LSTM weights really become int8: ~4.3 MB fp32
  -> ~1.0 MB int8 for the recogniser), size + latency benchmark.
- `trilium_hwr/jscheck.py`, `js/ort-check.mjs`, `js/package.json` — does the exported model give
  the same scores in onnxruntime-node and onnxruntime-web as in Python? (fixtures written in
  Python, compared in Node; ort-check itself extracts no features and decodes nothing).
- `js/decode.mjs`, `js/decode-check.mjs` — the word-list beam decoder in JavaScript (v0.41.0), and the
  check that it gives the Python decoder's text for the same model scores (`js-fixture --decoder beam`).
- `js/note.mjs`, `js/features.mjs`, `js/recognise.mjs` — the whole recogniser in JavaScript (v0.43.0): the
  note reader and the three line groupings, the stroke features, and one line through an ONNX runtime you
  pass in plus greedy or word-list decoding. `js/e2e-check.mjs`, `js/note-check.mjs` (with
  `js/fixture-recogniser.mjs`) check them against Python on a `js-fixture --notes` folder.
- `js/bundle-check.mjs` — onnxruntime-node trimmed to one platform: bytes kept per platform, and
  the trimmed copy loaded on its own (optionally beside sherpa-onnx-node) against Python's scores.
- `trilium_hwr/train.py` — training loop for any CTC model module (contract in the file): CTC
  loss, best epoch on a validation list, early stopping, checkpoint, ONNX export.
- `trilium_hwr/model.py` — the recogniser: conv (stride 2) -> 3 x BiLSTM 128 -> CTC, ~1.0 M
  parameters; `build_stride4` is the same model at frame stride 4 (v0.29.0, the candidate for the
  val1 comparison); `build_small` / `build_small_stride4` (2 x 64) for quick CPU checks. The BiLSTM runs on padded batches with
  fused LSTM kernels (v0.28.0), not packed sequences.
- `trilium_hwr/devicecheck.py` — `device-check`: training works on this device (mps/cpu), gives the
  CPU's numbers, and how long an epoch will take.
- `trilium_hwr/augment.py` — optional training-time augmentation: random slant, sideways stretch
  and small rotation, applied to the (dx, dy) movements of training lines only.
- `trilium_hwr/doctor.py` — `doctor`: checks the computer and the data before a real run.
- `trilium_hwr/macrun.py` — `run`: the whole Mac session as one resumable command, one
  `SUMMARY.txt` to paste back.
- `trilium_hwr/synthetic.py` — synthetic ink from Hershey single-stroke fonts (pipeline proof and
  training data we own; never a test set).

## Check this computer first
    python -m trilium_hwr doctor --iamondb ./data/iamondb --splits ./data/iamondb

Reads only (no network, nothing written). One line per check, OK / MISSING / NOTE, with a fix for
each problem: Python (3.11+: the pinned numpy, onnxruntime and torch have no wheels for 3.10) and packages,
on a Mac whether the pinned torch and onnxruntime can install at all (their Mac wheels need Apple silicon
and macOS 14+; checked on PyPI 2026-12-11; v0.30.0), PyTorch's Apple-silicon (MPS) support, Tesseract and its English
data, xournalpp_htr (installed at the pinned commit?) and whether its models are already in the
Hugging Face cache, whether IAM-OnDB is unpacked where the reader looks, and whether the task lists
are there under the names the reader expects (and which similar `.txt` files are, if not), and
Node 18+ with `js/node_modules` for the optional JavaScript-runtime check (v0.24.0; only ever OK or
NOTE, it never changes the exit code). The last line says which commands are ready. Add `--native hwr-set.zip` to check the Trilium-native set,
`--brush ./data/brush` to check the BRUSH download (a few files load through the safe reader), and `--init models/synth` to check a run you mean to fine-tune from (`train --init`): its files are
there and its checkpoint fits the model (loaded on the CPU, the same check `train --init` makes, so a
wrong folder or another `--model-module` shows up before IAM-OnDB loads). Since v0.20.0 every
`train` run records its `--model-module`, `--init` and version in `config.json`.

## The whole Mac session in one command (v0.26.0; final flags v0.31.1; BRUSH as training data v0.32.0)
IAM-OnDB can't be downloaded right now: its only host (fki.tic.heia-fr.ch) has served an expired TLS
certificate since 2026-07-29, and we don't download around a broken certificate. So since v0.32.0 BRUSH
is the training data (decided 2026-12-13), split by writer before training (seed
20261213: 135 train / 15 val1 / 20 test writers), and written out shaped like IAM-OnDB so every command
below runs on it unchanged:

    python -m trilium_hwr brush-as-iamondb --root ./data/brush --out ./data/brush-iamondb   # once; prints the split
    python -m trilium_hwr doctor --iamondb ./data/brush-iamondb --splits ./data/brush-iamondb
    python -m trilium_hwr run --iamondb ./data/brush-iamondb --stride4 --dry-run   # the steps, and what would be skipped
    python -m trilium_hwr run --iamondb ./data/brush-iamondb --stride4             # then the real thing (hours: training)

On macOS below 15 `run` trains on the CPU (since v0.46.2 `--device auto`, the default, picks it there;
before that, add `--device cpu`): torch 2.15's MPS reported "available" on macOS 14.6 but crashed on the
first step (2026-12-13); `doctor` says so since v0.32.1. Never add `--brush` here: BRUSH's own writers are in training, and `run` refuses it (v0.32.1).
If IAM-OnDB's host is fixed, the original command (`--iamondb ./data/iamondb`) still works and IAM-OnDB
comes back as a second test set.

**Writer-disjoint is not text-disjoint (v0.33.0).** BRUSH has every writer write the same common words
and phrase sets, so 3,298 of the 3,580 test lines (92.1%) have their exact text in some training line
(measured 2026-12-13, before any test result). The all-lines test CER therefore means "unseen writers,
BRUSH text". The 282 test lines whose text is in no training line give "unseen writers AND unseen
text", the number that says more about real notes (small n: always quote the line count with it).
Decided before results: report both. On a `brush-as-iamondb` folder, `run` adds `--novel-text-only`
to eval-tesseract-line, eval-model and eval-model-int8, which print the subset after the full score.
For a run made before v0.33.0, re-score the saved hypotheses (nothing is re-run):

    python -m trilium_hwr rescore runs/brush1-cpu/results/model-test.jsonl --novel-text-only --iamondb ./data/brush-iamondb
    python -m trilium_hwr rescore runs/brush1-cpu/results/tesseract-line-test.jsonl --novel-text-only --iamondb ./data/brush-iamondb

**How sure is each number? (v0.34.0).** The test set is 20 writers, and one writer's lines share a hand,
so lines are not independent. `--ci` (on `eval` and `rescore`) prints a 95% bootstrap interval that
resamples WRITERS: draw 20 writers with replacement, recompute the corpus CER / WER / hit-rate from their
summed counts, 2,000 times, fixed seed 20261213; the interval is the 2.5th to 97.5th percentile. With
`--novel-text-only` it also prints the interval on the unseen-text lines. `compare A B` puts two saved
line runs of the same lines side by side: A minus B, with an interval where the same writers are drawn
for both runs in every draw (a paired bootstrap), and how often A came out better. That is the honest
form of "the model beats Tesseract": a difference with its interval. The writer is the resampled unit
only on a `brush-as-iamondb` folder (pass it as `--iamondb`); elsewhere the unit is the form/note, and the
output says which. Decided 2026-12-13, before any model test number existed. `run` adds `--ci` to the
test-part evals and a `compare-model-tesseract` step. For a run made before v0.34.0:

    python -m trilium_hwr rescore runs/brush1-cpu/results/model-test.jsonl --ci --novel-text-only --iamondb ./data/brush-iamondb
    python -m trilium_hwr compare runs/brush1-cpu/results/model-test.jsonl runs/brush1-cpu/results/tesseract-line-test.jsonl --novel-text-only --iamondb ./data/brush-iamondb

The flags are final (2026-12-11; they can
reverse them): `--stride4` yes, `--pretrain` no. Why: stride 2 vs 4 scored on the same val1 lines is a
fair, cheap speed/accuracy trade-off (one extra training, last, optional, ~45% of the main training's
time by the cloud ratio); synthetic pre-training is unproven on real ink and would stretch the one Mac
session. (Until v0.32.0, with IAM-OnDB as training data, `--brush ./data/brush` added BRUSH as a held-out test set.)

`run` (trilium_hwr/macrun.py) runs the commands of this README in order, each as its own process:
`doctor`, `iamondb-check` (with `--writers` when `original-xml-part/` is inside the data folder),
`features-check`, `device-check` (v0.28.0, below), both Tesseract baselines, xournalpp-htr (20 lines with `--xhtr-exact`, the same
20 with our loop, a parity check that the two give identical hypotheses, then the full test part),
`train`, `eval` of the trained model, `bench --int8`, `eval` of the int8 file, then `js-fixture`,
`ort-check.mjs` and `bundle-check.mjs` on the trained model. `--brush ./data/brush` adds the BRUSH
held-out steps; `--pretrain` adds the synthetic pre-train pair before `train` (synth 100 x 200,
train on it, `doctor --init`, then `train --init`); it is off by default. `--stride4` (v0.29.0, off by
default, not combined with `--pretrain`) adds, at the very end, a second training of the same recogniser
at frame stride 4 (`build_stride4`, same data, device and epochs) and scores both trained models with
`eval --part val1`, so stride 2 vs 4 is chosen on val1 on the same lines (below). `--device auto` picks
`mps` when PyTorch can use it and macOS is 15 or newer, otherwise the CPU. The xournalpp-htr steps run with `.venv-xhtr/bin/python` when that
environment exists (or `--xhtr-python PATH`; below), everything else with the Python that started `run`.

Everything lands in `--out` (default `runs/mac1`): `logs/NN-<step>.log` with each step's full output,
`results/*.jsonl`, `models/run1/`, `state.json`, and `SUMMARY.txt`. A required step that fails stops
the run; fix what its log says and run the same command with `--resume` (finished steps are kept;
resuming with other data, model module, epochs or device is refused so two runs never mix). Since
v0.27.0 a stop inside training (a crash, a closed lid, Ctrl-C) costs at most one epoch: `train` saves
`last.pt` after every epoch, and `run --resume` passes `train --resume`, which continues from it. The
optional steps (xournalpp-htr, the JavaScript checks, BRUSH) are skipped with the reason when their
tool isn't installed and never stop the run. `SUMMARY.txt` is the one block to paste back: each
step's status and time, the results at a glance (re-read from the saved hypotheses with `eval`'s own
scorer), and each step's printed summary (`train` shows its own lines; PyTorch's export warnings stay
in the log). An `eval` in which every line failed before recognition (a model that couldn't download,
a broken install) prints NOT SCORED with the first error and exits 1, so `run` marks it failed; it is
never shown as a CER of 1.0 (v0.30.0). A data folder made by `synth` is stamped SYNTHETIC: a pipeline check, never a result.
`run` only runs the existing commands with the flags this README gives them; it scores nothing itself.

## Training speed, and does the Mac's GPU train it right? (v0.28.0)
    python -m trilium_hwr device-check --iamondb ./data/iamondb --device auto     # ~1 min; `run` does it as step 4

Until v0.27.0 the BiLSTM ran on packed sequences (`pack_padded_sequence`). In PyTorch 2.15 the packed
LSTM has no fused kernel on the CPU or on Apple's GPU (aten/src/ATen/native/RNN.cpp: only cuDNN and
MIOpen handle packed input; everything else steps through time one small op at a time). Since v0.28.0
`model.py` runs each direction of each layer as its own fused one-layer LSTM call on the padded batch,
with the backward direction reading each line reversed within its own length, so padding never
reaches a real frame. Same weights file, same exported model, same numbers to fp32 rounding
(tests/test_model.py checks outputs and every gradient against the packed path). Measured on the
2-thread cloud box, full recogniser, real `train`, 200 synthetic lines: 6.0 s per epoch vs 46.2 s with
packing (7.7x); one batch of 32 lines of 760-960 points, forward + backward + Adam: 1.15 s vs 8.8 s.

`device-check` answers the Mac questions before training starts: (1) one batch on the device (fast
path) against a CPU copy on the old packed path, same weights, dropout off — the CTC loss and every
gradient must agree (loss within 1e-3, gradients within 1e-2 relative), else it stops and says to train
with `--device cpu`; an operation missing on the device is reported the same way; (2) seconds per
training step on the device; (3) with `--iamondb`, an estimate of one epoch's training time over the
real length-grouped batches (plus a validation pass per epoch). `--with-packed` also times the old
path. Without `--iamondb` it uses random lines of assumed IAM-OnDB-like length and says so.

## Resume training after a stop (v0.27.0)
    python -m trilium_hwr train --iamondb ./data/iamondb --splits ./data/iamondb --out models/run1 --device mps --resume

After every epoch `train` writes `last.pt` beside `best.pt` (model, Adam state, early-stopping
counters, the per-epoch history and the random states; written to a temporary file and renamed, so a
crash while saving leaves the previous epoch's file). `--resume` continues from it: the finished
epochs are not trained again, `train-log.jsonl` is rewritten to match, and on the same device the
weights come out identical to an uninterrupted run (tests/test_train.py checks this on the CPU). It
refuses a `last.pt` from another run (other data, alphabet, settings, `--model-module` or `--init`),
naming what differs; `--epochs` may be raised to extend a run. Without `last.pt` it starts from
epoch 1 and says so.

## Data checks
    python -m trilium_hwr iamondb-check --root ./data/iamondb --splits ./data/iamondb --writers ./data/iamondb/original-xml-part --render 3
    python -m trilium_hwr native-check hwr-set.zip
    python -m trilium_hwr features-check --iamondb ./data/iamondb --splits ./data/iamondb --part train

`iamondb-check` (v0.21.0) also prints: how many forms have exactly as many CSR label lines as
line-stroke files (labels are paired with stroke files by position, so a form that differs is
where a wrong label could hide); our line count per part next to the published one (Carbune et al.
2020: 5,363 / 1,438 / 1,518 / 3,859; the download page also gives 3,859 for the test set); and,
with `--writers` pointing at the unpacked `original-xml-part.tar.gz`, whether any writer appears
in two parts. The task lists are the "IAM-OnDB-t1" set descriptors (`trainset.txt`,
`testset_v.txt`, `testset_t.txt`, `testset_f.txt`, one form id per line), offered with the task
on the download page rather than in the main file list.

### BRUSH: a second, held-out test set (v0.22.0; superseded by BRUSH as training data in v0.32.0)
Kept for when IAM-OnDB is the training data again; with a `brush-as-iamondb` folder, BRUSH's test part is the test set.
IAM-OnDB's test writers are new people, but on the same whiteboard pen with the same kind of text.
BRUSH (Kotani, Tellex, Tompkin, ECCV 2020; github.com/brownvc/decoupled-style-descriptors) is
27,649 lines by 170 other writers, written with a stylus on a tablet - closer to a Trilium user.
With IAM-OnDB training it is only a test set: `train` has no `--brush` flag. Licence: non-commercial research
only (cite the paper); download the 566.6 MB zip from the link in their README and unzip it to
`./data/brush` (so that `./data/brush/BRUSH/<writer>/<drawing>` exists). Its files are Python
pickles; `brush.py` reads them with an unpickler that refuses anything but NumPy arrays.

    python -m trilium_hwr brush-check --root ./data/brush --charset models/run1/model.charset.json --render 3
    python -m trilium_hwr eval --model models/run1/model.onnx --brush ./data/brush
    python -m trilium_hwr eval --baseline tesseract-line --brush ./data/brush

`brush-check` prints drawings and writers (published: 27,649 by 170), unreadable files with the
reason, writing direction, where the ink sits in the 120 x 748 px box, whether every label array
matches its sentence, and (with `--charset`) how many reference characters the model's alphabet
can never output (BRUSH includes random symbol strings). Each drawing is one sentence and its own
search document for the hit-rate. A model eval prints the same out-of-alphabet share on every set.
The BRUSH authors' own code (`helper.py` at 5eeaec0) leaves 17 drawings out, without saying why
(v0.31.0). We keep them: the full set is the pre-registered number. `brush-check` names the ones
it finds, and a BRUSH eval prints, on a line starting "beside it", the score without them, never
instead of the full one. If the two differ by much, those drawings are worth a look.

### IAM-OnDB lines from the Graves copy: a cross-dataset test, and more writers to train on (v0.35.0)
IAM-OnDB's own download host has served an expired certificate since 2026-07-29, so these lines come from
a public copy: `data/strokes.npy` + `data/sentences.txt` of github.com/swechhasingh/Handwriting-synthesis
(6,000 lines in the Graves 2013 preprocessing, points of [pen-up, dx, dy]; sha256 f5666678...7d48 and
35a7dd9c...a876, which the command checks and prints). IAM-OnDB's terms (non-commercial research) apply;
nothing from it is in this repository. Conversion: cumulative sums x 20, y flipped (the copy stores y
pointing up), a pen-up of 1 ends the stroke at that point. Read with the arrays-only unpickler.

    git clone --depth 1 https://github.com/swechhasingh/Handwriting-synthesis ./data/graves-src
    python -m trilium_hwr graves-as-iamondb --strokes ./data/graves-src/data/strokes.npy \
        --sentences ./data/graves-src/data/sentences.txt --out ./data/graves6000 --check-overlap ./data/brush-iamondb
    python -m trilium_hwr eval --model models/run1/model.onnx --iamondb ./data/graves6000

Without writer ids, every line is test data, 8 consecutive lines per form ("note"); intervals then
resample forms, not writers. The copy is shuffled across writers, so to TRAIN on some of it, writer ids
come from DeepWriting (Aksan et al. 2018, CC BY-NC-SA 4.0, built from IAM-OnDB): a line's writers are
the subjects whose DeepWriting sample has exactly the same text. Add `--deepwriting ./data/deepwriting`
(the folder with its .npz files) and the lines are split by writer (40 test / 12 val1 / rest train:
writer ids sorted as numbers, then Python's `random.Random(20261213).shuffle`); a line is used only if all
its possible writers fall in one part, and train/val1 drop any text that is also in a later part. Texts
are compared with whitespace runs collapsed. The split is saved as `split.json` (one part per source
line), and its sha256 over the parts is printed.

Until v0.38.0 the command shuffled with numpy and compared stripped text, which gives a different split
from the same files (4,164 / 262 / 591 lines instead of the 4,213 / 109 / 458 the fine-tune used). To
rebuild a folder from a split you already have (and see whether this command's own split agrees with it):

    python -m trilium_hwr graves-as-iamondb --strokes ./data/graves-src/data/strokes.npy \
        --sentences ./data/graves-src/data/sentences.txt --deepwriting ./data/deepwriting \
        --split-file ./old/split.json --out ./data/graves-split

The new procedure is tested against a line-for-line restatement of the one-off script on hand-made
data, and was checked on the real files (2026-12-14): 4,213 / 109 / 458 lines, 21 test writers with
lines, and a split.json byte-identical to the one-off script's. Writer codes are m00, m01, ... so the folder can sit beside a
`brush-as-iamondb` one (a00..b69) in one training set; intervals on it resample writers.
`GRAVES-AS-IAMONDB.json` records the hashes, the match counts, the split and every line's source index.

### One training folder from several (v0.36.0)
To fine-tune on BRUSH and the IAM-OnDB lines together (the 2026-12-14 run, "mix1": BRUSH train once +
IAM train three times; best epoch picked on BRUSH val1 + IAM val):

    python -m trilium_hwr mix-iamondb --source ./data/brush-iamondb 1 --source ./data/graves-split 3 --out ./data/mix1
    python -m trilium_hwr train --iamondb ./data/mix1 --splits ./data/mix1 --init <stride-4 run> \
        --model-module trilium_hwr.model:build_stride4 --out models/mix1 --augment

Each `--source` is a folder and how many times its train part goes in (default 1). Repeated forms are
copied byte for byte under a suffixed form id (m05-000, m05-000a, m05-000b); val1 goes in once; the
test parts are NOT copied (score on each source's own folder). It refuses form ids two sources share,
label/line-file count mismatches, and any mix whose train part would hold a val1/test label of a source
whose own train part held none (so a text-disjoint split stays text-disjoint). A source like BRUSH,
whose own train already repeats most test texts, is reported, not refused. `MIX-IAMONDB.json` records
the sources (with their marker files' sha256), the repeats, the counts, the overlap report and where
every form came from.

### Word-list beam decoding (v0.38.0)
Greedy decoding picks the best class in each frame on its own, so it can't tell "ofthe" from "of the"
or "cbt" from "cat". The beam decoder sums every frame path that gives the same text and adds a word
score whenever a word ends: `lm-weight x log P(word) + word-bonus`, with P from a general English
frequency list. Words not in the list are penalised, never forbidden (names and numbers still come
out). Nothing is retrained and the model file doesn't change. Method, licences and the plan for a
JavaScript port: `docs/decoding.md`.

    pip install -r requirements-decode.txt                                # wordfreq, only for make-lexicon
    python -m trilium_hwr make-lexicon --out ./data/lexicon-en-50k.tsv    # top 50,000 English words + frequencies
    python -m trilium_hwr decode-tune --model models/mix1/model.int8.onnx --iamondb ./data/mix1 \
        --lexicon ./data/lexicon-en-50k.tsv --jobs 4                      # validation lines only; prints the test command
    python -m trilium_hwr eval --model models/mix1/model.int8.onnx --iamondb ./data/graves-split --splits ./data/graves-split \
        --part test --decoder beam --lexicon ./data/lexicon-en-50k.tsv --beam-width 8 --lm-weight 0.35 --word-bonus 3 \
        --oov-penalty 2.5 --ci   # the values decode-tune printed for the mix1 int8 model (results above)

`decode-tune` refuses test parts. It runs the model once over the validation lines, then tries every
lm-weight x word-bonus x oov-penalty (default 6 x 5 x 2) at width 16 and keeps the lowest CER (within
0.0005: higher search hit-rate, then the smaller weights), then tries widths 4/8/16/32 and keeps the
smallest within 0.0005 of the best. All rows go to a JSON file with the model's and the word list's
sha256. `eval` refuses beam flags without `--decoder beam`, so a setting is never silently ignored.

## Run the eval
Needs the `tesseract` program (macOS: `brew install tesseract`).

    python -m trilium_hwr eval --baseline tesseract-line --iamondb ./data/iamondb --splits ./data/iamondb --part test
    python -m trilium_hwr eval --baseline tesseract-line --native hwr-set.zip
    python -m trilium_hwr native hwr-set.zip --model m.int8.onnx   # each native note read whole (v0.45.0)
    python -m trilium_hwr eval --baseline tesseract-page --iamondb ./data/iamondb --splits ./data/iamondb --part test
    python -m trilium_hwr rescore results/tesseract-line-iamondb-test.jsonl
    python -m trilium_hwr rescore results/<run>.jsonl --novel-text-only --iamondb ./data/brush-iamondb   # + lines with unseen text

### The Xournal++ baseline (optional)
Xournal++ has a maintained handwriting-recognition project
(github.com/PellelNitram/xournalpp_htr): a stroke-based word detector plus a word recogniser
(SimpleHTR retrained on IAM-OnDB ink), all ONNX. It is the closest shipped competitor, so it is
the bar to clear. It is GPL-2.0 and not part of this repository; install it yourself, in its own
virtual environment on Python 3.11 or 3.12 (v0.30.0):

    python3.12 -m venv .venv-xhtr && .venv-xhtr/bin/pip install -r requirements-xhtr.txt   # pinned commit
    .venv-xhtr/bin/python -m trilium_hwr doctor        # checks it there; models download from huggingface.co
    .venv-xhtr/bin/python -m trilium_hwr eval --baseline xournalpp-htr --native hwr-set.zip
    .venv-xhtr/bin/python -m trilium_hwr eval --baseline xournalpp-htr --iamondb ./data/iamondb --splits ./data/iamondb --part test

Why its own environment: xournalpp_htr needs pyctcdecode, and every pyctcdecode release requires
numpy<2, while requirements.txt pins numpy 2.3.5 (onnx 1.23.2 needs numpy 2 on Python 3.13+). In one
environment `pip install -r requirements-xhtr.txt` ends in ResolutionImpossible (checked 2026-12-11).
numpy 1.26.4 (what xournalpp_htr's own uv.lock uses) has wheels up to Python 3.12 only, hence 3.11/3.12.
Our package runs there too (its tests pass under numpy 1.26.4; only train/bench need the main
environment). `run` finds `.venv-xhtr` in the current folder by itself (or `--xhtr-python PATH`) and
runs just the xournalpp-htr steps with that Python.

On macOS (v0.34.1): xournalpp_htr draws each word with matplotlib, whose default macOS backend
refuses to make a figure outside the main thread, and `eval --jobs N` reads lines in worker threads.
The first full run on the author's Mac (2026-12-13) failed on every line with "Cannot create a GUI
FigureManager outside the main thread using the MacOS backend". The adapter now sets matplotlib to
its windowless Agg backend before importing xournalpp_htr; nothing it reads changes (the drawings
only become arrays). Older versions: run with `MPLBACKEND=Agg`.

Each line is scaled to 28 pt (`--xhtr-line-pt`) and read with their default stroke pipeline
(online word detector, SimpleHTR-OnDB, beam search towards their word list); words come back
left to right. `--xhtr-exact` runs their own `compute_predictions` per line instead (slower, same
models) as a check that our loop matches theirs. Their models were trained on IAM-OnDB, all
writers, so their IAM-OnDB numbers are not a held-out test (every summary says so); the
Trilium-native set is the fair comparison.

Their models download from huggingface.co (revision main, which can change). After each run the
summary lists the model files that were used, one `model file:` line each (repo, commit of the
cached copy, SHA-256), and the results file keeps them, so two runs (e.g. the `--xhtr-exact` parity
check and the full run) can be checked to have used the same models.

`tesseract-line` reads one cut-out line at a time (generous to Tesseract: we did the line
finding). `tesseract-page` draws every line of a form/note into one page and lets Tesseract find
the lines itself, closer to pointing an OCR at a whole note; it is scored per page, and its
search hit-rate is directly comparable with a line recogniser's.

Each run saves every line's output under `results/` and prints a short summary (what ran, data,
counts, latency, strict CER/WER, and the search hit-rate: per IAM-OnDB form or Trilium note, the
share of its distinct words of 4+ letters that appear in its recognised text).

## Recognise notes, benchmark a model
    python -m trilium_hwr recognise my-export.zip                 # Tesseract baseline
    python -m trilium_hwr recognise my-export.zip --model m.onnx  # an ONNX model (+ m.charset.json)
    python -m trilium_hwr recognise my-export.zip --model m.onnx --grouping geometric  # lines by height only
    python -m trilium_hwr bench m.onnx --int8                     # needs requirements-onnx.txt

### Does it run in JavaScript? (v0.23.0)
Trilium's OCR runs in its Node server, so a shipped model would load through onnxruntime-node
(a browser or the standalone build would need onnxruntime-web, WebAssembly). Every eval number
comes from Python's onnxruntime, so this checks the same file gives the same answer there:

    python -m trilium_hwr js-fixture models/run1/model.onnx --int8 --out js-check \
        [--iamondb ./data/iamondb --splits ./data/iamondb --part test --limit 20]   # default: random rows
    cd js && npm ci && node ort-check.mjs ../js-check      # needs Node 18+; exit 0 = ALL MATCH

With `--decoder beam --lexicon ./data/lexicon-en-50k.tsv` and the decoder flags `eval` takes, `js-fixture`
also writes a decoder fixture, and `node decode-check.mjs ../js-check` decodes the same model scores with
`js/decode.mjs` (no dependencies) and compares the text with Python's, line by line (v0.41.0; first run
on the fine-tuned int8 model's scores: 958 of 958 lines identical, docs/decoding.md).

For each model (fp32, and the int8 copy with `--int8`) and each runtime it prints MATCH or
MISMATCH: MATCH means every output has the right shape and no frame's best class differs (greedy
CTC decoding reads only the best class, so the decoded text is identical; a near-tie in Python's
scores doesn't count). The largest score difference is printed beside it, with a NOTE if it is
above `--atol` (default 1e-3). Then the median time per line at 1 thread, and how much each
runtime adds to `node_modules`. It is a
check, not Trilium code: features are computed in Python, and ort-check.mjs decodes nothing (the
decoder has its own check, `decode-check.mjs`, above).

First run (2026-12-11, cloud box: 2 vCPU Xeon 2.1 GHz, Node 22, Python onnxruntime 1.32.0,
onnxruntime-node/-web 1.31.1; the full-size recogniser exported untrained, since this checks the
graph and its numbers, not accuracy): fp32 and int8 both load and MATCH in both runtimes (node:
identical scores; web: max diff 9.5e-7 fp32, 8.9e-4 int8; 0 best-class flips over 7,355 frames
of 20 synthetic lines and 1,554 frames of random rows, lengths 2-1,600). So the int8 file's
`DynamicQuantizeLSTM` / `MatMulInteger` operators run in onnxruntime-web too. Median per line at
~720-760 points (two runs): node 11-13 ms fp32 / 8 ms int8; web 36-39 ms fp32 / 46-49 ms int8
(int8 is not faster in WebAssembly here). Install size: onnxruntime-node 307.6 MB in `node_modules` because the npm
package carries every platform (linux/x64 48.1 MB, darwin/arm64 91.0 MB, win32/x64 68.6 MB of
binaries); onnxruntime-web 150.6 MB, of which the WebAssembly backend loaded only
`ort-wasm-simd-threaded.wasm` (14.8 MB; seen with strace). These are pipeline facts on synthetic
or random input, not results.

### How much would it add to a Trilium build? (v0.25.0)
The onnxruntime-node npm package carries every platform's binaries (307.6 MB). Trilium's desktop
build already copies native packages one by one and trims them to the target platform
(`trimBetterSqlite3()`, `copySherpaOnnx()` in apps/desktop/scripts/build.ts), so the question is
what survives that kind of trim, and whether the trimmed copy still works:

    cd js && npm ci && node bundle-check.mjs ../js-check            # the js-fixture folder from above
    npm i --no-save sherpa-onnx-node@2.0.4 && node bundle-check.mjs ../js-check --sherpa   # optional

It keeps, per platform, the N-API binding and the one runtime library the binding links
(Linux `libonnxruntime.so.1`, macOS `libonnxruntime.1.dylib`, Windows `onnxruntime.dll`), plus
the CommonJS JavaScript (0.1 MB), and prints what that keeps and drops for every platform. Then,
for the platform it runs on, it copies exactly those files into an empty `node_modules`, loads
the model from there in a separate Node process and compares every fixture input with Python's
scores (on Linux it also prints which libonnxruntime file the process mapped). `--sherpa` runs
it twice more with sherpa-onnx-node (Trilium's meeting transcription, which carries its own
onnxruntime) loaded before and after ours in the same process. A measurement tool, not Trilium
code: the build change belongs to the Trilium PR.

First run (2026-12-11, cloud box, linux/x64, onnxruntime-node 1.31.1, sherpa-onnx-node 2.0.3;
the full-size recogniser exported untrained): kept per platform linux/x64 48.2 MB, linux/arm64
25.9, darwin/arm64 45.7 (the package holds the same 45.3 MB dylib twice; the binding links one),
win32/x64 32.2, win32/arm64 33.4 (DirectML.dll and dxcompiler.dll dropped: onnxruntime.dll
delay-loads DirectML, so CPU sessions shouldn't need them; read from the import tables, UNCHECKED
on Windows). The linux/x64 trimmed copy (48.2 MB, 32 files) loaded and MATCHED Python bit for bit,
fp32 and int8, alone and with sherpa-onnx-node loaded before or after (both libraries mapped:
the sonames differ). The first attempt failed: dropping onnxruntime-common's nested
`dist/cjs/package.json` makes Node read its CommonJS build as an ES module; the trim keeps every
package.json now. Pipeline facts, not results.

### Using it from JavaScript (v0.43.0)
Everything between a handwriting note's saved JSON and the text stored for search now has a JavaScript
version, with no dependency except an ONNX runtime: `js/note.mjs` reads the note (Trilium's format) and
splits it into lines (`groupLines`, the default, plus `groupLinesOrder` and `groupLinesGeometric`, the same
three groupings as `lines.py`), `js/features.mjs` turns a line into the model's input, and `js/recognise.mjs`
runs the model and decodes it (greedy, or with `js/decode.mjs`'s word list). The runtime is passed in, so
the same code runs on onnxruntime-node or onnxruntime-web:

    import { readFileSync } from "node:fs";
    import * as ort from "onnxruntime-node";
    import { LineRecogniser } from "./recognise.mjs";
    import { BeamDecoder, loadLexicon } from "./decode.mjs";
    import { recogniseNote } from "./note.mjs";

    const chars = JSON.parse(readFileSync("model.int8.charset.json", "utf8")).chars;
    const decoder = new BeamDecoder(chars, loadLexicon(readFileSync("lexicon-en-50k.tsv", "utf8")),
      { beamWidth: 8, alpha: 0.35, beta: 3, oovPenalty: 2.5 });    // or no decoder: greedy
    const rec = await LineRecogniser.load(ort, "model.int8.onnx", readFileSync("model.int8.charset.json", "utf8"), { decoder });
    const { text } = await recogniseNote(noteContent, rec);         // one line of text per line of writing

To check that it gives Python's text, `js-fixture --notes` writes two more fixtures: every line's strokes
with the sha256 of Python's features and Python's text, and whole notes (each form of the part stacked into
a page at 1.25 line-heights, once as written and once with 2% of its strokes moved to the end, like a late
correction) with the lines each grouping makes and the text `recognise_note` gives:

    python -m trilium_hwr js-fixture model.onnx --int8 --out js-check --notes --limit 0 \
        --iamondb ./data/iamondb --splits ./data/iamondb --part test \
        --decoder beam --lexicon ./data/lexicon-en-50k.tsv --beam-width 8 --lm-weight 0.35 --word-bonus 3 --oov-penalty 2.5
    cd js && npm ci
    node e2e-check.mjs ../js-check [--web]     # each line: same features (sha256), same text
    node note-check.mjs ../js-check [--web]    # each note and grouping: same lines, same text

Without `--iamondb` the lines and notes come from synthetic font ink (a parity check only). Each prints
ALL MATCH (exit 0) or MISMATCH with the first differences (exit 1).

First measurements, 2026-12-14, on the author's Mac (M3, Node v25.2.0, one thread), with the fine-tuned
model of "Results" and the word-list decoder at its chosen setting, on the 458 held-out IAM-OnDB test lines
(taken just before these files were tidied into the repo; same code paths):

| model | runtime | text identical to Python | ms per line, end to end |
|---|---|---|---|
| int8 (1.05 MB) | onnxruntime-node | 458/458 | 2.89 |
| int8 | onnxruntime-web | 454/458 | 11.35 |
| fp32 (4.29 MB) | onnxruntime-node | 458/458 | 5.32 |
| fp32 | onnxruntime-web | 458/458 | 7.25 |

Features were identical on 458/458 lines. int8 in onnxruntime-web is the one combination that isn't exact:
its scores drift enough (largest difference 0.73) for the word-list decoder to pick other words on 4 lines,
though no frame's best class changes, so greedy decoding is unaffected. Whole notes: the 21 test writers'
pages as Trilium notes, default grouping, word list, int8 on onnxruntime-node: 21/21 notes identical as
written (131.8 ms per page of ~22 lines) and 21/21 with 2% of the strokes added late (122.3 ms); the
grouping alone matched Python on 1,332 of 1,332 training/validation pages (rows written out of order, 2%
and 5% late strokes). In the cloud (2026-12-14, Node v22, onnxruntime-node/-web 1.31.1) on an untrained
copy of the recogniser and synthetic notes: every grouping matched Python on 1,200 of 1,200 synthetic pages,
and lines and notes were identical with int8 and fp32 in onnxruntime-node and fp32 in onnxruntime-web;
int8 in onnxruntime-web differed on 2 of 40 lines with the word list, the same pattern.

What each runtime means for Trilium: onnxruntime-node is a native package (what it adds once trimmed to
one platform: "How much would it add to a Trilium build?", above); onnxruntime-web runs the model in
WebAssembly from one 14.8 MB `ort-wasm-simd-threaded.wasm` on every platform. Which one Trilium should use
is open.

### How sure is it? (v0.46.0)
Each line also gets a confidence: for every output frame of the model, the probability of its best class
(a softmax of the frame's scores, so logits and log-probabilities give the same number), averaged over the
line's frames. A note's confidence is the same average over all its lines' frames, so long lines count
more than short ones. It comes from the model's scores alone, so it's the same number with greedy decoding
and with the word list, and it costs no second decode. Close to 1 means the model had little doubt on any
frame; about 1/C (C = number of classes) means guessing.

    const { text, confidence, lines } = await recogniseNote(noteContent, rec);   // lines[i].confidence, .frames

    note = recognise_note(content, OnnxCtcLine("model.int8.onnx"))
    note.confidence, [l.confidence for l in note.lines]                          # `recognise` prints it too

Recognisers without scores (the baselines) give `None` / `null`. It is not calibrated: it ranks lines by
how hard the model found them, it doesn't say what share of the characters is right, and nothing has been
measured with it yet. Design decision, 2026-12-14: one cheap number per note that an OCR result's
confidence field can hold, computed the same way in both languages. Fixtures from `js-fixture --notes`
now hold Python's confidences, and `e2e-check.mjs` / `note-check.mjs` print how close JavaScript's are
(cloud, untrained copy of the recogniser, synthetic notes: within 1e-16 in onnxruntime-node and 2e-7 in
onnxruntime-web on 40/40 lines and 8/8 notes per grouping). That line isn't part of ALL MATCH, because a
runtime whose scores drift a little (int8 in onnxruntime-web) moves the confidence a little too.

### Stride 2 or 4? (v0.29.0)
Stride 4 (conv kernel 9) gives the LSTMs half as many frames as stride 2. Measured on the 2-thread cloud
box, padded path, `synth --writers 40 --lines-per-writer 50 --seed 0` (1,600 training lines), 2 epochs,
seconds per epoch including the val1 pass: full recogniser 39.6 / 39.1 s at stride 2 vs 17.8 / 18.9 s at
stride 4 (~2.2x); small copy 10.7 / 11.3 s vs 5.9 / 5.4 s. Inference (`bench`, 1 thread, same box):
1.62 / 5.76 / 14.52 ms vs 0.99 / 3.31 / 7.68 ms fp32 at 100 / 400 / 1000 points (int8 1.01 / 3.85 / 10.59
vs 0.56 / 2.07 / 5.28 ms). Same size on disk (4.27 MB fp32, 1.04 MB int8). On synthetic ink both learned
about as fast per epoch. Whether stride 4 still reads real handwriting as well is the open question:
fewer frames per character, and dense lines can become too short for CTC. `run --stride4` answers it on
val1: `train` leaves out lines too short at its own stride, so its val CER could be on different lines
for each stride; the two `eval --part val1` steps score every listed line for both models. Pipeline
facts on synthetic ink, not results.

## Train a model
Needs PyTorch (`pip install -r requirements-train.txt`). The model is `trilium_hwr/model.py`
(the default `--model-module trilium_hwr.model:build`); any other factory
`build(num_classes, num_features)` returning a torch module whose `forward(x, x_len)` gives
`(log_probs, out_len)` works too (see `trilium_hwr/train.py`).

    python -m trilium_hwr train --iamondb ./data/iamondb --splits ./data/iamondb \
        --out models/run1 --device mps
    python -m trilium_hwr eval --model models/run1/model.onnx --iamondb ./data/iamondb --splits ./data/iamondb --part test

Adam, learning rate 3e-3 (`--lr`; 1e-3 before v0.18.0), gradients clipped at 5.0, batches of 32;
stops after 10 epochs without a better val1 CER (`--patience`; 5 before v0.18.0).
The best epoch is chosen on IAM-OnDB's validation list (`val1`), never on the test list.
The model is exported with PyTorch's torch.export-based ONNX exporter (needs `onnxscript`, in
requirements-train.txt; opset 18), sequence length dynamic, as one self-contained `.onnx` file.

`--augment` (off by default) gives each training line a random slant (shear +/-0.2), sideways
stretch (+/-15%) and small rotation (+/-0.05 rad), applied as one 2x2 matrix to the line's
(dx, dy) movements; pen lifts, validation and test lines are never changed. Whether to use it and
with which ranges is part of the model design (see `trilium_hwr/augment.py`). Other ranges:
`--aug-slant`, `--aug-stretch` (below 1), `--aug-rotate` (radians) and `--aug-jitter`, each 0 or
more and only together with `--augment` (a range flag without it is refused, not ignored).

To see what the ranges do before choosing them, draw a few real lines next to augmented versions:

    python -m trilium_hwr features-check --iamondb ./data/iamondb --splits ./data/iamondb --part train \
        --augment-preview 6 --preview-out ./augment-preview          # add --slant 0.3 etc. to try other ranges

Each PNG holds one line as the model sees it, then the augmented versions; `preview.txt` lists the
slant, stretch and rotation drawn for each row. The preview draws exactly what training would.
Then train with the same numbers (the preview prints the matching flags):

    python -m trilium_hwr train --iamondb ./data/iamondb --splits ./data/iamondb \
        --out models/run2 --augment --aug-slant 0.3 --aug-stretch 0.15 --aug-rotate 0.05

Pre-train on synthetic ink, then fine-tune on IAM-OnDB (`--init`, since v0.19.0). `--init` takes
the `--out` folder of an earlier `train` run (its `best.pt` and `model.charset.json`) and starts
from those weights. The architecture must be the same (the same `--model-module`; anything else is
refused, naming the first weight that doesn't fit). The two alphabets may differ: the output layer
is copied row by row by character, so a letter keeps what it learned wherever it sits in the new
alphabet; letters the checkpoint never saw start fresh. Whether pre-training helps is decided on
`val1` (train once with and once without):

    python -m trilium_hwr synth --out ./data/synth --writers 100 --lines-per-writer 200   # 20,000 lines; 100 writers is the most synth makes
    python -m trilium_hwr train --iamondb ./data/synth --splits ./data/synth --out models/synth --device mps
    python -m trilium_hwr doctor --init models/synth          # the checkpoint fits the model?
    python -m trilium_hwr train --iamondb ./data/iamondb --splits ./data/iamondb \
        --out models/run1-pre --init models/synth --device mps

## Synthetic ink (no download needed)
`synth` draws generated text with Hershey single-stroke fonts, one random style per synthetic
writer (slant, size, spacing, baseline wobble, pen jitter), and writes a folder shaped like
IAM-OnDB, so every command above runs on it unchanged. It also writes `trilium-notes.zip`, a few
whole pages laid out like a Trilium export, for `recognise`. Fonts are not handwriting: use it to
check the pipeline or as extra training data, never as a test set; numbers on it are not results.

    python -m trilium_hwr synth --out ./data/synth --writers 40 --lines-per-writer 50
    python -m trilium_hwr train --iamondb ./data/synth --splits ./data/synth --out models/synth1
    python -m trilium_hwr recognise ./data/synth/trilium-notes.zip

Hershey fonts via the Hershey-Fonts package (MIT). The Hershey Fonts were originally created by
Dr. A. V. Hershey while working at the U. S. National Bureau of Standards.

## Run the tests
    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements-dev.txt
    python -m pytest -q          # the training tests also need: pip install -r requirements-train.txt
    (cd js && npm ci)            # optional: then the JavaScript tests run too (need Node 18+; a few need only Node)
    (cd js && npm i --no-save sherpa-onnx-node@2.0.4)   # optional: the test with sherpa-onnx-node in the same process

## Licence
MIT (this repository). Trilium itself is AGPL-3.0; code proposed upstream will follow its licence.
