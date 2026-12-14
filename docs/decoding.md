# Word-list beam decoding (v0.38.0)

Design decision, 2026-12-14. Code: `trilium_hwr/decode.py` (decoder, word list) and
`trilium_hwr/tune.py` (`decode-tune`). Greedy decoding stays the default until the beam decoder
is measured on a test part.

## Why
The recogniser outputs, for every frame of pen movement, a probability for each character and for
the CTC blank. Greedy decoding takes the best class in each frame, merges repeats and drops blanks.
It never asks whether the result is a word. Two failures follow from that:
- a lost space: if the space is slightly less likely than a blank in the one frame between two
  words, the words merge ("ofthe"). On the first cross-dataset test the BRUSH-only model dropped
  about 40% of word spaces (fine-tuning on IAM-OnDB lines mostly fixed that), and search needs whole
  words;
- an unclear letter: "cbt" when "a" and "b" are close.

A word list with frequencies fixes both without retraining and without touching the model file.
Published online handwriting systems use the same idea at a larger scale (e.g. Carbune et al. 2020,
IJDAR, where language-model feature functions take their IAM-OnDB CER from 5.9% to 4.0%).

## How
CTC prefix beam search (Graves 2012, ch. 7; Hannun et al. 2014, arXiv:1408.2873). It keeps the
`beam-width` most likely texts after each frame and sums every frame path that collapses to the same
text. Each time a word ends (a space, or the end of the line) it adds

    lm-weight x log P(word) + word-bonus

- P(word) is the word's share of all frequency in the list. A word that isn't listed gets the
  rarest listed word's log-probability minus `oov-penalty`. The list scores words; it never forbids
  one, so names, numbers and letter drills ("xxx yyy zzz") can still come out.
- Matching: casefolded, leading/trailing punctuation stripped ("Said," -> "said"); hyphen and slash
  compounds are scored part by part; "x's" falls back to "x". Tokens without letters ("12:30") get
  the word bonus only.
- Speed: in each frame only classes with log-probability >= -10 are extended (plus the best one).

## Choosing the weights without touching test
`decode-tune` (validation parts only; test parts are refused):
1. the model runs once over the validation lines;
2. reference rows: greedy, and beam search without the word list;
3. grid at width 16: lm-weight {0.1, 0.2, 0.35, 0.5, 0.75, 1.0} x word-bonus {0, 1, 2, 3, 5} x
   oov-penalty {0, 2.5}; keep the lowest strict CER; within 0.0005 of it, the higher search
   hit-rate; then the smaller weights;
4. widths {4, 8, 16, 32} at that setting; keep the smallest width within 0.0005 of the best CER;
5. print the frozen setting and the `eval` command for each test part, which is then run once.

## The word list
`make-lexicon` writes the top N (default 50,000) plain words of wordfreq's English list
(letters and inner apostrophes only) with their frequencies. wordfreq's code is Apache-2.0; its
English data combines CC-BY-SA 4.0 sources (Wikipedia, OPUS OpenSubtitles 2018, SUBTLEX, ParaCrawl,
the Leeds Internet Corpus) with Google Books Ngrams, and asks for credit as in its README
(https://github.com/rspeer/wordfreq). It is general English, not built from any validation or test
text. The file has no date inside, so the same wordfreq version gives the same file: with wordfreq
3.1.1, `--size 50000` gives sha256 `9f712418ec4a4ed91bbf8da148ea90a5e7530c8fcbf2e60c1df942411b899cef`
(852,762 bytes, 241,911 gzipped) and `--size 20000` gives
`68b792c8f2ec86502bfcdda6f81a926fa487adc94248f7731002a49c021013f1` (336,470 bytes, 96,301 gzipped).
The file is not committed (data/ is git-ignored).

## A JavaScript port (v0.41.0: the decoder; v0.43.0: the whole recogniser)
The condition set for starting it was met in v0.40.0: on the held-out IAM-OnDB writers the paired CER
difference (word list minus greedy) is -1.04 points with a 95% writer interval of [-1.44, -0.60], and
the search hit-rate rose 9.8 points.
1. Done (v0.41.0): `js/decode.mjs`, the same prefix beam search as an ES module in plain JavaScript,
   no dependencies (~150 lines): log-softmax, the make-lexicon file reader, the word matching
   (punctuation trimmed, "'s" falls back to the word, hyphen/slash compounds scored part by part),
   the per-frame pruning, the beam ranking with Python's tie-break (`heapq.nlargest` keeps the first of
   equal beams) and the final sort by score then text. The few places where it can still differ from
   Python by construction are listed at the top of the file.
2. Done (v0.41.0): the parity check. `js-fixture ... --decoder beam --lexicon L` (same flags as `eval`)
   also writes `decoder.scores.f32` (each line's model scores; with `--int8` the int8 copy's),
   `decoder.lexicon.tsv` (the word list's bytes) and `decoder.fixture.json` (the alphabet, the setting
   and the Python decoder's text per line); `node js/decode-check.mjs <folder>` decodes the same scores
   with `decode.mjs` and prints ALL MATCH (same text for every line) or the lines that differ.
   First run (2026-12-14, cloud box: 2 vCPU, Node v22; the same decode.mjs, before it moved into this
   repository): the fine-tuned int8 model's scores for all 458 IAM-OnDB test lines and the first 500
   BRUSH test lines (104,192 frames), decoded with the setting chosen by `decode-tune` (width 8,
   lm-weight 0.35, word-bonus 3, oov-penalty 2.5, prune -10) and the 50,000-word list: 958 of 958
   lines gave identical text, 1.11 ms per line in Node.
3. Size: the word list would ship with the model. 20,000 words is ~96 KB gzipped, 50,000 is
   ~242 KB, beside a 1.05 MB int8 model; the validation grid can be re-run with the smaller list to
   see what it costs.
4. Latency: decode time per line is printed by `decode-tune` (ms/line) and by `decode-check.mjs`; it
   adds to the model's ~2-5 ms per line.
5. Done (v0.43.0): the rest of the line in JavaScript (stroke features, the model through onnxruntime-node
   or onnxruntime-web, then this decoder) and whole notes; README, "Using it from JavaScript". With the
   word list, int8 in onnxruntime-web is the one runtime/model pair whose text isn't identical to Python's
   (4 of 458 test lines): its scores drift further than the other three pairs', and this decoder reads
   the scores, not only the best class.
