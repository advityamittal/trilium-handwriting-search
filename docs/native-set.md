# Writing the Trilium-native test set

The most honest test of handwriting search is real Trilium ink. This set is 130 rows in 8 notes,
written from `trilium_hwr/native_sentences.txt`: 100 sentences (blocks 1-5), two short lists
(blocks 6-7) and 10 sentences with real corrections (block 8). About 45 minutes in total; one
note at a time is fine. Short on time: blocks 1, 6, 7 and 8 (about 15 minutes) already cover
sentences, lists and corrections.

## What you need
Trilium 0.108.0 or newer and a pen: a tablet with a stylus, or a touchscreen laptop. A mouse or
trackpad gives handwriting nobody writes, so don't use one for this set.

## Steps
1. In Trilium, make a parent note called `hwr-set`.
2. Under it, make a handwriting note titled `hwr-set-01`. Write block 1 of
   `native_sentences.txt`: one sentence per row, in order, top to bottom, in your normal
   handwriting. Leave a clear gap between rows. Don't draw anything else on the page.
3. Repeat for `hwr-set-02` ... `hwr-set-05` (blocks 2-5).
4. Lists, `hwr-set-06` and `hwr-set-07` (blocks 6-7): write them the way you write a list, one
   item per row, with the dash or number shown. Rows this short are the hard case for splitting a
   note into lines, which is why they're here.
5. Corrections, `hwr-set-08` (block 8). Each row has one correction:
   - `[word]`: write the row with a gap where the word goes. When all 10 rows are done, go back
     and write each missing word into its gap (like adding a word you forgot).
   - `~word~`: write the word, strike it through with one line, then write the rest of the row.
   The reference text keeps the added words and leaves the struck-through ones out, so whatever
   is read from a struck-through word counts as errors: that's what crossings-out cost.
6. If you skip or repeat a row, erase it and rewrite it.
7. Right-click `hwr-set` -> Export -> "HTML in ZIP archive" -> save, e.g. `hwr-set.zip`.
8. Check it (pairs rows with detected lines):

       python -m trilium_hwr native-check hwr-set.zip

   `OK ... 20 lines` means the note split into as many lines as it has rows. A `??` line names
   the note and how many lines were found. If every row is written once, that's the line
   splitter's mistake, not yours: leave the note as it is (it's part of what's measured).
9. Score it, each note read whole the way Trilium would read it (line splitting, then the model):

       python -m trilium_hwr native hwr-set.zip --model m.int8.onnx --out native-greedy.json
       python -m trilium_hwr native hwr-set.zip --model m.int8.onnx --out native-beam.json \
           --decoder beam --lexicon ./data/lexicon-en-50k.tsv --beam-width 8 --lm-weight 0.35 --word-bonus 3 --oov-penalty 2.5
       python -m trilium_hwr native hwr-set.zip --baseline tesseract-page --out native-tesseract.json

   It prints, per note, CER, search hit-rate and lines found / rows, then totals for sentences,
   lists, corrections and all notes. `--grouping robust,geometric` adds the height-only grouping
   beside the default (the list notes are where they differ); `--show-text` prints what each note
   was read as; `--out` keeps every note's text and counts. Notes that aren't `hwr-set-0N` are
   listed and skipped; blocks not written yet are listed.

   `eval --native hwr-set.zip` still scores the set line by line, but only once every note pairs
   (step 8).

The zip contains only what you wrote from the list. It stays on your computer unless you choose
to share it.
