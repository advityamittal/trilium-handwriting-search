# Writing the Trilium-native test set

The most honest test of handwriting search is real Trilium ink. This set is 100 short lines in
5 notes, written from `trilium_hwr/native_sentences.txt`. About 30-40 minutes in total; one
block (20 lines, ~7 minutes) at a time is fine.

## What you need
Trilium 0.108.0 or newer and a pen: a tablet with a stylus, or a touchscreen laptop. A mouse or
trackpad gives handwriting nobody writes, so don't use one for this set.

## Steps
1. In Trilium, make a parent note called `hwr-set`.
2. Under it, make a handwriting note titled `hwr-set-01`. Write block 1 of
   `native_sentences.txt`: one sentence per row, in order, top to bottom, in your normal
   handwriting. Leave a clear gap between rows. Don't draw anything else on the page.
3. If you skip or repeat a sentence, erase that row and rewrite it; the checker pairs rows with
   sentences by order and refuses a note whose row count doesn't match.
4. Repeat for `hwr-set-02` ... `hwr-set-05` (blocks 2-5).
5. Right-click `hwr-set` -> Export -> "HTML in ZIP archive" -> save, e.g. `hwr-set.zip`.
6. Check it:

       python -m trilium_hwr native-check hwr-set.zip

   Every note should say `OK ... 20 lines`. A `??` line names the note and how many rows were
   found; fix that note and export again.

The zip contains only what you wrote from the list. It stays on your computer unless you choose
to share it.
