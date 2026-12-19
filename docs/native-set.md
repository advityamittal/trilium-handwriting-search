# Writing the Trilium-native test set

The most honest test of handwriting search is real Trilium ink. This set is 130 rows in 8 notes,
written from `trilium_hwr/native_sentences.txt`: 100 sentences (blocks 1-5), two short lists
(blocks 6-7) and 10 sentences with real corrections (block 8). About 45 minutes in total; one
note at a time is fine. Short on time: blocks 1, 6, 7 and 8 (about 15 minutes) already cover
sentences, lists and corrections.

## What you need
Trilium 0.108.0 or newer and something you really write with: a tablet with a stylus, a
touchscreen laptop, or a finger on a phone (below). A mouse or trackpad gives handwriting nobody
writes, so don't use one for this set.

## Writing with a finger on a phone
On an iPhone, Trilium's mobile web view in Safari is enough. The phone needs a Trilium it can
reach over the Wi-Fi, and the desktop app on your computer can be that server, so nothing else
has to be installed:
1. In the desktop app (0.108.0 or newer): Options -> Security -> turn on **Allow web and network
   access**, then restart the app. If you have no password yet, set one under Options -> Password
   & Auth: the phone's browser logs in with it. (A separate Trilium server works too; use its
   address instead.)
2. On the phone, on the same Wi-Fi, open `http://<computer's address>:37840/login` in Safari and
   log in (on a Mac the address is under System Settings -> Wi-Fi -> Details). A phone gets the
   mobile view by itself; add `?mobile` to the address if it doesn't. If the page doesn't load,
   the computer's firewall is probably blocking Trilium: let it accept incoming connections.
3. Open a handwriting note, then the toolbar's ⋮ menu, and turn on **Finger drawing** (the menu
   shows it on touch screens). It's off by default and set per device, so until it's on, a finger
   only scrolls. With it on, one finger writes and two fingers scroll and zoom.
4. Lift your finger as soon as a stroke is done. Holding still for about half a second at the end
   of a stroke turns it into a clean shape (a round "o" can become a perfect circle), which isn't
   handwriting. A quick tap with two fingers undoes the last change, and in 0.108.x that can't be
   switched off (later versions add a setting), so keep a resting hand off the screen.
5. Write the rows at whatever size is comfortable; turning the phone sideways gives longer rows.
   Size doesn't matter: line splitting and the recogniser measure everything against the height of
   the writing itself, and pressure (which Trilium makes up for a finger) isn't used at all
   (tests/test_finger_ink.py).
6. Export from the desktop app on the computer (step 7 below): the notes written on the phone are
   already in it. Turn network access off again afterwards if you don't need it.

Finger writing is still real touch writing, but it isn't pen writing: report it as finger ink on a
phone, and don't mix it with pen ink in one total.

## Steps
1. In Trilium, make a parent note called `hwr-set`. (Make the notes wherever is easiest; on a phone,
   write them there.)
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
