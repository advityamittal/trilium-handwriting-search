# trilium-handwriting-search

Making handwritten notes in [Trilium](https://github.com/TriliumNext/Trilium) searchable.

Trilium's OCR (Tesseract) is built for printed text and can't read handwriting. This recognises the pen strokes directly and outputs text Trilium can search. The model is ~1 MB and runs on-device in Node or the browser.

Upstream discussion: [TriliumNext/Trilium#13102](https://github.com/TriliumNext/Trilium/issues/13102)

## Results

458 lines from 21 writers the model never saw (no shared text with training). Brackets: 95% intervals.

| recogniser | CER | search hit-rate |
|---|---|---|
| this model + word list | 5.9% [4.2, 8.5] | 81.7% [73.6, 88.0] |
| this model | 7.0% | 71.9% |
| qwen2.5vl:3b via Ollama (`--baseline vlm-line`) | 7.3% [5.4, 9.5] | 87.1% [82.8, 91.0] |
| [xournalpp-htr](https://github.com/PellelNitram/xournalpp_htr) | 14.6% | 71.4% |
| Tesseract (Trilium today) | 40.8% | 27.7% |

**Search hit-rate:** share of words (4+ letters) per page found in the output.

The vision LLM finds more of the words than this model (paired by writer: 5.4 points more [1.3, 10.7]); on characters there's no clear difference. This model is ~1 MB (plus the word list) instead of 3.2 GB, and much faster: median 0.009 s per line (Python, with the word list) vs 13.0 s for the LLM on an M3 laptop. That laptop was in Low Power Mode for the LLM run, so 13 s is on the slow side.

Caveats:
- Not state of the art. Carbune et al. (2020) report 4.0–5.9% on a different, larger IAM-OnDB split.
- xournalpp-htr was trained on IAM-OnDB, so it has likely seen these writers.
- The vision LLM's training data isn't published, so it may have seen IAM handwriting or these texts. One small model, one prompt, not tuned.
- Both tests are English, written with a stylus.
- Lists get merged: with one word per row, the default grouping split only 16 of 352 pages (built from held-out BRUSH writers' lines) into the right lines. `--grouping geometric` copes better when rows don't touch.
- Not yet tested on ink written in Trilium ([docs/native-set.md](docs/native-set.md)).
- Weights aren't published (training data is non-commercial only).

## How it works

```
note ink JSON -> strokes -> lines -> features -> BiLSTM-CTC (ONNX) -> decode (+ word list) -> text
```

- **Model:** conv + 3× BiLSTM (128) + CTC, ~1 M params. 1.05 MB int8, ~3 ms per line.
- **Lines:** grouped by writing order and position; late additions go back on the right line (21/21 test pages split correctly).
- **Confidence:** every line and note gets a score. On the test lines, lower scores do go with worse lines (Spearman −0.60 [−0.72, −0.47]), and the lowest-scoring 10% hold 34% of all character errors. It ranks lines; it isn't "% correct".
- **Word list:** optional 50k-word English beam search. Off by default.
- **Python + JavaScript:** same output in both (458/458 lines).
- **Training data:** BRUSH + IAM-OnDB, split by writer.

## Quick start

Python 3.11+.

```bash
pip install -r requirements.txt -r requirements-onnx.txt
python -m trilium_hwr recognise my-export.zip --model model.int8.onnx
python -m trilium_hwr recognise my-export.zip          # Tesseract baseline
python -m trilium_hwr recognise my-export.zip --baseline vlm-line   # a vision LLM via a local Ollama (default qwen2.5vl:3b)
```

No model? Generate font ink and train a toy one (not real handwriting, pipeline check only):

```bash
pip install -r requirements-train.txt
python -m trilium_hwr synth --out ./data/synth --writers 40 --lines-per-writer 50
python -m trilium_hwr train --iamondb ./data/synth --splits ./data/synth --out models/synth1
python -m trilium_hwr recognise ./data/synth/trilium-notes.zip --model models/synth1/model.onnx
```

### JavaScript

```js
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-node";   // or onnxruntime-web
import { LineRecogniser } from "./recognise.mjs";
import { recogniseNote } from "./note.mjs";

const rec = await LineRecogniser.load(ort, "model.int8.onnx", readFileSync("model.int8.charset.json", "utf8"));
const { text, confidence } = await recogniseNote(noteContent, rec);
```

Word list: pass a `BeamDecoder` from `js/decode.mjs` ([docs/decoding.md](docs/decoding.md)).

## Train and evaluate

```bash
python -m trilium_hwr doctor
python -m trilium_hwr train --iamondb ./data/iamondb --splits ./data/iamondb --out models/run1
python -m trilium_hwr eval --model models/run1/model.onnx --iamondb ./data/iamondb --splits ./data/iamondb --part test
```

Full experiment history and dataset tools: [docs/research-log.md](docs/research-log.md).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
(cd js && npm ci)   # optional: JS checks
(cd js && npm i --no-save sherpa-onnx-node@2.0.4)   # optional: the sherpa-onnx-node coexistence test
```

CI (GitHub Actions, Ubuntu 24.04) runs these on every push to main and every PR, with Tesseract and the JS checks; tests that need PyTorch or sherpa-onnx-node skip there.

## AI disclosure

Built with help from Claude.

## Licence

MIT. Trilium is AGPL-3.0; upstream contributions follow that. Synthetic ink uses the Hershey fonts (MIT).
