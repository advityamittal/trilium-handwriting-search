// Does one line go from strokes to text in JavaScript exactly as in Python?
//
//   python -m trilium_hwr js-fixture model.onnx --int8 --out js-check --notes [--iamondb ... --limit 0] \
//       [--decoder beam --lexicon ... and the decoder flags eval takes]
//   cd js && node e2e-check.mjs ../js-check [--web]
//
// For every line in lines.fixture.json: features.mjs's rows against the sha256 of Python's float32
// features, and recognise.mjs's text (features -> onnxruntime-node, or onnxruntime-web with --web ->
// greedy or decode.mjs) against OnnxCtcLine's. Exit 0 = ALL MATCH, 1 = MISMATCH, 2 = bad folder.
// Also, for fixtures that have it (v0.46.0+): each line's confidence against Python's, printed with the
// largest difference. Not part of ALL MATCH: scores from another runtime (onnxruntime-web + int8) can
// move it a little while the text stays the same.
import { createHash } from "node:crypto";
import { performance } from "node:perf_hooks";
import { lineFeatures } from "./features.mjs";
import { openFixture } from "./fixture-recogniser.mjs";
import { CONFIDENCE_TOLERANCE, confidenceDiff } from "./note.mjs";

const FORMAT = "trilium-hwr-js-lines-fixture/1";

async function main(argv) {
  const web = argv.includes("--web");
  const [dir] = argv.filter((a) => a !== "--web");
  if (!dir) { console.log("usage: node e2e-check.mjs <js-fixture folder written with --notes> [--web]"); return 2; }
  let fx, rec, runtime;
  try { ({ fx, rec, runtime } = await openFixture(dir, "lines.fixture.json", FORMAT, { web })); }
  catch (e) { console.log(e.message); return 2; }
  let featSame = 0, textSame = 0, ms = 0, confSeen = 0, confClose = 0, confMax = 0;
  const diffs = [];
  for (const line of fx.lines) {
    const t0 = performance.now();
    const { text, confidence, frames } = await rec.recogniseLineWithConfidence(line.strokes);
    ms += performance.now() - t0;
    if ("conf" in line) {
      const d = frames === line.frames ? confidenceDiff(confidence, line.conf) : Infinity;   // same frames too
      confSeen++;
      if (d <= CONFIDENCE_TOLERANCE) confClose++;
      confMax = Math.max(confMax, d);
    }
    const { data, n } = lineFeatures(line.strokes, fx.step);
    const sha = createHash("sha256").update(Buffer.from(data.buffer, data.byteOffset, data.byteLength)).digest("hex");
    if (sha === line.feat_sha256 && n === line.n) featSame++; else diffs.push({ id: line.id, features: "differ" });
    if (text === line.py) textSame++; else diffs.push({ id: line.id, py: line.py, js: text });
  }
  const N = fx.lines.length;
  console.log(`trilium_hwr e2e-check  ${runtime}`);
  console.log(`features identical (sha256 of the float32 rows): ${featSame}/${N} lines`);
  console.log(`text identical to Python: ${textSame}/${N} lines; ${N ? (ms / N).toFixed(2) : "0.00"} ms per line ` +
              `(features + model + decoding, one thread)`);
  console.log(confSeen ? `confidence within ${CONFIDENCE_TOLERANCE} of Python: ${confClose}/${confSeen} lines ` +
              `(largest difference ${confMax.toExponential(1)})` : "confidence: not in this fixture (made before v0.46.0)");
  for (const d of diffs.slice(0, 10)) console.log(`  DIFF ${JSON.stringify(d)}`);
  const ok = featSame === N && textSame === N;
  console.log(ok ? "ALL MATCH" : "MISMATCH");
  return ok ? 0 : 1;
}

process.exit(await main(process.argv.slice(2)));
