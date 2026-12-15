// Does a whole note go from its saved JSON to text in JavaScript exactly as in Python?
//
//   python -m trilium_hwr js-fixture model.onnx --int8 --out js-check --notes [--iamondb ...] [--decoder beam ...]
//   cd js && node note-check.mjs ../js-check [--web]
//
// For every note in notes.fixture.json and every grouping (robust = the default, order, geometric):
// note.mjs's lines (stroke indices, in the order each line's strokes are read) against lines.py's, and
// recogniseNote's text (with recognise.mjs on onnxruntime-node, or onnxruntime-web with --web) against
// recognise_note's. Exit 0 = ALL MATCH, 1 = MISMATCH, 2 = bad folder. For fixtures that have it (v0.46.0+),
// also each note's confidence against Python's (printed, not part of ALL MATCH; see e2e-check.mjs).
import { performance } from "node:perf_hooks";
import { openFixture } from "./fixture-recogniser.mjs";
import { CONFIDENCE_TOLERANCE, GROUPINGS, confidenceDiff, parseInk, penStrokes, recogniseNote } from "./note.mjs";

const FORMAT = "trilium-hwr-js-notes-fixture/1";

async function main(argv) {
  const web = argv.includes("--web");
  const [dir] = argv.filter((a) => a !== "--web");
  if (!dir) { console.log("usage: node note-check.mjs <js-fixture folder written with --notes> [--web]"); return 2; }
  let fx, rec, runtime;
  try { ({ fx, rec, runtime } = await openFixture(dir, "notes.fixture.json", FORMAT, { web })); }
  catch (e) { console.log(e.message); return 2; }
  const missing = fx.groupings.filter((g) => !(g in GROUPINGS));
  if (missing.length) { console.log(`the fixture has groupings this code lacks: ${missing.join(", ")}`); return 2; }
  const N = fx.notes.length;
  console.log(`trilium_hwr note-check  ${runtime}`);
  let ok = true;
  for (const name of fx.groupings) {
    const group = GROUPINGS[name];
    let groupsSame = 0, textSame = 0, ms = 0, lines = 0, confSeen = 0, confClose = 0, confMax = 0;
    const diffs = [];
    for (const note of fx.notes) {
      const pen = penStrokes(parseInk(note.content));
      const index = new Map(pen.map((s, j) => [s, j]));
      const got = group(pen).map((l) => l.strokes.map((s) => index.get(s)));
      if (JSON.stringify(got) === JSON.stringify(note.groups[name])) groupsSame++;
      else diffs.push({ note: note.title, lines: "differ" });
      lines += got.length;
      const t0 = performance.now();
      const { text, confidence } = await recogniseNote(note.content, rec, { group });
      ms += performance.now() - t0;
      if (note.conf && name in note.conf) {
        const d = confidenceDiff(confidence, note.conf[name]);
        confSeen++;
        if (d <= CONFIDENCE_TOLERANCE) confClose++;
        confMax = Math.max(confMax, d);
      }
      if (text === note.py[name]) textSame++;
      else {   // the first line that differs, not the whole note
        const a = note.py[name].split("\n"), b = text.split("\n");
        let k = 0;
        while (k < a.length && a[k] === b[k]) k++;
        diffs.push({ note: note.title, line: k + 1, py: a[k] ?? null, js: b[k] ?? null });
      }
    }
    console.log(`${name.padEnd(9)} lines identical: ${groupsSame}/${N} notes (${lines} lines); text identical: ` +
                `${textSame}/${N} notes; ${N ? (ms / N).toFixed(1) : "0.0"} ms per note` +
                (confSeen ? `; confidence within ${CONFIDENCE_TOLERANCE}: ${confClose}/${confSeen} notes` +
                 ` (largest difference ${confMax.toExponential(1)})` : ""));
    for (const d of diffs.slice(0, 5)) console.log(`  DIFF ${JSON.stringify(d)}`);
    if (groupsSame !== N || textSame !== N) ok = false;
  }
  console.log(ok ? "ALL MATCH" : "MISMATCH");
  return ok ? 0 : 1;
}

process.exit(await main(process.argv.slice(2)));
