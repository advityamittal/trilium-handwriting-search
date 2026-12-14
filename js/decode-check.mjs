// Does the JavaScript word-list decoder (decode.mjs) give the same text as the Python one?
//
//   python -m trilium_hwr js-fixture model.int8.onnx --out js-check --iamondb ... \
//       --decoder beam --lexicon ./data/lexicon-en-50k.tsv --beam-width 8 --lm-weight 0.35 --word-bonus 3 --oov-penalty 2.5
//   cd js && node decode-check.mjs ../js-check
//
// Reads decoder.fixture.json (the alphabet, the decoder setting and Python's text for every line),
// decoder.scores.f32 (each line's model scores, little-endian float32, one line after another) and,
// if the setting has one, decoder.lexicon.tsv (the word list, copied byte for byte). Decodes every
// line with decode.mjs and compares the text. Exit 0 = ALL MATCH, 1 = MISMATCH, 2 = bad folder.
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { BeamDecoder, loadLexicon } from "./decode.mjs";

const FORMAT = "trilium-hwr-js-decoder-fixture/1";

function main(dir) {
  if (!dir) { console.log("usage: node decode-check.mjs <js-fixture folder written with --decoder beam>"); return 2; }
  const fxPath = join(dir, "decoder.fixture.json");
  if (!existsSync(fxPath)) { console.log(`no ${fxPath}: run js-fixture with --decoder beam first`); return 2; }
  const fx = JSON.parse(readFileSync(fxPath, "utf8"));
  if (fx.format !== FORMAT) { console.log(`${fxPath}: not a ${FORMAT} fixture`); return 2; }
  const buf = readFileSync(join(dir, "decoder.scores.f32"));
  const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const C = fx.C;
  const frames = fx.lines.reduce((s, l) => s + l.T, 0);
  if (frames * C !== all.length) { console.log(`decoder.scores.f32 holds ${all.length} values, the fixture expects ${frames * C}`); return 2; }
  const lex = fx.lexicon ? loadLexicon(readFileSync(join(dir, fx.lexicon), "utf8")) : null;
  const { beam_width, alpha, beta, oov_penalty, prune } = fx.config;
  const dec = new BeamDecoder(fx.chars, lex, { beamWidth: beam_width, alpha, beta, oovPenalty: oov_penalty, prune });
  let off = 0, same = 0;
  const diff = [];
  const t0 = performance.now();
  for (const line of fx.lines) {
    const s = all.subarray(off * C, (off + line.T) * C);
    off += line.T;
    const js = dec.decode(s, line.T, C);
    if (js === line.py) same++; else diff.push({ id: line.id, py: line.py, js });
  }
  const ms = fx.lines.length ? (performance.now() - t0) / fx.lines.length : 0;
  console.log(`trilium_hwr decode-check  node ${process.version}  model ${fx.model}  ${fx.lines.length} lines, ${frames} frames`);
  console.log(`setting: width ${beam_width}, lm-weight ${alpha}, word-bonus ${beta}, oov-penalty ${oov_penalty}, prune ${prune}` +
              (fx.lexicon ? `, word list ${fx.lexicon} (sha256 ${String(fx.lexicon_sha256).slice(0, 12)})` : ", no word list"));
  console.log(`text identical to Python: ${same}/${fx.lines.length} lines; ${ms.toFixed(2)} ms per line`);
  for (const d of diff.slice(0, 10)) console.log(`  DIFF ${d.id}: python ${JSON.stringify(d.py)}  js ${JSON.stringify(d.js)}`);
  console.log(diff.length === 0 ? "ALL MATCH" : "MISMATCH");
  return diff.length === 0 ? 0 : 1;
}

process.exit(main(process.argv[2]));
