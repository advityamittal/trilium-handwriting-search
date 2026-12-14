// Shared by e2e-check.mjs and note-check.mjs: open a js-fixture --notes folder's fixture and build the
// same line recogniser Python used (the model file and its alphabet from that folder, greedy decoding
// or the word-list decoder with Python's setting and word list), on onnxruntime-node or, with
// web = true, onnxruntime-web (WebAssembly, one thread).
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { BeamDecoder, loadLexicon } from "./decode.mjs";
import { LineRecogniser } from "./recognise.mjs";

const require = createRequire(import.meta.url);

/** -> { fx, rec, runtime } or throws an Error whose message says what is missing. */
export async function openFixture(dir, file, format, { web = false } = {}) {
  const path = join(dir, file);
  if (!existsSync(path)) throw new Error(`no ${path}: run python -m trilium_hwr js-fixture ... --notes first`);
  const fx = JSON.parse(readFileSync(path, "utf8"));
  if (fx.format !== format) throw new Error(`${path}: not a ${format} fixture`);
  const name = web ? "onnxruntime-web" : "onnxruntime-node";
  const ort = require(name);
  if (web) ort.env.wasm.numThreads = 1;
  let decoder = null;
  if (fx.decoder) {
    const { beam_width, alpha, beta, oov_penalty, prune } = fx.decoder;
    const lex = fx.lexicon ? loadLexicon(readFileSync(join(dir, fx.lexicon), "utf8")) : null;
    const chars = JSON.parse(readFileSync(join(dir, fx.charset), "utf8")).chars;
    decoder = new BeamDecoder(chars, lex, { beamWidth: beam_width, alpha, beta, oovPenalty: oov_penalty, prune });
  }
  const modelPath = join(dir, fx.model);
  const rec = await LineRecogniser.load(ort, web ? readFileSync(modelPath) : modelPath,
    readFileSync(join(dir, fx.charset), "utf8"), { decoder, step: fx.step });
  const version = ort.env.versions?.[web ? "web" : "node"] ?? ort.env.versions?.common ?? "?";
  const how = fx.decoder ? `word-list decoder (width ${fx.decoder.beam_width}${fx.lexicon ? `, ${fx.lexicon}` : ", no word list"})`
    : "greedy decoding";
  return { fx, rec, runtime: `${name} ${version}, Node ${process.version}, ${fx.model}, ${how}` };
}
