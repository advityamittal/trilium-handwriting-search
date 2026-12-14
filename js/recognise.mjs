// One text line's strokes -> text: features.mjs -> an ONNX runtime -> greedy CTC decoding or
// decode.mjs's word-list beam decoder. The JavaScript counterpart of trilium_hwr/onnx_model.py's
// OnnxCtcLine.recognise_line. The ONNX runtime is passed in (onnxruntime-node or onnxruntime-web:
// both are checked by e2e-check.mjs; README "Using it from JavaScript" has the numbers per runtime),
// so this file has no dependencies of its own.
//
//   import * as ort from "onnxruntime-node";
//   const rec = await LineRecogniser.load(ort, "model.int8.onnx", readFileSync("model.int8.charset.json", "utf8"));
//   const { text } = await recogniseNote(noteContent, rec);      // note.mjs

import { DEFAULT_STEP, lineFeatures } from "./features.mjs";

export const BLANK = 0;

/** CTC best path, as charset.py's decode_greedy: the best class per frame (the first one on a tie,
 *  like numpy's argmax), runs of the same class merged, blanks dropped. scores: T x C, row-major. */
export function greedyDecode(scores, T, C, chars) {
  let out = "", prev = -1;
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let best = 0;
    for (let c = 1; c < C; c++) if (scores[o + c] > scores[o + best]) best = c;
    if (best !== prev && best !== BLANK) out += chars[best - 1];
    prev = best;
  }
  return out;
}

/** A model's alphabet file (`<model>.charset.json`, {"blank": 0, "chars": "..."}) -> its characters. */
export function readCharset(json) {
  const cs = typeof json === "string" ? JSON.parse(json) : json;
  if (!cs || typeof cs.chars !== "string" || cs.blank !== BLANK) throw new Error("not a charset file (blank 0, chars)");
  return [...cs.chars];
}

export class LineRecogniser {
  /** ort: the onnxruntime module; session: an InferenceSession of the exported recogniser;
   *  chars: the alphabet (class i + 1 = chars[i]); decoder: a decode.mjs BeamDecoder, or null for greedy. */
  constructor({ ort, session, chars, step = DEFAULT_STEP, decoder = null }) {
    this.ort = ort;
    this.session = session;
    this.chars = chars;
    this.step = step;
    this.decoder = decoder;
    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames[0];
  }

  /** model: a file path (onnxruntime-node) or the file's bytes (either runtime). One intra-op thread,
   *  as every measurement was made. */
  static async load(ort, model, charsetJson, { decoder = null, step = DEFAULT_STEP, sessionOptions = {} } = {}) {
    const session = await ort.InferenceSession.create(model, { intraOpNumThreads: 1, ...sessionOptions });
    return new LineRecogniser({ ort, session, chars: readCharset(charsetJson), step, decoder });
  }

  /** (n x 3) features -> { scores, T, C } from the model. */
  async scores(data, n) {
    const out = await this.session.run({ [this.inputName]: new this.ort.Tensor("float32", data, [1, n, 3]) });
    const y = out[this.outputName];
    return { scores: y.data, T: y.dims[1], C: y.dims[2] };
  }

  /** strokes in writing order (point lists or { points } objects) -> text ("" for no ink). */
  async recogniseLine(strokes) {
    const { data, n } = lineFeatures(strokes, this.step);
    if (n === 0) return "";
    const { scores, T, C } = await this.scores(data, n);
    if (C !== this.chars.length + 1) throw new Error(`model has ${C} output classes but the alphabet needs ${this.chars.length + 1}`);
    return this.decoder ? this.decoder.decode(scores, T, C) : greedyDecode(scores, T, C, this.chars);
  }
}
