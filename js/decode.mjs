// Word-list CTC prefix beam search: a dependency-free JavaScript port of trilium_hwr/decode.py
// (v0.38.0). Same algorithm, same word matching, same tie-breaking, so it gives the same text as
// the Python decoder for the same model scores (checked by decode-check.mjs on a js-fixture
// --decoder folder). Meant for a Node server: an ONNX runtime gives the scores, this turns them
// into text.
//
// Where it can still differ from Python, by construction: lower-casing uses toLowerCase(), Python
// casefold() (they differ for a few letters such as "ß" and the final sigma); the softmax sums its
// row left to right, numpy pairwise (last-bit differences, which only matter at exact ties); the
// final text tie-break compares UTF-16 code units, Python code points (differs only outside the
// Basic Multilingual Plane).

const NEG_INF = -Infinity;
const SPACE = " ";
const LETTER = /\p{L}/u;

function lse(a, b) {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
}

/** (T x C) scores (row-major Float32Array/Float64Array) -> log-probabilities, float64, per row. */
export function logSoftmaxRows(scores, T, C) {
  const out = new Float64Array(T * C);
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let m = -Infinity;
    for (let c = 0; c < C; c++) m = Math.max(m, scores[o + c]);
    let s = 0;
    for (let c = 0; c < C; c++) s += Math.exp(scores[o + c] - m);
    const lz = m + Math.log(s);
    for (let c = 0; c < C; c++) out[o + c] = scores[o + c] - lz;
  }
  return out;
}

/** Parse a make-lexicon TSV ("word<TAB>frequency", '#' comments) into log-probabilities. */
export function loadLexicon(text) {
  const counts = new Map();
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim() || line.startsWith("#")) continue;
    const tab = line.indexOf("\t");
    const word = (tab < 0 ? line : line.slice(0, tab)).trim().toLowerCase();
    const freq = tab < 0 || !line.slice(tab + 1).trim() ? 1 : Number(line.slice(tab + 1));
    if (!word) throw new Error("empty word");
    if (!(freq > 0 && Number.isFinite(freq))) throw new Error(`bad frequency for ${word}`);
    counts.set(word, (counts.get(word) ?? 0) + freq);
  }
  if (counts.size === 0) throw new Error("no words");
  let total = 0;
  for (const f of counts.values()) total += f;
  const logp = new Map();
  let oov = Infinity;
  for (const [w, f] of counts) {
    const v = Math.log(f / total);
    logp.set(w, v);
    if (v < oov) oov = v;
  }
  return { logp, oovLogp: oov };
}

function trim(token) {
  const t = token.toLowerCase();
  const ch = [...t];
  let i = 0, j = ch.length;
  while (i < j && !LETTER.test(ch[i])) i++;
  while (j > i && !LETTER.test(ch[j - 1])) j--;
  return ch.slice(i, j).join("");
}

export function wordLogp(lex, token, oovPenalty = 0) {
  const key = trim(token);
  if (!key) return null;
  if (lex.logp.has(key)) return lex.logp.get(key);
  if (key.endsWith("'s") && lex.logp.has(key.slice(0, -2))) return lex.logp.get(key.slice(0, -2));
  const parts = key.replaceAll("/", "-").split("-").map(trim).filter((p) => p);
  if (parts.length > 1) return parts.reduce((s, p) => s + wordLogp(lex, p, oovPenalty), 0);
  return lex.oovLogp - oovPenalty;
}

export class BeamDecoder {
  /** chars: the model's alphabet (class i = chars[i-1], class 0 = blank). */
  constructor(chars, lexicon = null, { beamWidth = 16, alpha = 0, beta = 0, oovPenalty = 0, prune = -10 } = {}) {
    if (beamWidth < 1) throw new Error("beam width must be at least 1");
    if (alpha && !lexicon) throw new Error("a word-list weight above 0 needs a word list");
    if (lexicon && !chars.includes(SPACE)) throw new Error("word-list decoding needs the space character");
    this.chars = [...chars];
    this.lexicon = lexicon;
    this.cfg = { beamWidth, alpha, beta, oovPenalty, prune };
    this.cache = new Map();
  }

  wordScore(word) {
    if (!word) return 0;
    let s = this.cache.get(word);
    if (s === undefined) {
      const { alpha, beta, oovPenalty } = this.cfg;
      const lp = this.lexicon ? wordLogp(this.lexicon, word, oovPenalty) : null;
      s = beta + (lp !== null ? alpha * lp : 0);
      this.cache.set(word, s);
    }
    return s;
  }

  /** scores: (T x C) row-major model scores. Returns [[text, score], ...], best first. */
  search(scores, T, C) {
    const logp = logSoftmaxRows(scores, T, C);
    const { beamWidth, prune } = this.cfg;
    let beams = new Map([["", [0, NEG_INF]]]);
    const lm = new Map([["", 0]]);
    const lastWord = (text) => text.slice(text.lastIndexOf(SPACE) + 1);
    for (let t = 0; t < T; t++) {
      const o = t * C;
      let best = 0;
      for (let c = 1; c < C; c++) if (logp[o + c] > logp[o + best]) best = c;
      const cand = [];
      for (let k = 0; k < C; k++) if (k !== 0 && logp[o + k] >= prune) cand.push(k);
      if (best !== 0 && !cand.includes(best)) cand.push(best);
      const pBlank = logp[o];
      const nxt = new Map();
      for (const [text, [pb, pnb]] of beams) {
        const total = lse(pb, pnb);
        let cell = nxt.get(text);
        if (!cell) { cell = [NEG_INF, NEG_INF]; nxt.set(text, cell); }
        cell[0] = lse(cell[0], total + pBlank);
        const last = text.length ? text[text.length - 1] : null;
        for (const k of cand) {
          const ch = this.chars[k - 1];
          const p = logp[o + k];
          const nw = text + ch;
          if (!lm.has(nw)) lm.set(nw, lm.get(text) + (ch === SPACE ? this.wordScore(lastWord(text)) : 0));
          let ncell = nxt.get(nw);
          if (!ncell) { ncell = [NEG_INF, NEG_INF]; nxt.set(nw, ncell); }
          if (ch === last) {
            ncell[1] = lse(ncell[1], pb + p);
            cell[1] = lse(cell[1], pnb + p);
          } else {
            ncell[1] = lse(ncell[1], total + p);
          }
        }
      }
      // keep the beamWidth best (stable: ties keep insertion order, like heapq.nlargest)
      const ranked = [...nxt.entries()].map(([k, v], i) => [k, v, lse(v[0], v[1]) + lm.get(k), i]);
      ranked.sort((a, b) => (b[2] - a[2]) || (a[3] - b[3]));
      beams = new Map();
      for (const [k, v] of ranked.slice(0, beamWidth)) if (lse(v[0], v[1]) > NEG_INF) beams.set(k, v);
    }
    const final = [...beams.entries()].map(([t, [pb, pnb]]) => [t, lse(pb, pnb) + lm.get(t) + this.wordScore(lastWord(t))]);
    final.sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    return final;
  }

  decode(scores, T, C) {
    return T === 0 ? "" : this.search(scores, T, C)[0][0];
  }
}
