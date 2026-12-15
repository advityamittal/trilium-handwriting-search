// A Trilium handwriting note -> the text that would be stored as its OCR text.
// Dependency-free JavaScript ports of trilium_hwr/ink.py (parseInk, decodePoints), trilium_hwr/lines.py
// (groupLines = group_lines, groupLinesOrder = group_lines_order, groupLinesGeometric =
// group_lines_geometric, reorderLine = reorder_line) and trilium_hwr/recognise.py (recogniseNote), so
// the same note gives the same lines and the same text in Node as in Python (note-check.mjs on a
// js-fixture --notes folder). The line recogniser is passed in (recognise.mjs's LineRecogniser, or
// anything with the same shape), so this file needs no ONNX runtime. lines.py's docstring explains
// the grouping and its parameters; the defaults here are the same.

export const POSITION_SCALE = 10;
export const PRESSURE_SCALE = 255;

const isFiniteNumber = (v) => typeof v === "number" && Number.isFinite(v);

/** Trilium's decodePoints(): flat delta-encoded [x, y, pressure] triples -> points, or null when a
 *  value is not a finite number. */
export function decodePoints(encoded) {
  const pts = [];
  let cx = 0, cy = 0, cp = 0;
  for (let i = 0; i < encoded.length - 2; i += 3) {
    const dx = encoded[i], dy = encoded[i + 1], dp = encoded[i + 2];
    if (!isFiniteNumber(dx) || !isFiniteNumber(dy) || !isFiniteNumber(dp)) return null;
    cx += dx; cy += dy; cp += dp;
    pts.push([cx / POSITION_SCALE, cy / POSITION_SCALE, cp / PRESSURE_SCALE]);
  }
  return pts;
}

/** A note's saved content (string or parsed object) -> { version, layout, strokes, texts, images }.
 *  Each stroke: { points: [[x, y, pressure], ...], width, id, highlighter, color, group, at }.
 *  Unreadable strokes are skipped, as the client skips them. Throws on content that is not a note. */
export function parseInk(content) {
  const doc = typeof content === "string" ? JSON.parse(content) : content;
  if (!doc || typeof doc !== "object" || Array.isArray(doc) || !Array.isArray(doc.objects)) {
    throw new Error("no 'objects' list");
  }
  if (!Number.isInteger(doc.version)) throw new Error("no integer 'version'");
  const strokes = [], texts = [];
  let images = 0;
  for (const obj of doc.objects) {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) continue;
    const kind = obj.o;
    if (kind === "image") { images++; continue; }
    if (kind === "text") { if (typeof obj.html === "string") texts.push(obj.html); continue; }
    if (kind !== undefined && kind !== null) continue;   // an object type this reader does not know
    if (!Array.isArray(obj.p)) continue;
    const points = decodePoints(obj.p);
    if (!points || points.length === 0) continue;
    strokes.push({
      points,
      width: isFiniteNumber(obj.w) ? obj.w : 1.0,
      id: obj.id ?? null,
      highlighter: obj.t === "h",
      color: obj.c ?? null,
      group: obj.g ?? null,
      at: Number.isInteger(obj.at) ? obj.at : null,
    });
  }
  return { version: doc.version, layout: String(doc.layout ?? "infinite"), strokes, texts, images };
}

/** The strokes that can hold writing: highlighters are left out. */
export const penStrokes = (doc) => doc.strokes.filter((s) => !s.highlighter);

function bbox(s) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of s.points) {
    if (p[0] < x0) x0 = p[0];
    if (p[1] < y0) y0 = p[1];
    if (p[0] > x1) x1 = p[0];
    if (p[1] > y1) y1 = p[1];
  }
  return [x0, y0, x1, y1];
}

const strokeHeight = (s) => { const b = bbox(s); return b[3] - b[1]; };

/** The upper median (no averaging), as in lines.py. */
function median(values) {
  const v = [...values].sort((a, b) => a - b);
  return v[Math.floor(v.length / 2)];
}

export class Line {
  constructor() { this.strokes = []; this.top = Infinity; this.bottom = -Infinity; }
  add(s) {
    const [, y0, , y1] = bbox(s);
    this.strokes.push(s);
    this.top = Math.min(this.top, y0);
    this.bottom = Math.max(this.bottom, y1);
  }
  get height() { return Math.max(this.bottom - this.top, 1e-6); }
}

const lineOf = (strokes) => { const l = new Line(); for (const s of strokes) l.add(s); return l; };

// ---- group_lines_geometric: by height only (v0.6.0-v0.41.x default) ----

function mergeOverlapping(lines, minOverlap) {
  let merged = true;
  while (merged) {
    merged = false;
    lines.sort((a, b) => a.top - b.top);
    outer: for (let i = 0; i < lines.length; i++) {
      const a = lines[i];
      for (const b of lines.slice(i + 1)) {
        const overlap = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        if (overlap > 0 && overlap / Math.min(a.height, b.height) >= minOverlap) {
          for (const s of b.strokes) a.add(s);
          lines.splice(lines.indexOf(b), 1);
          merged = true;
          break outer;
        }
      }
    }
  }
  return lines;
}

export function groupLinesGeometric(strokes, { minOverlap = 0.5, smallMark = 0.35, attachDistance = 0.8,
  mergeOverlap = 0.35 } = {}) {
  if (strokes.length === 0) return [];
  const order = new Map(strokes.map((s, i) => [s, i]));
  const typical = strokes.map((s) => Math.max(strokeHeight(s), 1e-6)).sort((a, b) => a - b)[Math.floor(strokes.length / 2)];
  const big = strokes.filter((s) => strokeHeight(s) >= smallMark * typical);
  const small = strokes.filter((s) => strokeHeight(s) < smallMark * typical);
  const mid = (s) => { const b = bbox(s); return (b[1] + b[3]) / 2; };
  let lines = [];
  for (const s of [...big].sort((a, b) => mid(a) - mid(b))) {
    let best = null, bestOverlap = 0;
    const [, y0, , y1] = bbox(s);
    for (const line of lines) {
      const overlap = Math.min(y1, line.bottom) - Math.max(y0, line.top);
      const share = overlap / Math.max(y1 - y0, 1e-6);
      if (share >= minOverlap && share > bestOverlap) { best = line; bestOverlap = share; }
    }
    if (best === null) { best = new Line(); lines.push(best); }
    best.add(s);
  }
  lines = mergeOverlapping(lines, mergeOverlap);
  for (const s of small) {
    const [, y0, , y1] = bbox(s);
    const m = (y0 + y1) / 2;
    let best = null, bestDist = Infinity;
    for (const line of lines) {
      const dist = line.top <= m && m <= line.bottom ? 0 : Math.min(Math.abs(m - line.top), Math.abs(m - line.bottom));
      if (dist <= attachDistance * line.height && dist < bestDist) { best = line; bestDist = dist; }
    }
    if (best === null) { best = new Line(); lines.push(best); }
    best.add(s);
  }
  for (const line of lines) line.strokes.sort((a, b) => order.get(a) - order.get(b));
  lines.sort((a, b) => (a.top + a.bottom) / 2 - (b.top + b.bottom) / 2);
  return lines;
}

// ---- group_lines_order: step 1, writing order ----

function orderGroups(strokes, { back = 3.0, down = 0.4, up = 1.0, recent = 6, sideDy = 1.8, sideXov = 0.15,
  orphanStrokes = 3, smallMark = 0.35 } = {}) {
  const n = strokes.length;
  if (n === 0) return [];
  const info = strokes.map((s) => {   // x0, x1, y0, y1, median y
    const [x0, y0, x1, y1] = bbox(s);
    return [x0, x1, y0, y1, median(s.points.map((p) => p[1]))];
  });
  const hts = info.map((b) => b[3] - b[2]);
  const t0 = Math.max(median(hts), 1e-6);
  const big = hts.map((h) => h >= smallMark * t0);
  const bigH = hts.filter((h, i) => big[i]);
  const T = bigH.length ? Math.max(median(bigH), 1e-6) : t0;
  let walk = [...Array(n).keys()].filter((i) => big[i]);
  if (walk.length === 0) walk = [...Array(n).keys()];
  const inWalk = new Set(walk);
  const held = [...Array(n).keys()].filter((i) => !inWalk.has(i));

  // 1. walk the big strokes in writing order
  const pieces = [[walk[0]]];
  let right = info[walk[0]][1];
  for (const i of walk.slice(1)) {
    const [x0, x1, , , m] = info[i];
    const cur = pieces[pieces.length - 1];
    let bigs = cur.filter((j) => big[j]).slice(-recent);
    if (bigs.length === 0) bigs = cur.slice(-recent);
    const lm = median(bigs.map((j) => info[j][4]));
    const jumped = big[i] && x0 < right - back * T;
    if (jumped && (m > lm + down * T || (up !== null && m < lm - up * T))) { pieces.push([i]); right = x1; }
    else { cur.push(i); right = Math.max(right, x1); }
  }

  // 2. small strokes go to a writing-order neighbour's line, the one at the closer height
  if (held.length) {
    const pieceOf = new Map();
    pieces.forEach((p, k) => p.forEach((j) => pieceOf.set(j, k)));
    const mids = pieces.map((p) => median(p.map((j) => info[j][4])));
    for (const i of held) {
      let lo = 0, hi = walk.length;   // bisect_left
      while (lo < hi) { const mid = (lo + hi) >> 1; if (walk[mid] < i) lo = mid + 1; else hi = mid; }
      const cands = [...new Set([lo - 1, lo].filter((q) => q >= 0 && q < walk.length).map((q) => pieceOf.get(walk[q])))]
        .sort((a, b) => a - b);
      let k = cands[0];
      for (const c of cands) if (Math.abs(mids[c] - info[i][4]) < Math.abs(mids[k] - info[i][4])) k = c;
      pieces[k].push(i);
    }
  }

  const extent = (p) => [Math.min(...p.map((j) => info[j][0])), Math.max(...p.map((j) => info[j][1])),
    median(p.map((j) => info[j][4]))];

  // 3a. pieces side by side at a similar height join
  let changed = true;
  while (changed && pieces.length > 1) {
    changed = false;
    outer: for (const a of pieces) {
      const [ax0, ax1, am] = extent(a);
      for (let bi = 0; bi < pieces.length; bi++) {
        const b = pieces[bi];
        if (b === a) continue;
        const [bx0, bx1, bm] = extent(b);
        const overlap = Math.min(ax1, bx1) - Math.max(ax0, bx0);
        if (overlap <= sideXov * Math.min(ax1 - ax0, bx1 - bx0) && Math.abs(am - bm) <= sideDy * T) {
          a.push(...b);
          pieces.splice(bi, 1);
          changed = true;
          break outer;
        }
      }
    }
  }
  // 3b. tiny pieces fold into the line at the nearest height
  changed = true;
  while (changed && pieces.length > 1) {
    changed = false;
    for (const p of [...pieces].sort((a, b) => a.length - b.length)) {
      if (p.length > orphanStrokes) break;
      const pm = extent(p)[2];
      let target = null;
      for (const q of pieces) {
        if (q !== p && (target === null || Math.abs(extent(q)[2] - pm) < Math.abs(extent(target)[2] - pm))) target = q;
      }
      target.push(...p);
      pieces.splice(pieces.indexOf(p), 1);
      changed = true;
      break;
    }
  }

  const groups = pieces.map((p) => [extent(p)[2], [...p].sort((a, b) => a - b)]);
  groups.sort((a, b) => a[0] - b[0]);
  return groups.map(([, g]) => g);
}

/** Step 1 alone (writing order + side join + orphan fold): `recognise --grouping order`. */
export function groupLinesOrder(strokes, opts = {}) {
  return orderGroups(strokes, opts).map((g) => lineOf(g.map((j) => strokes[j])));
}

// ---- group_lines: the default since v0.42.0 ----

/** Writing order, except a stroke starting more than k x T left of the line's furthest x so far
 *  (T = median stroke height in this line) goes back in at its x position. */
export function reorderLine(strokes, k = 4.0) {
  if (strokes.length === 0) return [];
  const T = median(strokes.map(strokeHeight));
  const out = [];
  let reach = -Infinity;
  for (const s of strokes) {
    const [x0, , x1] = bbox(s);
    if (x0 < reach - k * T) {
      let pos = out.findIndex((o) => bbox(o)[0] > x0);
      if (pos < 0) pos = out.length;
      out.splice(pos, 0, s);
    } else {
      out.push(s);
      reach = Math.max(reach, x1);
    }
  }
  return out;
}

/** Writing-order seeds, geometry's final say, in-line reorder (lines.py, steps 1-3). */
export function groupLines(strokes, { keep = 2.0, win = 4.0, far = 1.0, minSeed = 5, rounds = 2, reorder = 4.0,
  smallMark = 0.35, ...orderOpts } = {}) {
  const n = strokes.length;
  if (n === 0) return [];
  const info = strokes.map((s) => {   // x centre, median y, height
    const [x0, y0, x1, y1] = bbox(s);
    return [(x0 + x1) / 2, median(s.points.map((p) => p[1])), y1 - y0];
  });
  const t0 = Math.max(median(info.map((b) => b[2])), 1e-6);
  const big = info.map((b) => b[2] >= smallMark * t0);
  const bigH = info.filter((b, i) => big[i]).map((b) => b[2]);
  const T = bigH.length ? Math.max(median(bigH), 1e-6) : t0;
  let groups = orderGroups(strokes, { smallMark, ...orderOpts });

  // median height of a line's big strokes within win x T of cx (not `leaveOut`), and the extra
  // cost when it has none there: its overall median plus far x T
  const local = (points, overall, cx, leaveOut) => {
    const near = points.filter(([x, , j]) => Math.abs(x - cx) <= win * T && j !== leaveOut).map(([, my]) => my);
    return near.length ? [median(near), 0] : [overall, far * T];
  };

  for (let r = 0; r < rounds; r++) {
    const seeds = [];   // [stroke indices, [[x centre, median y, index] of its big strokes], overall median]
    for (const g of groups) {
      const points = g.filter((j) => big[j]).map((j) => [info[j][0], info[j][1], j]);
      if (points.length >= minSeed) seeds.push([g, points, median(points.map((p) => p[1]))]);
    }
    if (seeds.length === 0) break;
    const seedOf = new Map();
    seeds.forEach(([g], k) => g.forEach((j) => seedOf.set(j, k)));
    const next = seeds.map(() => []);
    for (let j = 0; j < n; j++) {
      const [cx, my] = info[j];
      const k0 = seedOf.has(j) ? seedOf.get(j) : null;
      if (k0 !== null) {
        const [lm, extra] = local(seeds[k0][1], seeds[k0][2], cx, j);
        if (Math.abs(lm - my) + extra <= keep * T) { next[k0].push(j); continue; }
      }
      let best = 0, bestD = null;
      seeds.forEach(([, points, overall], k) => {
        const [lm, extra] = local(points, overall, cx, k === k0 ? j : null);
        const d = Math.abs(lm - my) + extra;
        if (bestD === null || d < bestD) { best = k; bestD = d; }
      });
      next[best].push(j);
    }
    groups = next.filter((g) => g.length);
  }

  const ordered = groups.map((g) => [median(g.map((j) => info[j][1])), g]);
  ordered.sort((a, b) => a[0] - b[0]);
  return ordered.map(([, g]) => lineOf(reorderLine(g.map((j) => strokes[j]), reorder)));
}

export const GROUPINGS = { robust: groupLines, order: groupLinesOrder, geometric: groupLinesGeometric };

/** Whole note -> { text, confidence, lines: [{ text, strokes, error, confidence, frames }], textBoxes, images },
 *  as recognise.py's recognise_note: pen strokes (no highlighters) -> lines (top to bottom) ->
 *  `recogniser.recogniseLine` (async or not; takes the line's strokes) -> whitespace collapsed ->
 *  non-empty lines joined with newlines. A line that throws is kept as an empty line with its error, so
 *  one bad line never loses the rest of the note. With a recogniser that has `recogniseLineWithConfidence`
 *  (recognise.mjs's LineRecogniser), each line carries the model's confidence and `confidence` is the note's:
 *  the mean over all its lines' output frames (null if none). `group`: groupLines (default),
 *  groupLinesOrder or groupLinesGeometric. */
export async function recogniseNote(content, recogniser, { group = groupLines } = {}) {
  const doc = parseInk(content);
  const scored = typeof recogniser.recogniseLineWithConfidence === "function";
  const lines = [];
  for (const line of group(penStrokes(doc))) {
    let text = "", error = null, confidence = null, frames = 0;
    try {
      let raw;
      if (scored) ({ text: raw, confidence, frames } = await recogniser.recogniseLineWithConfidence(line.strokes));
      else raw = await recogniser.recogniseLine(line.strokes);
      text = String(raw).split(/\s+/).filter(Boolean).join(" ");
    } catch (e) {
      error = `${e?.name ?? "Error"}: ${e?.message ?? e}`.slice(0, 300);
      confidence = null;
      frames = 0;
    }
    lines.push({ text, strokes: line.strokes.length, error, confidence, frames });
  }
  return { text: lines.filter((l) => l.text).map((l) => l.text).join("\n"), confidence: noteConfidence(lines),
    lines, textBoxes: doc.texts.length, images: doc.images };
}

/** recognise.py's NoteText.confidence: lines' confidences weighted by their frames; null if none. */
export function noteConfidence(lines) {
  let sum = 0, frames = 0;
  for (const l of lines) {
    if (l.confidence === null || l.confidence === undefined || !(l.frames > 0)) continue;
    sum += l.confidence * l.frames;
    frames += l.frames;
  }
  return frames ? sum / frames : null;
}

/** For the parity checks: how far a JavaScript confidence is from Python's (Infinity if only one is null). */
export const CONFIDENCE_TOLERANCE = 1e-4;
export function confidenceDiff(js, py) {
  if (js === null || js === undefined || py === null || py === undefined) return (js ?? null) === (py ?? null) ? 0 : Infinity;
  return Math.abs(js - py);
}
