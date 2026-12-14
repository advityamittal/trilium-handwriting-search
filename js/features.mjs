// Stroke features for the recogniser: a dependency-free JavaScript port of trilium_hwr/features.py,
// giving the same float32 rows bit for bit (checked by e2e-check.mjs on a js-fixture --notes folder).
// One row per point: (dx, dy, pen_up). Each stroke is resampled to points `step` line-heights apart
// (Trilium keeps no per-point timing, so spacing-based resampling makes ink from any source look
// alike), coordinates are divided by the line's height, and pen_up = 1 on the first point of every
// stroke after the first.

export const DEFAULT_STEP = 0.05;

/** points: [[x, y], ...] -> points along the polyline every `step` of arc length, both ends kept. */
export function resample(points, step) {
  if (!(step > 0)) throw new Error("step must be positive");
  if (points.length < 2) return points.slice();
  const out = [points[0]];
  let carried = 0;
  for (let i = 0; i + 1 < points.length; i++) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[i + 1];
    const seg = Math.hypot(x1 - x0, y1 - y0);
    if (seg === 0) continue;
    let pos = step - carried;
    while (pos <= seg) {
      const t = pos / seg;
      out.push([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]);
      pos += step;
    }
    carried = seg - (pos - step);
  }
  const last = out[out.length - 1];
  const end = points[points.length - 1];
  if (last[0] !== end[0] || last[1] !== end[1]) out.push(end);
  return out;
}

/** One text line's strokes in writing order -> { data: Float32Array (n x 3, row-major), n }.
 *  A stroke is a list of [x, y, (pressure)] points, or an object with such a `points` list
 *  (what note.mjs's parseInk and groupLines give). */
export function lineFeatures(strokes, step = DEFAULT_STEP) {
  strokes = strokes.map((s) => (Array.isArray(s) ? s : s.points)).filter((s) => s.length > 0);
  if (strokes.length === 0) return { data: new Float32Array(0), n: 0 };
  let minX = Infinity, minY = Infinity, maxY = -Infinity;
  for (const s of strokes) for (const p of s) {
    if (p[0] < minX) minX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  const h = Math.max(maxY - minY, 1e-6);
  const rows = [];
  let prev = null;
  strokes.forEach((s, i) => {
    const pts = resample(s.map((p) => [(p[0] - minX) / h, (p[1] - minY) / h]), step);
    pts.forEach(([x, y], j) => {
      const dx = prev === null ? 0 : x - prev[0];
      const dy = prev === null ? 0 : y - prev[1];
      rows.push(dx, dy, j === 0 && i > 0 ? 1 : 0);
      prev = [x, y];
    });
  });
  return { data: Float32Array.from(rows), n: rows.length / 3 };
}
