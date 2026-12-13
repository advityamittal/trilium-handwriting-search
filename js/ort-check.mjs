// Does the exported recogniser give the same scores in JavaScript as in Python?
//
//   python -m trilium_hwr js-fixture models/run1/model.onnx --int8 --out js-check
//   cd js && npm ci && node ort-check.mjs ../js-check [--runs 10] [--backends node,web]
//
// For every <stem>.fixture.json in the folder: load <stem>.onnx in onnxruntime-node (what Trilium's
// Node server would use) and in onnxruntime-web (WebAssembly; what a browser or the standalone
// build would need), run every input, and compare with the scores Python's onnxruntime wrote:
// output shape, frames whose best class differs (greedy CTC decoding reads only the best class; a
// near-tie in Python's scores, top-2 margin <= atol, does not count), and the largest score
// difference. MATCH = right shapes and no best-class flips, so the decoded text is identical; a
// score difference above atol is printed as a NOTE beside it (int8 kernels differ between
// runtimes). Then time one forward pass per input (1 thread, median of --runs after 2 warm-ups) and
// print the install size of each runtime.
//
// Not the Trilium HandwritingProcessor (milestone 6, the author's piece): inputs are features Python
// computed; nothing here extracts features or decodes text. Exit code 0 = all match, 1 = mismatch.
import { readFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { performance } from 'node:perf_hooks';
import os from 'node:os';

const FORMAT = 'trilium-hwr-js-fixture/1';
const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

function parseArgs(argv) {
  const a = { dir: null, runs: 10, backends: ['node', 'web'], atol: 1e-3 };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--runs') a.runs = Number(argv[++i]);
    else if (k === '--backends') a.backends = argv[++i].split(',').map((s) => s.trim()).filter(Boolean);
    else if (k === '--atol') a.atol = Number(argv[++i]);
    else if (!a.dir && !k.startsWith('--')) a.dir = k;
    else throw new Error(`unknown argument ${k}`);
  }
  if (!a.dir) throw new Error('usage: node ort-check.mjs <fixture folder> [--runs N] [--backends node,web] [--atol X]');
  if (!(a.runs >= 1)) throw new Error('--runs must be 1 or more');
  for (const b of a.backends) if (b !== 'node' && b !== 'web') throw new Error(`unknown backend ${b} (node or web)`);
  return a;
}

export function fromB64(s) {
  const buf = Buffer.from(s, 'base64');
  // Copy into a fresh, aligned buffer: Float32Array needs a 4-byte-aligned offset.
  const out = new Float32Array(buf.length / 4);
  new Uint8Array(out.buffer).set(buf);
  return out;
}

// The same rule as trilium_hwr/jscheck.py compare().
export function compareCase(ref, refShape, got, gotShape, atol) {
  if (refShape.join(',') !== gotShape.join(',')) return { shapeOk: false, maxAbs: Infinity, flips: 0, frames: 0 };
  const [, frames, classes] = refShape;
  let maxAbs = 0;
  let flips = 0;
  for (let t = 0; t < frames; t++) {
    let r1 = -Infinity, r2 = -Infinity, rArg = 0, gBest = -Infinity, gArg = 0;
    for (let c = 0; c < classes; c++) {
      const r = ref[t * classes + c];
      const g = got[t * classes + c];
      const d = Math.abs(r - g);
      if (d > maxAbs || Number.isNaN(d)) maxAbs = Number.isNaN(d) ? Infinity : d;
      if (r > r1) { r2 = r1; r1 = r; rArg = c; } else if (r > r2) r2 = r;
      if (g > gBest) { gBest = g; gArg = c; }
    }
    if (rArg !== gArg && r1 - r2 > atol) flips++;
  }
  return { shapeOk: true, maxAbs, flips, frames };
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function dirBytes(p) {
  let total = 0;
  for (const e of readdirSync(p, { withFileTypes: true })) {
    const q = join(p, e.name);
    if (e.isDirectory()) total += dirBytes(q);
    else if (e.isFile()) total += statSync(q).size;
  }
  return total;
}

const MB = (b) => `${(b / 1e6).toFixed(1)} MB`;

async function loadBackend(name) {
  try {
    if (name === 'node') {
      const ort = require('onnxruntime-node');
      const make = (path) => ort.InferenceSession.create(path, {
        executionProviders: ['cpu'], intraOpNumThreads: 1, interOpNumThreads: 1,
      });
      return { ort, make, pkg: 'onnxruntime-node' };
    }
    const ort = await import('onnxruntime-web');
    ort.env.wasm.numThreads = 1;
    const make = (path) => ort.InferenceSession.create(readFileSync(path), { executionProviders: ['wasm'] });
    return { ort, make, pkg: 'onnxruntime-web' };
  } catch (e) {
    return { error: `${name}: cannot load (${e.code || e.message}); run npm ci in js/` };
  }
}

function pkgInfo(pkg) {
  try {
    // Some packages' "exports" hide package.json from require.resolve, so look in js/node_modules first.
    const local = join(here, 'node_modules', pkg, 'package.json');
    const pj = existsSync(local) ? local : require.resolve(`${pkg}/package.json`);
    const root = dirname(pj);
    const version = JSON.parse(readFileSync(pj, 'utf8')).version;
    const info = { version, bytes: dirBytes(root), parts: [] };
    if (pkg === 'onnxruntime-node') {
      const plat = join(root, 'bin', 'napi-v6', process.platform, process.arch);
      if (existsSync(plat)) info.parts.push(`this platform's binaries (bin/napi-v6/${process.platform}/${process.arch}) ${MB(dirBytes(plat))}`);
      const bin = join(root, 'bin', 'napi-v6');
      if (existsSync(bin)) {
        for (const p of readdirSync(bin)) {
          for (const arch of readdirSync(join(bin, p))) info.parts.push(`${p}/${arch} ${MB(dirBytes(join(bin, p, arch)))}`);
        }
      }
    } else {
      const dist = join(root, 'dist');
      for (const f of readdirSync(dist).filter((f) => f.endsWith('.wasm')).sort()) {
        info.parts.push(`${f} ${MB(statSync(join(dist, f)).size)}`);
      }
    }
    return info;
  } catch {
    return null;
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const dir = resolve(args.dir);
  const fixtures = readdirSync(dir).filter((f) => f.endsWith('.fixture.json')).sort();
  if (!fixtures.length) throw new Error(`no *.fixture.json in ${dir} (python -m trilium_hwr js-fixture ...)`);
  console.log(`trilium_hwr ort-check  node ${process.version}  ${process.platform}/${process.arch}  ${os.cpus().length} cpus  (${os.cpus()[0]?.model ?? '?'})`);
  let allOk = true;
  const backends = [];
  for (const b of args.backends) {
    const be = await loadBackend(b);
    if (be.error) { console.log(be.error); allOk = false; continue; }
    backends.push({ name: b, ...be });
  }
  for (const f of fixtures) {
    const fx = JSON.parse(readFileSync(join(dir, f), 'utf8'));
    if (fx.format !== FORMAT) throw new Error(`${f}: not a ${FORMAT} fixture`);
    const modelPath = join(dir, fx.model);
    console.log(`\n== ${fx.model}  ${MB(fx.model_bytes)}  (Python onnxruntime ${fx.python_onnxruntime}, trilium_hwr ${fx.trilium_hwr})`);
    console.log(`   inputs: ${fx.cases.length} -- ${fx.source}`);
    const cases = fx.cases.map((c) => ({ ...c, xs: fromB64(c.x), ref: fromB64(c.scores) }));
    for (const be of backends) {
      let session;
      const t0 = performance.now();
      try {
        session = await be.make(modelPath);
      } catch (e) {
        console.log(`   ${be.pkg}: FAILED to load the model: ${e.message}`);
        allOk = false;
        continue;
      }
      const loadMs = performance.now() - t0;
      let worst = 0, flips = 0, frames = 0, badShapes = [], failed = null;
      const timing = [];
      for (const c of cases) {
        const feed = { [fx.input]: new be.ort.Tensor('float32', c.xs, c.x_shape) };
        let out;
        try {
          out = (await session.run(feed))[fx.output];
        } catch (e) {
          failed = `${c.id}: ${e.message}`;
          break;
        }
        const r = compareCase(c.ref, c.scores_shape, out.data, out.dims.map(Number), args.atol);
        if (!r.shapeOk) { badShapes.push(c.id); continue; }
        worst = Math.max(worst, r.maxAbs);
        flips += r.flips;
        frames += r.frames;
        for (let i = 0; i < 2; i++) await session.run(feed);
        const ts = [];
        for (let i = 0; i < args.runs; i++) {
          const s = performance.now();
          await session.run(feed);
          ts.push(performance.now() - s);
        }
        timing.push([c.x_shape[1], median(ts)]);
      }
      if (session.release) await session.release();
      const ok = !failed && badShapes.length === 0 && flips === 0;
      allOk = allOk && ok;
      const v = pkgInfo(be.pkg)?.version ?? '?';
      if (failed) console.log(`   ${be.pkg} ${v}: FAILED on ${failed}`);
      else {
        console.log(`   ${be.pkg} ${v}: ${ok ? 'MATCH' : 'MISMATCH'}  max |diff| ${worst.toExponential(2)} (atol ${args.atol})  `
          + `best-class flips ${flips}/${frames} frames  shape errors ${badShapes.length ? badShapes.join(',') : 'none'}  load ${loadMs.toFixed(0)} ms`);
        if (ok && worst > args.atol) console.log(`     NOTE: scores differ by more than atol, but every frame's best class is the same (decoded text identical)`);
        timing.sort((a, b) => a[0] - b[0]);
        // At most 6 lengths, evenly spread from the shortest to the longest input.
        const n = timing.length;
        const picks = n <= 6 ? timing.map((_, i) => i) : [...new Set([0, 1, 2, 3, 4, 5].map((k) => Math.round((k * (n - 1)) / 5)))];
        const shown = picks.map((i) => timing[i]);
        console.log(`     median ms per line (1 thread, ${args.runs} runs): ` + shown.map(([t, ms]) => `T=${t}: ${ms.toFixed(2)}`).join('  '));
      }
    }
  }
  console.log('\ninstall size (node_modules):');
  for (const pkg of ['onnxruntime-node', 'onnxruntime-web', 'onnxruntime-common']) {
    const info = pkgInfo(pkg);
    if (!info) { console.log(`  ${pkg}: not installed`); continue; }
    console.log(`  ${pkg} ${info.version}: ${MB(info.bytes)}`);
    for (const p of info.parts) console.log(`    ${p}`);
  }
  console.log(`\n${allOk ? 'ALL MATCH' : 'NOT ALL MATCH'}`);
  return allOk ? 0 : 1;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then((code) => process.exit(code), (e) => { console.error(e.message); process.exit(2); });
}
