// How much would onnxruntime-node add to a Trilium build, and does a trimmed copy still run the model?
//
//   python -m trilium_hwr js-fixture models/run1/model.onnx --int8 --out js-check
//   cd js && npm ci && node bundle-check.mjs ../js-check [--sherpa]
//
// 1. Trim plan, every platform in the installed onnxruntime-node: keep the N-API binding and the one
//    runtime library the binding links by name; drop the rest. Prints kept and dropped bytes per
//    platform plus the JavaScript the runtime needs (onnxruntime-node dist/*.js + onnxruntime-common
//    dist/cjs/**/*.js). This is the shape of Trilium's own trimBetterSqlite3() / copySherpaOnnx()
//    in apps/desktop/scripts/build.ts (integration-notes.md, "How a model ships in Trilium").
// 2. This platform only: copy exactly the kept files into a fresh temporary node_modules, load the
//    model from there in a separate Node process (CPU execution provider, 1 thread) and compare every
//    fixture input with Python's scores (same rule as ort-check.mjs). On Linux the child also reads
//    /proc/self/maps to show which libonnxruntime file the process really mapped.
// 3. --sherpa: Trilium desktop already loads sherpa-onnx-node (local meeting transcription), which
//    carries its own onnxruntime. Run step 2 twice more with sherpa-onnx-node loaded before and
//    after onnxruntime-node in the same process (npm i --no-save sherpa-onnx-node@2.0.4 first).
//
// Why these files (read 2026-12-11 from onnxruntime-node 1.31.1's binaries with readelf, llvm-objdump
// and pefile): the binding's only onnxruntime dependency is libonnxruntime.so.1 (Linux, DT_NEEDED,
// RUNPATH $ORIGIN/), @rpath/libonnxruntime.1.dylib (macOS; libonnxruntime.1.31.1.dylib is a
// byte-identical second copy nothing links), onnxruntime.dll (Windows). On Windows onnxruntime.dll
// delay-loads DirectML.dll and only LoadLibrary()s dxcompiler.dll for the DirectML provider, so a
// CPU-only session should not need either: that part is read from the import tables, UNCHECKED on
// a real Windows machine (this script can only load the platform it runs on).
//
// A measurement tool, not Trilium code: the build change itself belongs to the Trilium PR (the author's).
// Exit code 0 = trimmed copy matches, 1 = mismatch or failed load, 2 = usage error.
import { readFileSync, readdirSync, statSync, existsSync, mkdirSync, copyFileSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join, dirname, resolve, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';
import os from 'node:os';

const here = dirname(fileURLToPath(import.meta.url));
const MB = (b) => `${(b / 1e6).toFixed(1)} MB`;

// The runtime library each platform's binding links by name (see the header for how it was read).
export const RUNTIME_LIB = { linux: 'libonnxruntime.so.1', darwin: 'libonnxruntime.1.dylib', win32: 'onnxruntime.dll' };
export const BINDING = 'onnxruntime_binding.node';

const WHY = {
  'libonnxruntime.1.31.1.dylib': 'second copy of libonnxruntime.1.dylib; the binding links only @rpath/libonnxruntime.1.dylib',
  'DirectML.dll': 'DirectML GPU provider; delay-loaded by onnxruntime.dll, not needed for CPU (UNCHECKED on Windows)',
  'dxcompiler.dll': 'shader compiler for the DirectML provider; loaded on demand (UNCHECKED on Windows)',
};

function files(p, base = p) {
  const out = [];
  for (const e of readdirSync(p, { withFileTypes: true })) {
    const q = join(p, e.name);
    if (e.isDirectory()) out.push(...files(q, base));
    else if (e.isFile()) out.push({ rel: relative(base, q), bytes: statSync(q).size });
  }
  return out.sort((a, b) => a.rel.localeCompare(b.rel));
}

const sum = (fs) => fs.reduce((s, f) => s + f.bytes, 0);

function pkgRoot(name, from = here) {
  const p = join(from, 'node_modules', name);
  if (!existsSync(join(p, 'package.json'))) throw new Error(`${name} not found in ${from}/node_modules (cd js && npm ci)`);
  return p;
}

// The JavaScript a CommonJS require('onnxruntime-node') executes: no source maps, no typings, no
// TypeScript sources, no ESM copy of onnxruntime-common. Nested package.json files stay: without
// dist/cjs/package.json ({"type": "commonjs"}) Node reads onnxruntime-common's CommonJS build as
// an ES module and the require fails (found by this script's first run, 2026-12-11).
export function jsFiles(nodeRoot, commonRoot) {
  const keepJs = (f) => f.rel.endsWith('.js') || f.rel.split(/[\\/]/).pop() === 'package.json';
  return [
    { pkg: 'onnxruntime-node', root: nodeRoot, files: [{ rel: 'package.json', bytes: statSync(join(nodeRoot, 'package.json')).size },
      ...files(join(nodeRoot, 'dist')).filter(keepJs).map((f) => ({ ...f, rel: join('dist', f.rel) }))] },
    { pkg: 'onnxruntime-common', root: commonRoot, files: [{ rel: 'package.json', bytes: statSync(join(commonRoot, 'package.json')).size },
      ...files(join(commonRoot, 'dist', 'cjs')).filter(keepJs).map((f) => ({ ...f, rel: join('dist', 'cjs', f.rel) }))] },
  ];
}

export function trimPlan(nodeRoot) {
  const bin = join(nodeRoot, 'bin', 'napi-v6');
  const plan = [];
  for (const platform of readdirSync(bin).sort()) {
    for (const arch of readdirSync(join(bin, platform)).sort()) {
      const all = files(join(bin, platform, arch));
      const want = [BINDING, RUNTIME_LIB[platform]];
      const kept = all.filter((f) => want.includes(f.rel));
      const missing = want.filter((w) => !kept.some((f) => f.rel === w));
      const dropped = all.filter((f) => !want.includes(f.rel));
      plan.push({ platform, arch, dir: join('bin', 'napi-v6', platform, arch), all, kept, dropped, missing });
    }
  }
  return plan;
}

function copyInto(dest, root, rels) {
  for (const rel of rels) {
    mkdirSync(dirname(join(dest, rel)), { recursive: true });
    copyFileSync(join(root, rel), join(dest, rel));
  }
}

// The child: loads onnxruntime-node from the trimmed node_modules it sits next to, optionally with
// sherpa-onnx-node loaded before or after, and compares every fixture with Python's scores.
const CHILD = `
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';
const [, , fixtureDir, ortCheck, sherpaFrom, sherpaWhen] = process.argv;
const { compareCase, fromB64 } = await import(ortCheck);
const require = createRequire(import.meta.url);
const loadSherpa = () => { createRequire(join(sherpaFrom, 'x.js'))('sherpa-onnx-node'); console.log('sherpa-onnx-node loaded'); };
if (sherpaWhen === 'before') loadSherpa();
const ort = require('onnxruntime-node');
console.log('onnxruntime-node from ' + require.resolve('onnxruntime-node'));
if (sherpaWhen === 'after') loadSherpa();
let ok = true;
for (const f of readdirSync(fixtureDir).filter((f) => f.endsWith('.fixture.json')).sort()) {
  const fx = JSON.parse(readFileSync(join(fixtureDir, f), 'utf8'));
  const s = await ort.InferenceSession.create(join(fixtureDir, fx.model), { executionProviders: ['cpu'], intraOpNumThreads: 1, interOpNumThreads: 1 });
  let flips = 0, frames = 0, worst = 0, bad = 0;
  for (const c of fx.cases) {
    const out = (await s.run({ [fx.input]: new ort.Tensor('float32', fromB64(c.x), c.x_shape) }))[fx.output];
    const r = compareCase(fromB64(c.scores), c.scores_shape, out.data, out.dims.map(Number), 1e-3);
    if (!r.shapeOk) { bad++; continue; }
    flips += r.flips; frames += r.frames; worst = Math.max(worst, r.maxAbs);
  }
  const m = bad === 0 && flips === 0;
  ok = ok && m;
  console.log((m ? 'MATCH ' : 'MISMATCH ') + fx.model + '  best-class flips ' + flips + '/' + frames + '  max |diff| ' + worst.toExponential(2) + '  shape errors ' + bad);
}
if (process.platform === 'linux') {
  const libs = [...new Set(readFileSync('/proc/self/maps', 'utf8').split('\\n').map((l) => l.trim().split(/\\s+/).slice(5).join(' ')).filter((p) => /libonnxruntime/.test(p)))];
  for (const p of libs) console.log('mapped ' + p);
}
process.exit(ok ? 0 : 1);
`;

function runChild(tmp, fixtureDir, sherpaFrom, when) {
  const child = join(tmp, 'child.mjs');
  writeFileSync(child, CHILD);
  const r = spawnSync(process.execPath, [child, fixtureDir, pathToFileURL(join(here, 'ort-check.mjs')).href, sherpaFrom ?? '', when ?? ''],
    { cwd: tmp, encoding: 'utf8', timeout: 300000, env: { ...process.env, NODE_PATH: '' } });
  return { code: r.status, out: (r.stdout || '') + (r.stderr || '') };
}

function parseArgs(argv) {
  const a = { dir: null, sherpa: false, keep: false };
  for (const k of argv) {
    if (k === '--sherpa') a.sherpa = true;
    else if (k === '--keep') a.keep = true;
    else if (!a.dir && !k.startsWith('--')) a.dir = k;
    else throw new Error(`unknown argument ${k}`);
  }
  if (!a.dir) throw new Error('usage: node bundle-check.mjs <fixture folder> [--sherpa] [--keep]');
  if (!existsSync(a.dir) || !readdirSync(a.dir).some((f) => f.endsWith('.fixture.json'))) {
    throw new Error(`no *.fixture.json in ${a.dir} (python -m trilium_hwr js-fixture ...)`);
  }
  return a;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const nodeRoot = pkgRoot('onnxruntime-node');
  const commonRoot = pkgRoot('onnxruntime-common');
  const version = JSON.parse(readFileSync(join(nodeRoot, 'package.json'), 'utf8')).version;
  console.log(`trilium_hwr bundle-check  onnxruntime-node ${version}  node ${process.version}  ${process.platform}/${process.arch}`);

  const js = jsFiles(nodeRoot, commonRoot);
  const jsBytes = js.reduce((s, p) => s + sum(p.files), 0);
  console.log(`\ntrim plan (keep the binding + the runtime library it links; JavaScript ${MB(jsBytes)} on every platform):`);
  const plan = trimPlan(nodeRoot);
  let planOk = true;
  for (const p of plan) {
    const kept = sum(p.kept);
    console.log(`  ${p.platform}/${p.arch}: ${MB(sum(p.all))} in the package -> keep ${MB(kept)} (${p.kept.map((f) => `${f.rel} ${MB(f.bytes)}`).join(', ')}) + JS = ${MB(kept + jsBytes)}`);
    for (const f of p.dropped) console.log(`      drop ${f.rel} ${MB(f.bytes)}${WHY[f.rel] ? ` -- ${WHY[f.rel]}` : ''}`);
    if (p.missing.length) { console.log(`      MISSING ${p.missing.join(', ')}: the trim rule no longer fits this version`); planOk = false; }
  }

  const host = plan.find((p) => p.platform === process.platform && p.arch === process.arch);
  if (!host) { console.log(`\nno binaries for ${process.platform}/${process.arch} in onnxruntime-node ${version}`); return 1; }
  const tmp = mkdtempSync(join(os.tmpdir(), 'trilium-hwr-trim-'));
  let ok = planOk;
  try {
    const nm = join(tmp, 'node_modules');
    copyInto(join(nm, 'onnxruntime-node'), nodeRoot, [...js[0].files.map((f) => f.rel), ...host.kept.map((f) => join(host.dir, f.rel))]);
    copyInto(join(nm, 'onnxruntime-common'), commonRoot, js[1].files.map((f) => f.rel));
    const copied = sum(files(nm));
    console.log(`\ntrimmed copy for this platform: ${MB(copied)} (${files(nm).length} files) in ${nm}`);
    const fixtureDir = resolve(args.dir);
    const runs = [['trimmed copy alone', null, null]];
    if (args.sherpa) {
      let sherpaOk = true;
      try { pkgRoot('sherpa-onnx-node'); } catch { sherpaOk = false; }
      if (!sherpaOk) { console.log('NOTE --sherpa: sherpa-onnx-node not installed (cd js && npm i --no-save sherpa-onnx-node@2.0.4); skipped'); ok = false; }
      else runs.push(['sherpa-onnx-node loaded first', here, 'before'], ['sherpa-onnx-node loaded after', here, 'after']);
    }
    for (const [label, from, when] of runs) {
      const r = runChild(tmp, fixtureDir, from, when);
      console.log(`\n== ${label}: ${r.code === 0 ? 'OK' : `FAILED (exit ${r.code})`}`);
      for (const line of r.out.trim().split('\n')) console.log(`   ${line}`);
      ok = ok && r.code === 0;
    }
  } finally {
    if (!args.keep) rmSync(tmp, { recursive: true, force: true });
  }
  console.log(`\n${ok ? 'TRIMMED COPY OK' : 'TRIMMED COPY NOT OK'}`);
  return ok ? 0 : 1;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then((code) => process.exit(code), (e) => { console.error(e.message); process.exit(2); });
}
