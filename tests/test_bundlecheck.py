"""js/bundle-check.mjs: how much onnxruntime-node adds to a Trilium build once trimmed to one
platform, and whether the trimmed copy still runs the exported model with the same answers.
The trim-rule test needs only `node`; the runtime tests need js/node_modules (cd js && npm ci);
the coexistence test also needs `npm i --no-save sherpa-onnx-node@2.0.3`. Elsewhere they skip."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from test_recognise_onnx import toy_model
from trilium_hwr.__main__ import main
from trilium_hwr.jscheck import b64, unb64

REPO = Path(__file__).resolve().parent.parent
CHECK = REPO / "js" / "bundle-check.mjs"
NODE = shutil.which("node")
NM = REPO / "js" / "node_modules"
HAS_RT = NODE is not None and (NM / "onnxruntime-node").exists() and (NM / "onnxruntime-common").exists()
needs_node = pytest.mark.skipif(NODE is None, reason="node not available")
needs_rt = pytest.mark.skipif(not HAS_RT, reason="node + js/node_modules (cd js && npm ci) not available")
needs_sherpa = pytest.mark.skipif(not (HAS_RT and (NM / "sherpa-onnx-node").exists()),
                                  reason="sherpa-onnx-node not installed (cd js && npm i --no-save sherpa-onnx-node@2.0.3)")


def _run(*args):
    return subprocess.run([NODE, str(CHECK), *map(str, args)], capture_output=True, text=True, timeout=600)


@needs_node
def test_trim_rule_keeps_the_binding_and_the_linked_runtime_only(tmp_path):
    """On a fake package: per platform, keep onnxruntime_binding.node + the library it links; the
    versioned dylib copy and the DirectML files are dropped; a missing runtime library is named."""
    root = tmp_path / "onnxruntime-node"
    layout = {
        "darwin/arm64": {"onnxruntime_binding.node": 3, "libonnxruntime.1.dylib": 50, "libonnxruntime.1.31.1.dylib": 50},
        "linux/x64": {"onnxruntime_binding.node": 4, "libonnxruntime.so.1": 40},
        "win32/x64": {"onnxruntime_binding.node": 2, "onnxruntime.dll": 30, "DirectML.dll": 20, "dxcompiler.dll": 10},
        "linux/arm64": {"onnxruntime_binding.node": 4},            # runtime library missing
    }
    for d, fs in layout.items():
        p = root / "bin" / "napi-v6" / d
        p.mkdir(parents=True)
        for name, n in fs.items():
            (p / name).write_bytes(b"x" * n)
    script = (f"import {{ trimPlan }} from {json.dumps(CHECK.as_uri())};"
              f"console.log(JSON.stringify(trimPlan({json.dumps(str(root))})));")
    r = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    plan = {f"{p['platform']}/{p['arch']}": p for p in json.loads(r.stdout)}

    def names(p, key):
        return sorted(f["rel"] for f in p[key])
    assert names(plan["darwin/arm64"], "kept") == ["libonnxruntime.1.dylib", "onnxruntime_binding.node"]
    assert names(plan["darwin/arm64"], "dropped") == ["libonnxruntime.1.31.1.dylib"]
    assert names(plan["linux/x64"], "dropped") == [] and plan["linux/x64"]["missing"] == []
    assert names(plan["win32/x64"], "kept") == ["onnxruntime.dll", "onnxruntime_binding.node"]
    assert names(plan["win32/x64"], "dropped") == ["DirectML.dll", "dxcompiler.dll"]
    assert plan["linux/arm64"]["missing"] == ["libonnxruntime.so.1"]


@needs_rt
def test_trimmed_copy_loads_and_matches_python(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["js-fixture", str(model), "--int8", "--out", str(tmp_path / "jsc")]) == 0
    r = _run(tmp_path / "jsc")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "trim plan" in r.stdout and "win32/x64" in r.stdout and "drop DirectML.dll" in r.stdout
    assert r.stdout.count("MATCH toy") == 2 and "TRIMMED COPY OK" in r.stdout
    assert "trilium-hwr-trim-" in r.stdout and "node_modules/onnxruntime-node/dist/index.js" in r.stdout
    assert "MISSING" not in r.stdout


@needs_rt
def test_trimmed_copy_reports_a_mismatch_and_usage_errors(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--out", str(out)]) == 0
    fx = json.loads((out / "toy.fixture.json").read_text())
    c = fx["cases"][2]
    s = unb64(c["scores"], c["scores_shape"]).copy()
    s[0, 0, :] = s[0, 0, ::-1] + 10.0           # a different best class, far outside atol
    c["scores"] = b64(s)
    (out / "toy.fixture.json").write_text(json.dumps(fx))
    r = _run(out)
    assert r.returncode == 1 and "MISMATCH toy.onnx  best-class flips 1/" in r.stdout and "TRIMMED COPY NOT OK" in r.stdout
    assert _run(tmp_path / "missing").returncode == 2
    assert _run(out, "--gpu").returncode == 2


@needs_sherpa
def test_trimmed_copy_runs_beside_sherpa_onnx_in_one_process(tmp_path):
    """Trilium desktop already ships sherpa-onnx-node with its own onnxruntime. Loaded before or
    after ours in the same process, both libraries map and the answers don't change (this
    platform only; on Linux the two have different sonames)."""
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["js-fixture", str(model), "--out", str(tmp_path / "jsc")]) == 0
    r = _run(tmp_path / "jsc", "--sherpa")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "== sherpa-onnx-node loaded first: OK" in r.stdout and "== sherpa-onnx-node loaded after: OK" in r.stdout
    assert r.stdout.count("MATCH toy.onnx") == 3
