"""v0.43.0: the whole recogniser in JavaScript (js/features.mjs, js/note.mjs, js/recognise.mjs), checked
against Python with `js-fixture --notes` + js/e2e-check.mjs + js/note-check.mjs. The Node tests run only
where `node` (and, for the model, js/node_modules: cd js && npm ci) exist; elsewhere they skip."""
import json
import random
import shutil
import statistics
import subprocess
from pathlib import Path

import numpy as np
import pytest

from trilium_hwr.__main__ import main
from trilium_hwr.ink import Stroke, build_note, parse_ink
from trilium_hwr.jscheck import LINES_FORMAT, NOTES_FORMAT, form_pages, page_strokes

REPO = Path(__file__).resolve().parent.parent
JS = REPO / "js"
HAS_NODE = shutil.which("node") is not None
HAS_NODE_RT = HAS_NODE and (JS / "node_modules" / "onnxruntime-node").exists() \
    and (JS / "node_modules" / "onnxruntime-web").exists()
needs_node = pytest.mark.skipif(not HAS_NODE, reason="node not available")
needs_node_rt = pytest.mark.skipif(not HAS_NODE_RT, reason="node + js/node_modules (cd js && npm ci) not available")


def line(n_strokes, x0=0.0, y0=0.0, h=10.0):
    return [[(x0 + 6.0 * k, y0, 0.5), (x0 + 6.0 * k + 2.0, y0 + h, 0.5)] for k in range(n_strokes)]


def test_page_strokes_scales_stacks_and_left_aligns():
    lines = [line(3, x0=50.0, y0=7.0, h=10.0), line(2, x0=-4.0, y0=100.0, h=20.0), line(4, x0=9.0, y0=3.0, h=10.0)]
    page = page_strokes(lines, pitch=1.25)
    assert len(page) == 9
    k = 60.0 / 10.0                                          # median line height 10 -> 60 units
    rows = [page[:3], page[3:5], page[5:]]
    for i, row in enumerate(rows):
        assert min(p[0] for s in row for p in s) == 0.0
        assert min(p[1] for s in row for p in s) == pytest.approx(i * 1.25 * 60.0)
    assert max(p[1] for s in rows[1] for p in s) - min(p[1] for s in rows[1] for p in s) == pytest.approx(20.0 * k)
    assert page[0][0][2] == 0.5
    assert page_strokes([[[(0.0, 0.0), (1.0, 2.0)]]])[0][0][2] == 0.5    # points without pressure get 0.5


def test_page_strokes_late_moves_that_share_to_the_end_in_order():
    lines = [line(25, y0=0.0), line(25, y0=0.0)]
    as_written = page_strokes(lines)
    late = page_strokes(lines, late=0.1, seed=3)
    moved = sorted(random.Random(3).sample(range(50), 5))
    assert late[-5:] == [as_written[j] for j in moved]
    assert late[:-5] == [s for j, s in enumerate(as_written) if j not in set(moved)]
    assert page_strokes(lines, late=0.1, seed=3) == late and page_strokes(lines, late=0.01) == as_written  # int(0.5) = 0


def test_form_pages_as_written_and_late_seeded_by_the_form():
    forms = [("f1", [line(30), line(30)]), ("f2", [line(30)])]
    pages = form_pages(forms)
    assert [t for t, _ in pages] == ["f1", "f1 (2% late)", "f2", "f2 (2% late)"]
    assert pages[0][1] == build_note(page_strokes(forms[0][1]))
    assert pages[1][1] != pages[0][1] and pages[1][1] == form_pages(forms)[1][1]
    assert len(parse_ink(pages[1][1]).strokes) == 60
    assert [t for t, _ in form_pages(forms, late=0)] == ["f1", "f2"]


onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from test_jscheck import make_decoder, write_lexicon  # noqa: E402
from test_recognise_onnx import toy_model  # noqa: E402


def small_model(path):
    """The real recogniser's graph (conv + BiLSTM + CTC), untrained: varied scores, 15 classes."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    from trilium_hwr.charset import Charset
    from trilium_hwr.model import build_small
    from trilium_hwr.train import export_onnx
    torch.manual_seed(0)
    cs = Charset(" aeilnorst'-,dh")
    return export_onnx(build_small(cs.num_classes).eval(), cs, path)


def test_cli_notes_fixtures_hold_what_python_gives(tmp_path, capsys):
    from trilium_hwr.features import line_features
    from trilium_hwr.lines import group_lines_geometric
    from trilium_hwr.onnx_model import OnnxCtcLine
    from trilium_hwr.recognise import recognise_note
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--int8", "--out", str(out), "--notes", "--limit", "7"]) == 0
    text = capsys.readouterr().out
    assert "e2e-check.mjs" in text and "note-check.mjs" in text and "toy.int8.onnx, greedy decoding" in text
    lf = json.loads((out / "lines.fixture.json").read_text())
    nf = json.loads((out / "notes.fixture.json").read_text())
    assert lf["format"] == LINES_FORMAT and nf["format"] == NOTES_FORMAT
    assert lf["model"] == "toy.int8.onnx" and lf["charset"] == "toy.int8.charset.json" and lf["decoder"] is None
    assert "synthetic font ink" in lf["source"] and len(lf["lines"]) == 7
    rec = OnnxCtcLine(out / "toy.int8.onnx")
    for l in lf["lines"]:
        strokes = [Stroke(points=[tuple(p) for p in s], width=1.0) for s in l["strokes"]]
        x = line_features(strokes)
        assert l["n"] == len(x) and l["py"] == rec.recognise_line(strokes) and "a" in l["py"]
    assert nf["groupings"] == ["robust", "order", "geometric"]
    assert [n["title"] for n in nf["notes"]][:2] == ["s00-000", "s00-000 (2% late)"] and len(nf["notes"]) == 8
    note = nf["notes"][1]
    pen = parse_ink(note["content"]).pen_strokes()
    ix = {id(s): j for j, s in enumerate(pen)}
    assert note["groups"]["geometric"] == [[ix[id(s)] for s in L.strokes] for L in group_lines_geometric(pen)]
    assert note["py"]["robust"] == recognise_note(note["content"], rec).text and note["strokes"] == len(pen)
    assert len(note["groups"]["robust"]) == 10                                  # 10 lines per synthetic form
    assert main(["js-fixture", str(model), "--out", str(tmp_path / "all"), "--notes", "--limit", "0"]) == 0
    assert len(json.loads((tmp_path / "all" / "lines.fixture.json").read_text())["lines"]) == 40


def test_note_fixture_records_the_decoder_and_copies_its_list(tmp_path):
    from trilium_hwr.evaluate import Item
    from trilium_hwr.jscheck import write_note_fixtures
    from trilium_hwr.onnx_model import OnnxCtcLine
    model = small_model(tmp_path / "jsc" / "m.onnx")
    lex = write_lexicon(tmp_path / "words.tsv")
    rec = OnnxCtcLine(model)
    rec.decoder = make_decoder(rec.charset, lex)
    items = [Item(id="l1", group="f", text="x", strokes=[Stroke(points=list(s), width=1.0) for s in line(5)])]
    paths = write_note_fixtures(rec, items, form_pages([("f", [line(8), line(8)])]), tmp_path / "jsc", "test")
    lf = json.loads(paths[0].read_text())
    assert lf["decoder"] == {"beam_width": 8, "alpha": 0.35, "beta": 3.0, "oov_penalty": 2.5, "prune": -10.0}
    assert lf["lexicon"] == "decoder.lexicon.tsv" and lf["lexicon_sha256"] == rec.decoder.lexicon.sha256
    assert (tmp_path / "jsc" / "decoder.lexicon.tsv").read_bytes() == lex.read_bytes()
    with pytest.raises(ValueError, match="must be in"):
        write_note_fixtures(rec, items, [], tmp_path / "elsewhere", "test")


def _run(script, *args):
    return subprocess.run(["node", str(JS / script), *map(str, args)], capture_output=True, text=True, timeout=600)


@needs_node_rt
def test_whole_recogniser_in_node_and_web_matches_python_toy_model(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    assert main(["js-fixture", str(model), "--int8", "--out", str(tmp_path / "jsc"), "--notes", "--limit", "0"]) == 0
    for extra in ([], ["--web"]):
        r = _run("e2e-check.mjs", tmp_path / "jsc", *extra)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "features identical (sha256 of the float32 rows): 40/40 lines" in r.stdout and "ALL MATCH" in r.stdout
        r = _run("note-check.mjs", tmp_path / "jsc", *extra)
        assert r.returncode == 0, r.stdout + r.stderr
        for g in ("robust", "order", "geometric"):
            assert f"{g.ljust(9)} lines identical: 8/8 notes" in r.stdout
        assert "text identical: 8/8 notes" in r.stdout


@needs_node_rt
def test_whole_recogniser_with_the_real_graph_and_the_word_list(tmp_path):
    """Untrained real-shape model: features feed a conv + BiLSTM, and the word-list decoder reads the
    scores themselves. Exact in onnxruntime-node (int8 and fp32) and in onnxruntime-web with fp32."""
    model = small_model(tmp_path / "m.onnx")
    lex = write_lexicon(tmp_path / "words.tsv")
    beam = ["--notes", "--decoder", "beam", "--lexicon", str(lex), "--beam-width", "8", "--lm-weight", "0.35",
            "--word-bonus", "3", "--oov-penalty", "2.5"]
    assert main(["js-fixture", str(model), "--int8", "--out", str(tmp_path / "q"), *beam]) == 0
    assert main(["js-fixture", str(model), "--out", str(tmp_path / "f"), *beam]) == 0
    for d, extra in (("q", []), ("f", []), ("f", ["--web"])):
        for script in ("e2e-check.mjs", "note-check.mjs"):
            r = _run(script, tmp_path / d, *extra)
            assert r.returncode == 0, (d, extra, r.stdout + r.stderr)
            assert "word-list decoder (width 8, decoder.lexicon.tsv)" in r.stdout


@needs_node_rt
def test_checks_fail_on_a_changed_fixture_and_a_bad_folder(tmp_path):
    model = toy_model(tmp_path / "toy.onnx")
    out = tmp_path / "jsc"
    assert main(["js-fixture", str(model), "--out", str(out), "--notes", "--limit", "3"]) == 0
    lf = json.loads((out / "lines.fixture.json").read_text())
    lf["lines"][1]["py"] += "a"
    lf["lines"][2]["feat_sha256"] = "0" * 64
    (out / "lines.fixture.json").write_text(json.dumps(lf))
    r = _run("e2e-check.mjs", out)
    assert r.returncode == 1 and "MISMATCH" in r.stdout
    assert "features identical (sha256 of the float32 rows): 2/3" in r.stdout and "text identical to Python: 2/3" in r.stdout
    nf = json.loads((out / "notes.fixture.json").read_text())
    g = nf["notes"][0]["groups"]["order"]
    g[0], g[1] = g[1], g[0]
    nf["notes"][3]["py"]["geometric"] = "x"
    (out / "notes.fixture.json").write_text(json.dumps(nf))
    r = _run("note-check.mjs", out)
    assert r.returncode == 1 and "MISMATCH" in r.stdout
    assert "order     lines identical: 7/8 notes" in r.stdout and "text identical: 7/8 notes" in r.stdout
    assert "robust    lines identical: 8/8 notes" in r.stdout
    assert _run("e2e-check.mjs", tmp_path / "missing").returncode == 2
    assert _run("note-check.mjs").returncode == 2
    nf["format"] = "something-else"
    (out / "notes.fixture.json").write_text(json.dumps(nf))
    assert _run("note-check.mjs", out).returncode == 2


def _node_eval(script):
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=120,
                       cwd=JS)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


@needs_node
def test_js_parse_ink_reads_notes_as_python_does():
    content = json.dumps({"version": 4, "layout": "pages", "objects": [
        {"id": "a", "w": 3, "c": "#000", "at": 17, "p": [100, 200, 128, 15, -5, 2, 7, 0, -1]},
        {"id": "h", "t": "h", "p": [0, 0, 0, 10, 10, 10]},          # highlighter: parsed, not a pen stroke
        {"o": "text", "html": "<p>typed</p>"}, {"o": "image", "src": "x"}, {"o": "shape", "p": [1, 2, 3]},
        {"id": "bad", "p": [1, 2, "x"]}, {"id": "none"}, {"id": "empty", "p": [1, 2]}, [1, 2], 7,
        {"id": "g", "g": "a", "w": "wide", "at": 1.5, "p": [5, 5, 5, 1.5, 2.5, 3.5]}]})
    got = _node_eval(f"import {{ parseInk, penStrokes }} from './note.mjs';"
                     f"const d = parseInk({json.dumps(content)});"
                     f"console.log(JSON.stringify({{...d, pen: penStrokes(d).length}}));")
    want = parse_ink(content)
    assert got["version"] == 4 and got["layout"] == "pages" and got["texts"] == want.texts and got["images"] == 1
    assert [s["id"] for s in got["strokes"]] == [s.id for s in want.strokes] == ["a", "h", "g"]
    for g, w in zip(got["strokes"], want.strokes):
        assert [tuple(p) for p in g["points"]] == w.points
        assert (g["width"], g["highlighter"], g["color"], g["group"], g["at"]) == (w.width, w.highlighter, w.color, w.group, w.at)
    assert got["pen"] == 2
    for bad in ('{"version": 2}', '{"version": "2", "objects": []}', "[]"):
        with pytest.raises(ValueError):
            parse_ink(bad)
        r = subprocess.run(["node", "--input-type=module", "-e",
                            f"import {{ parseInk }} from './note.mjs'; try {{ parseInk({json.dumps(bad)}); }} catch (e) {{ process.exit(3); }}"],
                           cwd=JS, timeout=60)
        assert r.returncode == 3


@needs_node
def test_js_greedy_decoding_is_charsets_including_ties():
    from trilium_hwr.charset import Charset
    cs = Charset("ab c")
    rng = np.random.default_rng(0)
    cases = []
    for t in (0, 1, 5, 40):
        s = rng.integers(0, 3, size=(t, cs.num_classes)).astype(np.float32)   # many exact ties
        cases.append(s.tolist())
    got = _node_eval(f"import {{ greedyDecode }} from './recognise.mjs';"
                     f"const cases = {json.dumps(cases)};"
                     f"console.log(JSON.stringify(cases.map((c) => greedyDecode(c.flat(), c.length, {cs.num_classes}, {json.dumps(cs.chars)}))));")
    assert got == [cs.decode_greedy(np.asarray(c, dtype=np.float32).reshape(-1, cs.num_classes).argmax(-1).tolist())
                   for c in cases]


@needs_node
def test_js_recognise_note_keeps_a_line_that_throws_and_collapses_spaces():
    note = build_note([*line(6, y0=0.0), *line(6, y0=40.0), *line(6, y0=80.0)])
    got = _node_eval(f"import {{ recogniseNote }} from './note.mjs';"
                     f"let k = 0; const rec = {{ async recogniseLine(s) {{ k++; if (k === 2) throw new TypeError('boom');"
                     f"  return '  hello   ' + s.length + ' \\t'; }} }};"
                     f"console.log(JSON.stringify(await recogniseNote({json.dumps(note)}, rec)));")
    assert got["text"] == "hello 6\nhello 6"
    assert [l["error"] for l in got["lines"]] == [None, "TypeError: boom", None]
    assert [l["strokes"] for l in got["lines"]] == [6, 6, 6] and got["textBoxes"] == 0 and got["images"] == 0


@needs_node
def test_js_groupings_match_python_on_pages_with_late_strokes_and_shuffled_rows(tmp_path):
    """Every grouping, JS vs Python, on synthetic pages: as written, rows written out of order, and with
    2% / 10% of the strokes added late; robust must differ from order-only on some, or this checks little."""
    from trilium_hwr.lines import group_lines, group_lines_geometric, group_lines_order
    from trilium_hwr.synthetic import make_lines
    synth, _ = make_lines(6, 8, seed=5, lines_per_form=8)
    forms = {}
    for l in synth:
        forms.setdefault(l.form_id, []).append(l.strokes)
    rng = random.Random(1)
    pages, want = [], []
    for ls in forms.values():
        for mode in ("as", "shuffled", "late2", "late10"):
            seq = list(ls)
            if mode == "shuffled":
                rng.shuffle(seq)
            late = {"late2": 0.02, "late10": 0.10}.get(mode, 0.0)
            page = page_strokes(seq, pitch=rng.choice((1.0, 1.25, 1.5)), late=late, seed=rng.randrange(1 << 20))
            strokes = [Stroke(points=[(round(x, 4), round(y, 4), 0.5) for x, y, _ in s], width=1.0) for s in page]
            ix = {id(s): j for j, s in enumerate(strokes)}
            want.append({k: [[ix[id(s)] for s in L.strokes] for L in g(strokes)]
                         for k, g in (("robust", group_lines), ("order", group_lines_order),
                                      ("geometric", group_lines_geometric))})
            pages.append([[list(p[:2]) for p in s.points] for s in strokes])
    assert sum(w["robust"] != w["order"] for w in want) >= 3
    (tmp_path / "pages.json").write_text(json.dumps(pages))
    got = _node_eval("import { readFileSync } from 'node:fs'; import { GROUPINGS } from './note.mjs';"
                     f"const pages = JSON.parse(readFileSync({json.dumps(str(tmp_path / 'pages.json'))}, 'utf8'));"
                     "console.log(JSON.stringify(pages.map((p) => { const S = p.map((pts) => ({ points: pts }));"
                     "  const ix = new Map(S.map((s, j) => [s, j]));"
                     "  return Object.fromEntries(Object.entries(GROUPINGS).map(([k, g]) => [k, g(S).map((L) => L.strokes.map((s) => ix.get(s)))])); })));")
    assert got == want
