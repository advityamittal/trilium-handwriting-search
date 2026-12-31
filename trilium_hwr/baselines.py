"""Baseline recognisers: what we have to beat.

`tesseract-line` renders one text line of ink to an image and reads it with the Tesseract CLI
(page segmentation mode 7, "a single text line"). Trilium's OCR service runs Tesseract
(tesseract.js) on images, so this is the closest stand-in for "point Trilium's existing OCR at a
handwriting note" - and a generous one, since it is given lines already cut out.

`tesseract-page` (pairing item 3, option b) reads a whole form/note at once: the lines are drawn
exactly as for tesseract-line, stacked into one page image (render.render_page), and Tesseract
finds the lines itself (psm 6, "a single uniform block of text"; tesseract.js's default mode,
UNCHECKED against Trilium's own OCR settings while github.com is closed to these runs). Its
output is one text per page, so it gets the search hit-rate like for like with our models.

`xournalpp-htr` (v0.13.0) is the handwriting recognition that ships for Xournal++, run on the same
lines: see XournalppHtrLine. It is optional (GPL-2.0, installed separately, not part of this repo).

`vlm-line` (v0.47.0) asks a vision-language model, served locally by Ollama, to read each line
drawn as an image: see VlmLine.

Every recogniser describes itself (versions, settings) so a printed result says exactly what ran.
Line recognisers have `recognise_line(strokes)`; page recognisers have `unit = "page"` and
`recognise_page(lines)`.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

from .ink import Stroke
from .render import render_page, render_strokes


class Recogniser(Protocol):
    name: str

    def describe(self) -> str: ...

    def recognise_line(self, strokes: list[Stroke]) -> str: ...


class RecogniserUnavailable(RuntimeError):
    """The recogniser's program or model is not installed here."""


Runner = Callable[[list[str], bytes], bytes]


def _run(cmd: list[str], data: bytes) -> bytes:
    # One Tesseract thread per call: the eval runs several calls side by side.
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    out = subprocess.run(cmd, input=data, capture_output=True, env=env, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({out.returncode}): {out.stderr.decode(errors='replace')[:300]}")
    return out.stdout


class _TesseractCli:
    """What both Tesseract baselines share: finding the program, running it, describing it."""

    def __init__(self, binary: str, lang: str, runner: Runner | None):
        self.binary, self.lang = binary, lang
        self._runner = runner or _run
        if runner is None and shutil.which(binary) is None:
            raise RecogniserUnavailable(
                f"'{binary}' not found. Install Tesseract (macOS: brew install tesseract; "
                f"Debian/Ubuntu: apt install tesseract-ocr) or pass --tesseract PATH.")

    def _ocr(self, img, psm: int) -> str:
        buf = io.BytesIO()
        img.save(buf, "PNG")
        out = self._runner([self.binary, "stdin", "stdout", "--psm", str(psm), "-l", self.lang], buf.getvalue())
        return " ".join(out.decode("utf-8", errors="replace").split())

    def _version(self) -> str:
        version, data = "unknown", "unknown"
        try:
            text = self._runner([self.binary, "--version"], b"").decode(errors="replace")
            m = re.search(r"tesseract\s+v?([\w.\-]+)", text)
            version = m.group(1) if m else text.split("\n")[0][:40]
            langs = self._runner([self.binary, "--list-langs"], b"").decode(errors="replace")
            m = re.search(r'"([^"]+)"', langs)
            if m:
                path = Path(m.group(1)) / f"{self.lang}.traineddata"
                if path.exists():
                    data = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        except Exception:  # describing must never stop a run
            pass
        return f"tesseract {version}, lang {self.lang} ({self.lang}.traineddata {data})"


class TesseractLine(_TesseractCli):
    name = "tesseract-line"
    unit = "line"

    def __init__(self, binary: str = "tesseract", lang: str = "eng", height: int = 64,
                 pen_px: int = 3, runner: Runner | None = None):
        super().__init__(binary, lang, runner)
        self.height, self.pen_px = height, pen_px

    def recognise_line(self, strokes: list[Stroke]) -> str:
        return self._ocr(render_strokes(strokes, height=self.height, pen_px=self.pen_px), psm=7)

    def describe(self) -> str:
        return f"{self.name}: {self._version()}, psm 7, render height {self.height}px, pen {self.pen_px}px"


class TesseractPage(_TesseractCli):
    name = "tesseract-page"
    unit = "page"
    psm = 6

    def __init__(self, binary: str = "tesseract", lang: str = "eng", height: int = 64,
                 pen_px: int = 3, gap: int = 32, runner: Runner | None = None):
        super().__init__(binary, lang, runner)
        self.height, self.pen_px, self.gap = height, pen_px, gap

    def recognise_page(self, lines: list[list[Stroke]]) -> str:
        return self._ocr(render_page(lines, line_height=self.height, gap=self.gap, pen_px=self.pen_px), psm=self.psm)

    def describe(self) -> str:
        return (f"{self.name}: {self._version()}, psm {self.psm}, lines stacked {self.gap}px apart, "
                f"render height {self.height}px per line, pen {self.pen_px}px")


# --- Xournal++ HTR (v0.13.0) ------------------------------------------------------------------

XHTR_COMMIT = "7af32121f9f1f9a93835c6662e3daa7ecafb1760"   # PellelNitram/xournalpp_htr, 2026-12-10
XHTR_PIPELINE = "2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab"
XHTR_RENDER_DPI = 150          # RENDER_DPI of that pipeline in xournalpp_htr/models.py @ XHTR_COMMIT
XHTR_LINE_PT = 28.0            # line height (points) a line is scaled to before it is read
XHTR_CAVEAT = ("xournalpp-htr's word detector and recogniser were trained on IAM-OnDB (all writers, "
               "their own split), so on IAM-OnDB this is not a held-out test; compare on the "
               "Trilium-native set")


def use_headless_matplotlib(environ=None) -> None:
    """Make matplotlib draw without a window, before xournalpp_htr is imported (v0.34.1).

    xournalpp_htr draws each word with matplotlib's pyplot. On macOS the default backend is the
    window-based "macosx", which refuses to make a figure outside the main thread, and `eval --jobs N`
    reads lines in worker threads: the first full xournalpp-htr run on the author's Mac
    (2026-12-13) failed on every line with "RuntimeError: Cannot create a GUI FigureManager outside
    the main thread using the MacOS backend". The rerun with MPLBACKEND=Agg worked. xournalpp_htr
    only turns drawings into arrays, so the windowless "Agg" backend changes nothing it reads.
    MPLBACKEND is read when matplotlib is imported; if matplotlib is already imported, switch it."""
    environ = os.environ if environ is None else environ
    environ["MPLBACKEND"] = "Agg"
    mpl = sys.modules.get("matplotlib")
    if mpl is not None:
        mpl.use("Agg", force=True)


class XournalppHtrLine:
    """The handwriting recognition that ships for Xournal++ (github.com/PellelNitram/xournalpp_htr),
    run on one text line of ink: its stroke-based word detector groups the line's strokes into
    words, each word is drawn on its own and read by SimpleHTR-OnDB (a CNN + BiLSTM + CTC word
    model retrained on rendered IAM-OnDB ink), with beam search towards its word list. It is the
    closest shipped competitor: a note app's handwriting search built on the same kind of input.

    Words come back sorted left to right and joined with spaces. Before reading, the line is
    scaled so its height is `line_pt` points (their training drew word heights of 10-46 pt,
    median 21.5; a line with ascenders and descenders is taller than a word, hence 28 by default).
    Their renderer draws with a fixed pen in points, so the size matters; the detector does not
    (its features are divided by the page's typical stroke size).

    Two ways to run it, both with their code and models:
    - default: the models are loaded once and the loop of their `compute_predictions` (online
      detector branch, models.py @ XHTR_COMMIT) is repeated per line;
    - `exact=True`: their own `compute_predictions` on a one-page `StrokesDocument` per line
      (reloads the models every line: slow, but nothing of ours in between).
    Their renderer uses matplotlib's global pyplot state, so lines are read one at a time even
    when the eval runs several jobs, and matplotlib is set to its windowless Agg backend before
    their package is imported (see use_headless_matplotlib).

    xournalpp_htr is GPL-2.0 and is not part of this repository: install it yourself
    (requirements-xhtr.txt); its models download from huggingface.co on first use, from revision
    main. After a run, `model_files()` says which files were used (repo, commit, SHA-256); the eval
    saves that with the results and prints it, so a later run can be checked against it.
    """
    name = "xournalpp-htr"
    unit = "line"
    caveat = XHTR_CAVEAT

    def __init__(self, pipeline: str = XHTR_PIPELINE, line_pt: float = XHTR_LINE_PT, exact: bool = False,
                 modules=None):
        if line_pt <= 0:
            raise ValueError("--xhtr-line-pt must be positive")
        if modules is None:
            use_headless_matplotlib()
            try:
                from xournalpp_htr import documents, inference_models, models
            except ImportError as e:
                raise RecogniserUnavailable(
                    "xournalpp_htr is not installed in this environment. It gets its own, on Python 3.11 or "
                    "3.12 (it needs numpy<2): python3.12 -m venv .venv-xhtr && .venv-xhtr/bin/pip install -r "
                    "requirements-xhtr.txt, then run this command with .venv-xhtr/bin/python "
                    f"(GPL-2.0, pinned to commit {XHTR_COMMIT[:7]}; its models download from "
                    "huggingface.co on first use)") from e
            modules = (models, documents, inference_models)
        self._models, self._documents, self._inference = modules
        if pipeline not in self._models.PIPELINE_MODELS:
            raise ValueError(f"unknown xournalpp_htr pipeline {pipeline!r}")
        if not exact and pipeline not in self._models.ONLINE_DETECTOR_PIPELINES:
            raise ValueError(f"{pipeline!r} reads page images, not strokes: use --xhtr-exact to run it")
        self.pipeline, self.line_pt, self.exact = pipeline, float(line_pt), exact
        self._lock = threading.Lock()
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            (detector_cls, recogniser_cls), uses_vocabulary = self._models.PIPELINE_MODELS[self.pipeline]
            detector, recogniser = detector_cls.from_pretrained(), recogniser_cls.from_pretrained()
            if uses_vocabulary:
                recogniser.use_lexicon(recogniser_cls.load_vocabulary())
            beam = self.pipeline in self._models.ONLINE_DETECTOR_BEAM_VOCAB_PIPELINES
            self._loaded = (detector, recogniser, "beam" if beam else "greedy")
        return self._loaded

    def to_points(self, strokes: list[Stroke], margin: float = 10.0):
        """Our strokes -> their (x, y) arrays in points (y down), the line `line_pt` tall and moved
        `margin` points from the top-left corner; plus the page width and height."""
        import numpy as np
        pts = [s.points for s in strokes if s.points]
        xs = [p[0] for s in pts for p in s]
        ys = [p[1] for s in pts for p in s]
        x0, y0 = min(xs), min(ys)
        scale = self.line_pt / max(max(ys) - y0, 1e-6)
        arrays = [(np.array([(p[0] - x0) * scale + margin for p in s], dtype=float),
                   np.array([(p[1] - y0) * scale + margin for p in s], dtype=float)) for s in pts]
        return arrays, (max(xs) - x0) * scale + 2 * margin, self.line_pt + 2 * margin

    def recognise_line(self, strokes: list[Stroke]) -> str:
        if not any(s.points for s in strokes):
            return ""
        arrays, width, height = self.to_points(strokes)
        with self._lock:
            words = self._exact(arrays, width, height) if self.exact else self._words(arrays)
        words.sort(key=lambda w: (w.xmin, w.ymin))
        return " ".join(w.text.strip() for w in words if w.text.strip())

    def _exact(self, arrays, width, height) -> list:
        document = self._documents.StrokesDocument(arrays, width, height)
        return list(self._models.compute_predictions(self.pipeline, document).get(0, []))

    def _words(self, arrays) -> list:
        import numpy as np
        detector, recogniser, decoder = self._load()
        pad = self._models.ONLINE_DETECTOR_CROP_PADDING
        out = []
        for group in detector.group_strokes(arrays):
            word = [arrays[i] for i in sorted(group)]
            xs = np.concatenate([x for x, _ in word])
            ys = np.concatenate([y for _, y in word])
            box = (xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad)
            crop = self._models._render_isolated_strokes(word, box, XHTR_RENDER_DPI)
            if crop.size == 0:
                continue
            out.append(self._models.WordPrediction(text=recogniser.recognize(crop, decoder=decoder),
                                                   xmin=float(box[0]), xmax=float(box[2]),
                                                   ymin=float(box[1]), ymax=float(box[3])))
        return out

    def model_files(self, cache_dir: str | Path | None = None) -> list[dict]:
        """Which model files were used, read from the local Hugging Face cache after a run (their
        models download on first use and are fetched from revision main, which can move): for every
        file the pipeline needs (their `pipeline_files`), its repo, the commit of the cached copy
        and the file's SHA-256. A file not in the cache gets commit and sha256 None. The eval saves
        this in the results file and prints it, so two runs can be checked to have used the same
        models. Describing must never stop a run: any problem becomes an 'error' entry."""
        try:
            files = self._models.pipeline_files(self.pipeline)
        except Exception as e:
            return [{"error": f"cannot list the pipeline's files: {type(e).__name__}: {e}"[:200]}]
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return [{"error": "huggingface_hub is not installed, so the model files cannot be looked up"}]
        out = []
        for repo, name in dict.fromkeys(files):  # their list can name a file twice; keep the order
            row = {"repo": repo, "file": name, "commit": None, "sha256": None}
            try:
                path = try_to_load_from_cache(repo, name, cache_dir=cache_dir)
                if isinstance(path, str):
                    row["commit"] = _hf_snapshot_commit(path)
                    row["sha256"] = _sha256_file(path)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:200]
            out.append(row)
        return out

    def describe(self) -> str:
        try:
            from importlib.metadata import version
            installed = version("xournalpp_htr")
        except Exception:
            installed = "unknown"
        how = "their compute_predictions per line" if self.exact else "their models, loaded once, their crop loop"
        return (f"{self.name}: xournalpp_htr {installed} (adapter written against commit {XHTR_COMMIT[:7]}), "
                f"pipeline {self.pipeline} ({how}), models from huggingface.co revision main, "
                f"line scaled to {self.line_pt:g} pt, render {XHTR_RENDER_DPI} dpi")


def _hf_snapshot_commit(path: str) -> str | None:
    """The commit a file in the Hugging Face cache belongs to: .../snapshots/<commit>/<file>."""
    parts = Path(path).parts
    for i in range(len(parts) - 2, 0, -1):
        if parts[i - 1] == "snapshots":
            return parts[i]
    return None


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:  # follows the cache's symlink to the blob
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_model_files(rows: list[dict]) -> list[str]:
    """One printed line per model file (the eval summary, `recognise`)."""
    lines = []
    for r in rows:
        if "repo" not in r:
            lines.append(f"model files: {r.get('error', 'unknown')}")
        elif r.get("sha256"):
            lines.append(f"model file: {r['repo']}/{r['file']} @ {(r.get('commit') or '?')[:12]}  "
                         f"sha256 {r['sha256'][:16]}")
        else:
            lines.append(f"model file: {r['repo']}/{r['file']} NOT IN THE CACHE"
                         + (f" ({r['error']})" if r.get("error") else ""))
    return lines


# --- A vision-language model through Ollama (v0.47.0) --------------------------------------------

VLM_MODEL = "qwen2.5vl:3b"
VLM_URL = "http://localhost:11434"
VLM_PROMPT = ("The image shows one line of English handwriting. Write out exactly what it says, "
              "keeping its spelling, capital letters and punctuation. Reply with the text only.")
VLM_CAVEAT = ("a general vision-language model whose training data is not published: it may have seen "
              "IAM handwriting or these texts (IAM-OnDB's sentences come from the same corpus as the "
              "offline IAM set), so on IAM-OnDB this is not known to be a held-out test")

Transport = Callable[[str, str, "dict | None"], dict]


def _http(base_url: str, timeout: float) -> Transport:
    def call(method: str, path: str, body: dict | None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    return call


_FENCE_LINE = re.compile(r"^```[\w+-]*$")


def clean_vlm_reply(text: str) -> str:
    """The model's reply -> one line of text: code fences and a "Text:" label dropped, a pair of
    quotes around the whole reply dropped, lines joined with spaces, whitespace collapsed.
    A line that is only a fence (``` or ```text) is dropped; a fence glued to the text, as in
    ```hello world```, is cut off and the text kept."""
    lines = [l for l in text.strip().splitlines() if not _FENCE_LINE.match(l.strip())]
    out = " ".join(" ".join(lines).split())
    out = re.sub(r"^(text|transcription)\s*:\s*", "", out, flags=re.IGNORECASE)
    if out.startswith("```"):
        out = out[3:]
    if out.endswith("```"):
        out = out[:-3]
    out = out.strip()
    for a, b in (('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("`", "`")):
        if len(out) >= 2 and out.startswith(a) and out.endswith(b) and a not in out[1:-1] and b not in out[1:-1]:
            out = out[1:-1].strip()
            break
    return out


class VlmLine:
    """A vision-language model reading one text line of ink, drawn as an image the way
    tesseract-line draws it (taller by default: `height` px, pen `pen_px` px). The model runs in a
    local Ollama server (ollama.com; `ollama pull <model>` first) and gets the image with a fixed
    English prompt (VLM_PROMPT), temperature 0 and a fixed seed, so a rerun on the same server and
    model gives the same text. With the default `--vlm-url` (localhost) nothing leaves the
    computer; any other URL sends each line image to that server.

    Why it is here: a vision-capable LLM is the obvious alternative to a small stroke model for
    handwriting search, so it gets measured on the same lines with the same scoring. The default
    model is a small one that runs on a laptop; `--vlm-model` picks any vision model Ollama has.
    `describe()` names the model's digest and the Ollama version, so a printed result says exactly
    what ran.
    """
    name = "vlm-line"
    unit = "line"
    caveat = VLM_CAVEAT

    def __init__(self, model: str = VLM_MODEL, url: str = VLM_URL, height: int = 96, pen_px: int = 3,
                 max_tokens: int = 128, timeout: float = 300.0, transport: Transport | None = None):
        if height < 16:
            raise ValueError("--vlm-height must be at least 16 px")
        self.model, self.url, self.height, self.pen_px, self.max_tokens = model, url, height, pen_px, max_tokens
        self._call = transport or _http(url, timeout)
        try:
            tags = self._call("GET", "/api/tags", None)
        except (urllib.error.URLError, OSError) as e:
            raise RecogniserUnavailable(
                f"no Ollama server at {url} ({e}). Install Ollama (ollama.com), start it, then "
                f"`ollama pull {model}`; or pass --vlm-url") from e
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        wanted = {model, model if ":" in model else model + ":latest"}
        if not names & wanted:
            raise RecogniserUnavailable(f"Ollama at {url} has no model {model!r}: run `ollama pull {model}`")
        self._digest = next((m.get("digest") for m in tags.get("models", [])
                             if m.get("name") in wanted or m.get("model") in wanted), None)

    def recognise_line(self, strokes: list[Stroke]) -> str:
        if not any(s.points for s in strokes):
            return ""
        buf = io.BytesIO()
        render_strokes(strokes, height=self.height, pen_px=self.pen_px).save(buf, "PNG")
        reply = self._call("POST", "/api/chat", {
            "model": self.model,
            "messages": [{"role": "user", "content": VLM_PROMPT,
                          "images": [base64.b64encode(buf.getvalue()).decode("ascii")]}],
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_predict": self.max_tokens},
        })
        return clean_vlm_reply(reply.get("message", {}).get("content", ""))

    def describe(self) -> str:
        version = "unknown"
        try:  # describing must never stop a run
            version = self._call("GET", "/api/version", None).get("version", "unknown")
        except Exception:
            pass
        digest = (self._digest or "unknown")[:12]
        return (f"{self.name}: {self.model} (digest {digest}) on Ollama {version}, temperature 0, seed 0, "
                f"render height {self.height}px, pen {self.pen_px}px, prompt sha256 "
                f"{hashlib.sha256(VLM_PROMPT.encode()).hexdigest()[:12]}")


BASELINES = {"tesseract-line": TesseractLine, "tesseract-page": TesseractPage, "xournalpp-htr": XournalppHtrLine,
             "vlm-line": VlmLine}


def get_baseline(name: str, **kwargs) -> Recogniser:
    if name not in BASELINES:
        raise ValueError(f"unknown baseline {name!r}; choose from {sorted(BASELINES)}")
    return BASELINES[name](**kwargs)
