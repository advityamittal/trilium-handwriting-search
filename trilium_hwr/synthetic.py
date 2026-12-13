"""Synthetic online "handwriting": text we generate, drawn with Hershey single-stroke fonts and
randomised per writer (slant, size, spacing, baseline wobble, pen jitter), written out as an
IAM-OnDB-shaped folder so every command (features-check, train, eval) runs on it unchanged, plus
an optional Trilium export zip of whole notes for `recognise`.

What it is for: (1) a pipeline proof in the cloud, where IAM-OnDB is blocked; (2) training data
we own (plan.md, licence option (b)). What it is NOT: a test set. Fonts are not handwriting, and
the glyph stroke order is the font designer's, not a writer's; a number measured on this set says
nothing about real ink and is never recorded in eval.md.

Texts: random lines built from the word list below (written for this project), numbers, times,
dates and punctuation. No line equals one of the Trilium-native test sentences, and no line is
shared between parts. Parts are writer-independent: each synthetic writer (one font + one style)
lands in exactly one part.

Fonts come from the Hershey-Fonts package (MIT). Acknowledgement carried with the font data:
"The Hershey Fonts were originally created by Dr. A. V. Hershey while working at the U. S.
National Bureau of Standards."
"""
from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .ink import build_note
from .native import load_sentences
from .trilium_export import HANDWRITING_MIME

FONTS = ("futural", "rowmans", "scripts", "cursive")
BASELINE = 9.0          # Hershey font units, y down: cap line -12, baseline 9, descender 16
UNIT = 10.0             # font unit -> output unit (IAM-OnDB-like integer coordinates)
MAX_CHARS = 48
PARTS = {"train": "trainset.txt", "val1": "testset_v.txt", "test": "testset_f.txt"}

WORDS = """
the a an and or but of to in on at for with from by about into over after before under
is are was were be been have has had do does did can will would should could may might must
not no yes all any some every each more most less few many much other same new old good bad
big small long short high low early late first last next best better great little own right
time day week month year today tomorrow morning evening night hour minute moment season
people person friend family team group client customer manager doctor teacher student child
home house room office kitchen garden street city town station airport school library park
work job project meeting plan idea note list task goal step part point issue question answer
book page chapter letter email message phone call photo video picture map file folder report
water coffee tea bread milk rice soup apple orange lemon cheese sugar salt butter dinner lunch
car bus train bike boat plane road bridge river lake mountain forest beach island valley trail
rain snow wind sun cloud storm weather winter spring summer autumn north south east west
buy sell pay send read write draw call ask tell help need want like make take give find keep
start stop open close move change check fix test build clean cook walk run drive fly swim
remember forget learn teach visit meet bring carry watch listen speak think know feel try
red blue green yellow black white grey brown purple pink dark light warm cold quiet loud
monday tuesday wednesday thursday friday saturday sunday january march april june october
search server database backup password update release version laptop screen keyboard cable
budget invoice receipt ticket order parcel delivery account bank card price total balance
""".split()
NAMES = ("Anna Ben Chloe David Elena Farid Grace Hiro Isla Jonas Kemi Leo Maya Nikhil Olga Pablo "
         "Quinn Rosa Sami Tara Uma Victor Wen Yusuf Zoe Lisbon Oslo Lima Delhi Toronto Nairobi Kyoto").split()
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


@dataclass(frozen=True)
class Style:
    """One synthetic writer. Lengths are in font units (cap height ~21)."""
    font: str
    slant: float        # shear: x moves by slant * (height above the baseline)
    scale: float
    stretch: float      # extra horizontal scale
    tracking: float     # extra space after each letter
    word_space: float   # multiplier for the space glyph
    wobble: float       # s.d. of each letter's vertical offset
    jitter: float       # s.d. of point noise
    step: float         # pen sampling distance
    rotate: float       # whole-line rotation, radians


def random_style(rng: np.random.Generator, fonts: tuple[str, ...] = FONTS) -> Style:
    return Style(font=str(rng.choice(fonts)), slant=float(rng.uniform(-0.1, 0.35)),
                 scale=float(rng.uniform(0.8, 1.25)), stretch=float(rng.uniform(0.85, 1.15)),
                 tracking=float(rng.uniform(-1.0, 3.0)), word_space=float(rng.uniform(0.8, 1.6)),
                 wobble=float(rng.uniform(0.0, 1.0)), jitter=float(rng.uniform(0.05, 0.3)),
                 step=float(rng.uniform(0.7, 1.6)), rotate=float(rng.normal(0.0, 0.015)))


def _hershey():
    try:
        from HersheyFonts import HersheyFonts
    except ImportError as e:  # optional dependency
        raise ImportError("synthetic ink needs Hershey-Fonts: pip install -r requirements-train.txt") from e
    return HersheyFonts


@lru_cache(maxsize=None)
def _font(name: str):
    font = _hershey()()
    font.load_default_font(name)
    return font


def _glyphs(text: str, font: str) -> list:
    """One glyph per character; non-ASCII characters are refused rather than dropped."""
    bad = sorted({c for c in text if not (32 <= ord(c) < 127)})
    if bad:
        raise ValueError(f"no glyph for {''.join(bad)!r} (Hershey fonts here cover printable ASCII only)")
    glyphs = list(_font(font).glyphs_for_text(text))
    if len(glyphs) != len(text) or any(g is None for g in glyphs):
        raise ValueError(f"font {font!r} is missing glyphs for {text!r}")
    return glyphs


def _densify(poly: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    out = [poly[0]]
    for (x0, y0), (x1, y1) in zip(poly, poly[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        out.extend((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1))
    return out


def _join_touching(strokes: list[list[tuple[float, float]]], tol: float) -> list[list[tuple[float, float]]]:
    """A stroke that starts where the previous one ended continues it (the pen never lifted)."""
    out: list[list[tuple[float, float]]] = []
    for s in strokes:
        if out and math.dist(out[-1][-1], s[0]) <= tol:
            out[-1].extend(s[1:])
        else:
            out.append(list(s))
    return out


def text_strokes(text: str, style: Style, rng: np.random.Generator) -> list[list[tuple[float, float]]]:
    """One line of text as pen strokes (output units, y down, writing order = glyph order)."""
    pen_x = 0.0
    raw: list[list[tuple[float, float]]] = []
    for ch, g in zip(text, _glyphs(text, style.font)):
        if ch == " ":
            pen_x += g.char_width * style.word_space
            continue
        dy = float(rng.normal(0.0, style.wobble)) if style.wobble else 0.0
        for poly in g.strokes:
            raw.append([(pen_x + x - g.left_offset, y + dy) for x, y in poly])
        pen_x += g.char_width + style.tracking
    raw = _join_touching(raw, tol=0.5)
    cos, sin = math.cos(style.rotate), math.sin(style.rotate)
    out = []
    for poly in raw:
        pts = []
        for x, y in _densify(poly, style.step):
            x = (x + style.slant * (BASELINE - y)) * style.stretch
            x, y = x * cos - y * sin, x * sin + y * cos
            pts.append(((x + rng.normal(0.0, style.jitter)) * style.scale * UNIT,
                        (y + rng.normal(0.0, style.jitter)) * style.scale * UNIT))
        out.append(pts)
    return out


def _word(rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.06:
        return str(rng.choice(NAMES))
    if r < 0.09:
        return f"{rng.integers(1, 13)}:{rng.integers(0, 60):02d}"
    if r < 0.11:
        return f"{rng.integers(1, 29)} {rng.choice(MONTHS)}"
    if r < 0.14:
        return str(rng.integers(1, 2100))
    if r < 0.155:
        return f"{rng.integers(1, 100)}.{rng.integers(0, 100):02d}"
    if r < 0.165:
        return f"{rng.integers(1, 100)}%"
    return str(rng.choice(WORDS))


def random_line(rng: np.random.Generator) -> str:
    """A short note-like line: 3-7 tokens, sometimes a comma, capital first letter, end mark."""
    words = [_word(rng) for _ in range(int(rng.integers(3, 8)))]
    if len(words) > 3 and rng.random() < 0.25:
        i = int(rng.integers(1, len(words) - 1))
        words[i] += ","
    line = " ".join(words)
    line = line[0].upper() + line[1:]
    end = rng.random()
    line += "." if end < 0.3 else "?" if end < 0.38 else "!" if end < 0.42 else ""
    while len(line) > MAX_CHARS and " " in line:
        line = line.rsplit(" ", 1)[0]
    return line


@dataclass
class SynthLine:
    line_id: str
    form_id: str
    writer: str
    part: str
    text: str
    strokes: list[list[tuple[float, float]]]


def make_lines(writers: int, lines_per_writer: int, seed: int = 0, fonts: tuple[str, ...] = FONTS,
               lines_per_form: int = 10, fractions: dict[str, float] | None = None) -> tuple[list[SynthLine], dict[str, Style]]:
    """All synthetic lines plus each writer's style. Writers are split into parts by a seeded
    shuffle (at least one writer in val1 and test once there are 3 or more writers)."""
    if not 1 <= writers <= 100:
        raise ValueError("writers must be 1..100 (form ids are s00..s99)")
    if lines_per_writer < 1 or not 1 <= lines_per_form <= 99:
        raise ValueError("need lines_per_writer >= 1 and lines_per_form 1..99")
    fractions = fractions or {"train": 0.8, "val1": 0.1, "test": 0.1}
    order = list(np.random.default_rng([seed, 1]).permutation(writers))
    n_val = max(1, round(writers * fractions["val1"])) if writers >= 3 else 0
    n_test = max(1, round(writers * fractions["test"])) if writers >= 3 else 0
    part_of = {int(w): ("val1" if i < n_val else "test" if i < n_val + n_test else "train") for i, w in enumerate(order)}
    forbidden = {s for block in load_sentences().values() for s in block}
    seen: set[str] = set()
    styles: dict[str, Style] = {}
    out: list[SynthLine] = []
    for w in range(writers):
        writer = f"s{w:02d}"
        styles[writer] = random_style(np.random.default_rng([seed, 2, w]), fonts)
        text_rng = np.random.default_rng([seed, 3, w])
        for k in range(lines_per_writer):
            text = random_line(text_rng)
            while text in seen or text in forbidden:
                text = random_line(text_rng)
            seen.add(text)
            form = f"{writer}-{k // lines_per_form:03d}"
            line_id = f"{form}-{k % lines_per_form + 1:02d}"
            strokes = text_strokes(text, styles[writer], np.random.default_rng([seed, 4, w, k]))
            out.append(SynthLine(line_id, form, writer, part_of[w], text, strokes))
    return out, styles


def _line_xml(strokes: list[list[tuple[float, float]]]) -> str:
    body = "".join("<Stroke>" + "".join(f'<Point x="{round(x)}" y="{round(y)}" time="0"/>' for x, y in s) + "</Stroke>"
                   for s in strokes)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<WhiteboardCaptureSession><StrokeSet>{body}</StrokeSet></WhiteboardCaptureSession>\n'


def write_set(out: Path, lines: list[SynthLine], meta: dict) -> dict[str, int]:
    """IAM-OnDB-shaped folder: lineStrokes XML, ascii CSR text per form, task lists by form."""
    out = Path(out)
    forms: dict[str, list[SynthLine]] = {}
    for line in lines:
        forms.setdefault(line.form_id, []).append(line)
    lists: dict[str, list[str]] = {p: [] for p in PARTS}
    for form, rows in forms.items():
        writer, page = form.split("-")
        d = out / "lineStrokes-all" / "lineStrokes" / writer / form
        d.mkdir(parents=True, exist_ok=True)
        for r in rows:
            (d / f"{r.line_id}.xml").write_text(_line_xml(r.strokes), encoding="utf-8")
        a = out / "ascii-all" / "ascii" / writer / form
        a.mkdir(parents=True, exist_ok=True)
        (a / f"{form}.txt").write_text(f"Name: {form}\nSYNTHETIC (Hershey font strokes)\n\nCSR:\n\n"
                                       + "\n".join(r.text for r in rows) + "\n", encoding="utf-8")
        lists[rows[0].part].append(form)
    for part, name in PARTS.items():
        (out / name).write_text("".join(f + "\n" for f in sorted(lists[part])), encoding="utf-8")
    (out / "SYNTHETIC.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {p: len(v) for p, v in lists.items()}


def write_notes_zip(path: Path, lines: list[SynthLine], notes: int) -> int:
    """The first `notes` forms as Trilium handwriting notes (one row per line), in a zip laid
    out like Trilium's export, so `recognise` and line grouping run on whole pages."""
    forms: dict[str, list[SynthLine]] = {}
    for line in lines:
        forms.setdefault(line.form_id, []).append(line)
    chosen = list(forms.items())[:notes]
    children, files = [], {}
    for i, (form, rows) in enumerate(chosen):
        strokes, y = [], 0.0
        for r in rows:
            ys = [p[1] for s in r.strokes for p in s] or [0.0]
            xs = [p[0] for s in r.strokes for p in s] or [0.0]
            top, x0 = min(ys), min(xs)
            # world units ~ 1/10 of the output units; one blank line-height between rows
            strokes += [[((x - x0) / 10 + 20, (yy - top) / 10 + y + 20, 0.5) for x, yy in s] for s in r.strokes]
            y += (max(ys) - top) / 10 * 1.8 + 10
        children.append({"isClone": False, "noteId": f"synth{i}", "title": form, "type": "code",
                         "mime": HANDWRITING_MIME, "dataFileName": f"{form}.json"})
        files[f"synthetic/{form}.json"] = build_note(strokes)
    root = {"isClone": False, "noteId": "synthroot", "title": "synthetic", "type": "text", "mime": "text/html",
            "dataFileName": "synthetic.html", "dirFileName": "synthetic", "children": children}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("!!!meta.json", json.dumps({"formatVersion": 2, "appVersion": "synthetic", "files": [root]}))
        zf.writestr("synthetic.html", "<p>Synthetic notes (Hershey font strokes, not handwriting)</p>")
        for name, content in files.items():
            zf.writestr(name, content)
    return len(chosen)


def synth_meta(version: str, writers: int, lines_per_writer: int, seed: int, fonts: tuple[str, ...],
               styles: dict[str, Style]) -> dict:
    try:
        from importlib.metadata import version as pkg_version
        hershey = pkg_version("Hershey-Fonts")
    except Exception:
        hershey = "unknown"
    return {"what": "SYNTHETIC online ink: Hershey single-stroke fonts + random style. Not handwriting; "
                    "never a test set; numbers on it are not results.",
            "trilium_hwr": version, "Hershey-Fonts": hershey, "seed": seed, "writers": writers,
            "lines_per_writer": lines_per_writer, "fonts": list(fonts),
            "acknowledgement": "The Hershey Fonts were originally created by Dr. A. V. Hershey while working "
                               "at the U. S. National Bureau of Standards.",
            "styles": {w: asdict(s) for w, s in styles.items()}}
