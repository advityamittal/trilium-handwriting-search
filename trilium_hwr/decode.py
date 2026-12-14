"""Word-list CTC beam decoding: an optional alternative to greedy decoding.

Why (v0.38.0, design decision 2026-12-14): greedy decoding takes the best class in every frame
on its own. Where a word boundary is unclear ("ofthe" or "of the") or one letter is ambiguous
("cbt" or "cat"), it has no idea which spelling is an English word. A word list with frequencies
is the cheapest way to give the decoder that knowledge: nothing is retrained, the model file is
unchanged, and greedy stays the default until a test result says otherwise.

Method: CTC prefix beam search (Graves 2012, ch. 7; Hannun et al. 2014, arXiv:1408.2873), which
sums the probability of every frame path that collapses to the same text (greedy keeps one path),
plus a word score each time a word ends (at a space, and at the end of the line):

    score(text) = log P_ctc(text | frames) + alpha * sum(log P(word)) + beta * words

- P(word): the word's share of all frequency in the list. A word not in the list gets the rarest
  listed word's log-probability minus `oov_penalty`. So the list SCORES words; it never forbids
  one: names, numbers and BRUSH's letter drills ("xxx yyy zzz") can still come out.
- Words are matched casefolded with leading/trailing punctuation stripped ("Said," -> "said").
  Hyphen or slash compounds are scored part by part. "x's" falls back to "x" when only "x" is
  listed. A token with no letters ("12:30", "&") gets the word bonus but no word-list term.
- Pruning: in each frame only classes with log-probability >= `prune` (default -10, p ~ 4.5e-5)
  are extended, plus the best class, so the cost stays near beam_width x a few classes x frames.

Choosing alpha, beta, oov_penalty and the beam width (`decode-tune`) happens on a validation part
only; the test part is decoded once with the frozen setting (`eval --decoder beam ...`).

The word list (`make-lexicon`) comes from wordfreq (pip install -r requirements-decode.txt): its
code is Apache-2.0, its English data mixes CC-BY-SA 4.0 sources (Wikipedia, OpenSubtitles via
OPUS, SUBTLEX, ParaCrawl, ...) with Google Books Ngrams; see wordfreq's README. It is a general
English frequency list and is never built from any validation or test text. The file is written
locally and not committed (data/ is git-ignored); the command records its source, licence and
sha256.

File format: UTF-8 text, one `word<TAB>frequency` per line (frequency > 0, any scale), `#` lines
are comments (the header). A line holding only a word counts as frequency 1.
"""
from __future__ import annotations

import hashlib
import heapq
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .charset import BLANK, Charset

NEG_INF = float("-inf")
SPACE = " "


def _lse(a: float, b: float) -> float:
    """log(exp(a) + exp(b)) without overflow."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def log_softmax(scores: np.ndarray) -> np.ndarray:
    """(T, C) logits or log-probabilities -> log-probabilities (idempotent on log-probabilities)."""
    x = np.asarray(scores, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True)))


# ---------------------------------------------------------------- word list

class LexiconError(ValueError):
    pass


@dataclass
class Lexicon:
    logp: dict[str, float]     # casefolded word -> natural-log share of the list's total frequency
    oov_logp: float            # the rarest listed word's log-probability
    sha256: str                # of the file's bytes
    header: list[str]          # its '#' lines, without the '#'
    path: str = ""

    def __len__(self) -> int:
        return len(self.logp)


def load_lexicon(path: str | Path) -> Lexicon:
    raw = Path(path).read_bytes()
    counts: dict[str, float] = {}
    header: list[str] = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            header.append(line[1:].strip())
            continue
        word, _, freq = line.partition("\t")
        word = word.strip().casefold()
        try:
            f = float(freq) if freq.strip() else 1.0
        except ValueError:
            raise LexiconError(f"{path}:{n}: frequency {freq!r} is not a number") from None
        if not word:
            raise LexiconError(f"{path}:{n}: empty word")
        if not (f > 0 and math.isfinite(f)):
            raise LexiconError(f"{path}:{n}: frequency must be a positive number, got {freq!r}")
        counts[word] = counts.get(word, 0.0) + f   # "The" and "the" are one word
    if not counts:
        raise LexiconError(f"{path}: no words")
    total = sum(counts.values())
    logp = {w: math.log(f / total) for w, f in counts.items()}
    return Lexicon(logp, min(logp.values()), hashlib.sha256(raw).hexdigest(), header, str(path))


def _trim(token: str) -> str:
    """Casefold and strip every non-letter from both ends ("Said," -> "said", "'tis" -> "tis")."""
    t = token.casefold()
    i, j = 0, len(t)
    while i < j and not t[i].isalpha():
        i += 1
    while j > i and not t[j - 1].isalpha():
        j -= 1
    return t[i:j]


def word_logp(lexicon: Lexicon, token: str, oov_penalty: float = 0.0) -> float | None:
    """The word-list log-probability of one token, or None if it holds no letters."""
    key = _trim(token)
    if not key:
        return None
    if key in lexicon.logp:
        return lexicon.logp[key]
    if key.endswith("'s") and key[:-2] in lexicon.logp:
        return lexicon.logp[key[:-2]]
    parts = [p for p in (_trim(x) for x in key.replace("/", "-").split("-")) if p]
    if len(parts) > 1:
        return sum(word_logp(lexicon, p, oov_penalty) for p in parts)
    return lexicon.oov_logp - oov_penalty


# ---------------------------------------------------------------- decoding

@dataclass(frozen=True)
class BeamConfig:
    beam_width: int = 16
    alpha: float = 0.0          # word-list weight (eval --lm-weight)
    beta: float = 0.0           # bonus per word (eval --word-bonus)
    oov_penalty: float = 0.0    # extra cost for a word not in the list
    prune: float = -10.0        # classes below this log-probability are not extended in a frame

    def check(self) -> None:
        if self.beam_width < 1:
            raise ValueError(f"beam width must be at least 1, got {self.beam_width}")
        for name in ("alpha", "oov_penalty"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be 0 or more, got {getattr(self, name)}")
        if self.prune > 0:
            raise ValueError(f"prune is a log-probability floor (0 or below), got {self.prune}")


class BeamDecoder:
    """CTC prefix beam search with an optional word list (see the module docstring)."""

    def __init__(self, charset: Charset, lexicon: Lexicon | None = None, config: BeamConfig = BeamConfig()):
        config.check()
        if config.alpha and lexicon is None:
            raise ValueError("a word-list weight above 0 needs a word list (--lexicon)")
        if lexicon is not None and SPACE not in charset.chars:
            raise ValueError("word-list decoding needs the space character in the model's alphabet")
        self.charset, self.lexicon, self.config = charset, lexicon, config
        self._word_cache: dict[str, float] = {}

    def word_score(self, word: str) -> float:
        """alpha * log P(word) + beta for one finished word ("" scores 0: no word ended)."""
        if not word:
            return 0.0
        s = self._word_cache.get(word)
        if s is None:
            c = self.config
            lp = word_logp(self.lexicon, word, c.oov_penalty) if self.lexicon is not None else None
            s = c.beta + (c.alpha * lp if lp is not None else 0.0)
            self._word_cache[word] = s
        return s

    def search(self, scores: np.ndarray) -> list[tuple[str, float]]:
        """(T, C) model scores -> the final beams as (text, score), best first. The score is the
        CTC log-probability of the text plus the word terms (all words, the last one included)."""
        logp = log_softmax(scores)
        c = self.config
        chars = self.charset.chars
        beams: dict[str, tuple[float, float]] = {"": (0.0, NEG_INF)}   # text -> (ends in blank, ends in a char)
        lm: dict[str, float] = {"": 0.0}                               # word terms of the finished words
        for frame in logp:
            best = int(frame.argmax())
            cand = [(k, float(frame[k])) for k in np.flatnonzero(frame >= c.prune).tolist() if k != BLANK]
            if best != BLANK and all(k != best for k, _ in cand):
                cand.append((best, float(frame[best])))
            p_blank = float(frame[BLANK])
            nxt: dict[str, list[float]] = {}
            for text, (pb, pnb) in beams.items():
                total = _lse(pb, pnb)
                cell = nxt.setdefault(text, [NEG_INF, NEG_INF])
                cell[0] = _lse(cell[0], total + p_blank)                 # a blank: text unchanged
                last = text[-1] if text else None
                for k, p in cand:
                    ch = chars[k - 1]
                    new = text + ch
                    if new not in lm:
                        lm[new] = lm[text] + (self.word_score(text.rsplit(SPACE, 1)[-1]) if ch == SPACE else 0.0)
                    ncell = nxt.setdefault(new, [NEG_INF, NEG_INF])
                    if ch == last:
                        ncell[1] = _lse(ncell[1], pb + p)                # "aa" needs a blank between
                        cell[1] = _lse(cell[1], pnb + p)                 # a repeat collapses into the text
                    else:
                        ncell[1] = _lse(ncell[1], total + p)
            beams = {t: (v[0], v[1]) for t, v in
                     heapq.nlargest(c.beam_width, nxt.items(), key=lambda kv: _lse(*kv[1]) + lm[kv[0]])
                     if _lse(v[0], v[1]) > NEG_INF}
        final = [(t, _lse(pb, pnb) + lm[t] + self.word_score(t.rsplit(SPACE, 1)[-1]))
                 for t, (pb, pnb) in beams.items()]
        final.sort(key=lambda x: (-x[1], x[0]))
        return final

    def decode(self, scores: np.ndarray) -> str:
        if len(scores) == 0:
            return ""
        return self.search(scores)[0][0]

    def settings(self) -> dict:
        d = asdict(self.config)
        if self.lexicon is not None:
            d.update(lexicon=self.lexicon.path, lexicon_words=len(self.lexicon),
                     lexicon_sha256=self.lexicon.sha256)
        return d

    def describe(self) -> str:
        c = self.config
        s = f"beam decoding (width {c.beam_width}, prune {c.prune:g}"
        if self.lexicon is not None:
            s += (f", word list {Path(self.lexicon.path).name} ({len(self.lexicon)} words, sha256 "
                  f"{self.lexicon.sha256[:12]}), lm-weight {c.alpha:g}, word-bonus {c.beta:g}, "
                  f"oov-penalty {c.oov_penalty:g}")
        elif c.beta:
            s += f", word-bonus {c.beta:g}"
        return s + ")"


# ---------------------------------------------------------------- make-lexicon

WORDFREQ_LICENCE = ("wordfreq code: Apache-2.0; its English data: CC-BY-SA 4.0 sources (Wikipedia, "
                    "OPUS OpenSubtitles 2018, SUBTLEX, ParaCrawl, Leeds Internet Corpus) and Google Books "
                    "Ngrams; credit as in wordfreq's README (https://github.com/rspeer/wordfreq)")


def _plain_word(w: str) -> bool:
    """Letters only, with apostrophes allowed inside ("don't"), as the decoder matches words."""
    return bool(w) and w[0].isalpha() and w[-1].isalpha() and all(ch.isalpha() or ch == "'" for ch in w)


def make_lexicon(out: Path, size: int = 50000, lang: str = "en") -> dict:
    """Write the top `size` plain words of wordfreq's list with their frequencies."""
    try:
        import wordfreq
    except ImportError as e:
        raise LexiconError("wordfreq is not installed: pip install -r requirements-decode.txt") from e
    if size < 1:
        raise LexiconError(f"--size must be at least 1, got {size}")
    out = Path(out)
    if out.exists():
        raise LexiconError(f"{out} already exists (a word list is never overwritten; pick a new name)")
    version = getattr(wordfreq, "__version__", None)
    if version is None:
        try:
            from importlib.metadata import version as _v
            version = _v("wordfreq")
        except Exception:  # noqa: BLE001 - the header just says unknown
            version = "unknown"
    # ask for more than `size`: some entries are numbers or symbols and are skipped
    pool = wordfreq.top_n_list(lang, size * 2 + 1000)
    words, skipped = [], 0
    for w in pool:
        if _plain_word(w):
            words.append(w)
            if len(words) == size:
                break
        else:
            skipped += 1
    body = "".join(f"{w}\t{wordfreq.word_frequency(w, lang):.6g}\n" for w in words)
    head = (f"# word list for trilium_hwr beam decoding: top {len(words)} plain words of wordfreq {version} "
            f"({lang}), letters and inner apostrophes only\n"
            f"# licence: {WORDFREQ_LICENCE}\n"
            f"# made by `python -m trilium_hwr make-lexicon --size {size} --lang {lang}`; the same wordfreq version "
            f"gives the same file (no date inside, so its sha256 can be compared); never built from any validation "
            f"or test text\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(head + body, encoding="utf-8")
    return {"path": str(out), "words": len(words), "skipped": skipped, "wordfreq": version, "lang": lang,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "short": len(words) < size}


def cmd_make_lexicon(args) -> int:
    try:
        info = make_lexicon(Path(args.out), args.size, args.lang)
    except LexiconError as e:
        print(str(e))
        return 2
    print(f"wrote {info['path']}: {info['words']} words from wordfreq {info['wordfreq']} ({info['lang']}); "
          f"{info['skipped']} non-word entries skipped")
    if info["short"]:
        print(f"NOTE: wordfreq had fewer plain words than --size {args.size}")
    print(f"sha256 {info['sha256']}")
    print(f"licence: {WORDFREQ_LICENCE}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("make-lexicon", help="write a general English word list with frequencies (wordfreq) "
                                            "for eval --decoder beam")
    p.add_argument("--out", required=True, help="new file, e.g. data/lexicon-en-50k.tsv")
    p.add_argument("--size", type=int, default=50000, help="how many words (default 50000)")
    p.add_argument("--lang", default="en", help="wordfreq language code (default en)")
    p.set_defaults(func=cmd_make_lexicon)
