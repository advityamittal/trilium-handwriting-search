"""The label alphabet for a CTC recogniser: characters <-> class ids, and greedy decoding.

Id 0 is the CTC blank; characters get ids 1..N in the order given. The alphabet is built from
the training labels and saved next to the model, so training and recognition can't drift apart.
Greedy decoding (best class per frame, merge repeats, drop blanks) is the default; whether a
lexicon/beam decoder is worth its size is pairing item 2.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence

BLANK = 0


class Charset:
    def __init__(self, chars: str):
        seen: list[str] = []
        for c in chars:
            if c not in seen:
                seen.append(c)
        if not seen:
            raise ValueError("empty alphabet")
        self.chars = "".join(seen)
        self._index = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_texts(cls, texts: Iterable[str], min_count: int = 1) -> "Charset":
        """Every character seen at least `min_count` times, most frequent first (ties by code
        point, so the same data always gives the same alphabet)."""
        counts = Counter(c for t in texts for c in t)
        chars = sorted((c for c, n in counts.items() if n >= min_count), key=lambda c: (-counts[c], c))
        return cls("".join(chars))

    @property
    def num_classes(self) -> int:
        return len(self.chars) + 1  # + blank

    def unknown(self, text: str) -> set[str]:
        return {c for c in text if c not in self._index}

    def encode(self, text: str) -> list[int]:
        missing = self.unknown(text)
        if missing:
            raise KeyError(f"not in the alphabet: {''.join(sorted(missing))!r}")
        return [self._index[c] for c in text]

    def decode(self, ids: Sequence[int]) -> str:
        """Class ids (no blanks expected) back to text."""
        return "".join(self.chars[i - 1] for i in ids if i != BLANK)

    def decode_greedy(self, frame_ids: Sequence[int]) -> str:
        """CTC best path: merge runs of the same id, then drop blanks."""
        out: list[int] = []
        prev = None
        for i in frame_ids:
            if i != prev and i != BLANK:
                out.append(int(i))
            prev = i
        return self.decode(out)

    def to_json(self) -> str:
        return json.dumps({"blank": BLANK, "chars": self.chars}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Charset":
        data = json.loads(text)
        if data.get("blank", BLANK) != BLANK:
            raise ValueError("this code expects the blank at id 0")
        return cls(data["chars"])


def ctc_min_frames(label_ids: Sequence[int]) -> int:
    """Fewest input frames CTC needs for this label: one per character, plus a blank between
    each pair of equal neighbours."""
    return len(label_ids) + sum(1 for a, b in zip(label_ids, label_ids[1:]) if a == b)
