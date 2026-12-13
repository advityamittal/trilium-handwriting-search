"""Tests for the scorer (trilium_hwr/score.py). Skipped until it is written."""
import pytest

from trilium_hwr import score


def _implemented():
    try:
        score.cer("a", "a")
        return True
    except NotImplementedError:
        return False


pytestmark = pytest.mark.skipif(not _implemented(), reason="NOT-WRITTEN: score.py not written yet")


def test_cer_basic():
    assert score.cer("kitten", "sitting") == pytest.approx(3 / 6)
    assert score.cer("abc", "abc") == 0.0


def test_cer_empty_reference():
    assert score.cer("", "") == 0.0
    assert score.cer("", "x") == 1.0


def test_wer():
    assert score.wer("the cat sat", "the cat sat") == 0.0
    assert score.wer("the cat sat", "the bat sat down") == pytest.approx(2 / 3)


def test_normalise_keeps_case_and_punctuation():
    assert score.normalise("  Hello,\n\tWorld!  ") == "Hello, World!"
    assert score.normalise("e\u0301") == "\u00e9"  # decomposed e + accent -> composed (NFC); escaped so no tool re-normalises it


def test_corpus_cer_is_micro_average():
    pairs = [("aaaaaaaaaa", "aaaaaaaaaa"), ("ab", "xx")]
    assert score.corpus_cer(pairs) == pytest.approx(2 / 12)


def test_cer_is_not_symmetric_in_its_denominator():
    # same 3 edits both ways, but divided by the reference length
    assert score.cer("sitting", "kitten") == pytest.approx(3 / 7)


def test_cer_can_exceed_one():
    assert score.cer("ab", "xxxxx") == pytest.approx(5 / 2)


def test_hit_rate_content_words_case_insensitive():
    ref = "Call Dana about the Q3 budget on Friday"
    hyp = "call dana abot the Q3 budget on friday"
    # queries: call, dana, about, budget, friday (>= 4 letters; "Q3" and "the" are not)
    assert score.hit_rate(ref, hyp) == (4, 5)


def test_hit_rate_needs_whole_words_and_dedupes():
    assert score.hit_rate("note note", "notebook") == (0, 1)
    assert score.hit_rate("", "anything") == (0, 0)
