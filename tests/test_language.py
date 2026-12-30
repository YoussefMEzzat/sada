"""Tests of the per-sentence language detection (app/language.py). No models."""
import os
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import language as lang  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402


@pytest.mark.parametrize("sentence, expected", [
    ("الخدمة ممتازة", "arabic"), ("الـ breakfast كان ممتاز", "arabic"), ("The staff were very friendly", "english"),
    ("Excellent!", "english"), ("Best coffee ever ❤️ حلو", "english"), ("We arrived at 3pm on the 2nd day", "english"),
    ("5min walk, 4star hotel", "english"), ("el akl kan helw awy", "franco"), ("el 7ammam mesh nedeef", "franco"),
    ("ba3d keda msh hanrga3", "franco"), ("El Gouna is a nice place", "english"), ("Love Al Di La", "english"), ("12345 👍", None), ("", None)])
def test_detect_language(sentence, expected):
    assert lang.detect_language(sentence) == expected


def test_no_overlap_with_the_arabic_splitter():
    """Every sentence goes to exactly one side, so the Arabic path cannot change."""
    text = "الخدمة ممتازة. The room was clean. el akl kan helw awy\nالـ wifi بطيء! 10/10 👍"
    assert rt.split_sentences(text) == ["الخدمة ممتازة.", "الـ wifi بطيء!".replace("ـ", "")]
    assert [l for _, l in lang.sentences_without_arabic(text)] == ["english", "franco"]


@pytest.mark.skipif(not (ROOT / "outputs" / "absa.sqlite").exists(), reason="the Arabic hotel reviews (HARD) are not in the public repository")
def test_corpus_sentences_are_arabic():
    """Sentences the notebook analysed are never reported as skipped, and almost all are detected as Arabic."""
    with sqlite3.connect(ROOT / "outputs" / "absa.sqlite") as con:
        texts = [t for t, in con.execute("SELECT text FROM sentences")]
    assert not any(lang.sentences_without_arabic(t) for t in texts if len(rt.SENT_BOUNDARY_RE.split(t)) == 1)
    clear = [t for t in texts if not re.search("[A-Za-z]", t) and re.search("[\u0621-\u064A]", t)]
    assert {lang.detect_language(t) for t in clear} == {"arabic"}


def frame(texts):
    return pd.DataFrame({"t": texts}, dtype=object, index=range(2, 2 + len(texts)))


def test_upload_counts_skipped_languages():
    prepared = up.prepare_reviews(frame(["الخدمة ممتازة. The room was clean.", "Great food. Bad service!",
                                         "el akl kan helw awy", "123"]), "t")
    assert prepared.skipped_languages == {"english": 3, "franco": 1}
    assert prepared.counts["analysed"] == 1 and prepared.counts["no_arabic"] == 3


def test_english_only_file_says_so():
    with pytest.raises(up.UploadError, match="لسه مش مدعومين"):
        up.prepare_reviews(frame(["Great food", "Bad service"]), "t")
