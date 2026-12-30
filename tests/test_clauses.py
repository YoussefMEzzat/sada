"""Tests of the clause rule for sentences with mixed opinions (app/clauses.py). No models."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import clauses  # noqa: E402
import runtime as rt  # noqa: E402


@pytest.mark.parametrize("sentence, expected", [
    ("The pasta was delicious but the waiter was rude", ["The pasta was delicious", "but the waiter was rude"]),
    ("Although the food was good, the service was slow", ["Although the food was good,", "the service was slow"]),
    ("Great food. However the room was cold", ["Great food.", "However the room was cold"]),
    ("الأكل ممتاز بس الخدمة بطيئة", ["الأكل ممتاز", "بس الخدمة بطيئة"]),
    ("الموقع ممتاز ولكنه بعيد عن البحر", ["الموقع ممتاز", "ولكنه بعيد عن البحر"]),
    ("الغرفة واسعة إلا أن الحمام ضيق", ["الغرفة واسعة", "إلا أن الحمام ضيق"]),
    ("الأكل حلو بينما الخدمة سيئة", ["الأكل حلو", "بينما الخدمة سيئة"])])
def test_split(sentence, expected):
    assert [sentence[s:e].strip() for s, e in clauses.split_clauses(sentence)] == expected


@pytest.mark.parametrize("sentence", [
    "Nothing but good things to say", "We waited a while for the table", "They have not opened yet", "yet another great meal",
    "Not only tasty but also cheap", "الفطار كان كويس بس", "مش بس الأكل حلو والخدمة ممتازة", "البسكويت كان طازة جدا", "", "but"])
def test_no_split(sentence):
    assert clauses.split_clauses(sentence) == [(0, len(sentence))]


class Clauses:
    """Says negative when the text holds "rude", otherwise the given polarity."""

    def __init__(self, otherwise=0):
        self.otherwise, self.seen = otherwise, []

    def sentiment(self, texts, categories):
        self.seen += texts
        return np.eye(3)[[1 if "rude" in t else self.otherwise for t in texts]]


def result(sentence, *opinions):
    return {"sentence": sentence, "opinions": [
        {"category": c, "aspect": rt.CAT2ASPECT[c], "polarity": p, "confidence": 0.4, "p_aspect": 0.8, "p_polarity": 0.5,
         "spans": [(sentence.index(w), sentence.index(w) + len(w)) for w in words], "targets": words} for c, p, *words in opinions]}


def polarities(pipeline, r):
    return [o["polarity"] for o in clauses.refine_polarity(pipeline, [r])[0]["opinions"]]


PASTA = "The pasta was delicious but the waiter was rude"
FOOD, STAFF = "FOOD_DRINKS#QUALITY", "SERVICE#GENERAL"


def test_each_aspect_gets_its_own_clause():
    r = result(PASTA, (FOOD, "negative", "pasta"), (STAFF, "negative", "waiter"))
    pipeline = Clauses()
    new = clauses.refine_polarity(pipeline, [r])[0]["opinions"]
    assert pipeline.seen == ["The pasta was delicious", "but the waiter was rude"]
    assert [o["polarity"] for o in new] == ["positive", "negative"] and new[0]["confidence"] == 0.8
    assert r["opinions"][0]["polarity"] == "negative"       # the input is not changed


def test_whole_sentence_is_kept():
    pipeline = Clauses()
    assert polarities(pipeline, result(PASTA, (FOOD, "negative"), (STAFF, "negative", "waiter"))) == ["negative"] * 2  # no target
    assert polarities(pipeline, result(PASTA, (FOOD, "negative", "pasta"))) == ["negative"]              # nobody in the other clause
    assert polarities(pipeline, result(PASTA, (FOOD, "negative", "pasta", "waiter"), (STAFF, "negative", "waiter")))[0] == "negative"
    assert polarities(pipeline, result("The pasta and the waiter", (FOOD, "negative", "pasta"), (STAFF, "negative", "waiter"))) == ["negative"] * 2


def test_neutral_is_never_changed_or_introduced():
    pair = (STAFF, "negative", "waiter")
    assert polarities(Clauses(0), result(PASTA, (FOOD, "neutral", "pasta"), pair))[0] == "neutral"
    assert polarities(Clauses(2), result(PASTA, (FOOD, "negative", "pasta"), pair))[0] == "negative"
