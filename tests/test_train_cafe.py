"""Tests of the café training and measuring code (tools/train_cafe.py). No model is loaded; the sentences are made up."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]
import runtime as rt  # noqa: E402
import cafe_labels as cl  # noqa: E402
import train_cafe as tc  # noqa: E402

SENTS = pd.DataFrame({"sid": ["1", "2", "3"], "review": ["a", "a", "b"]})
GOLD = {("1", "PRICE", "negative"), ("2", "SERVICE", "positive"), ("3", "PRICE", "positive")}


def one_hot(*categories):
    y = np.zeros((len(categories), len(rt.CATEGORIES)))
    y[range(len(categories)), [rt.CATEGORIES.index(c) for c in categories]] = 1
    return y


def test_every_label_has_a_category_of_the_app():
    assert set(tc.CATEGORY) == set(cl.ASPECTS) - {"NONE"} and set(tc.CATEGORY.values()) <= set(rt.CATEGORIES)


def test_counts_and_gain():
    before, after = tc.per_review(SENTS, GOLD, {("1", "PRICE", "positive")}), tc.per_review(SENTS, GOLD, GOLD)
    assert before.tolist() == [[0, 1, 2], [0, 0, 1]] and after.tolist() == [[2, 2, 2], [1, 1, 1]]
    assert tc.gain(before, after, tc.f1) == {"gain": 1.0, "ci95": [1.0, 1.0]}
    assert tc.gain(after, after, tc.f1) == {"gain": 0.0, "ci95": [0.0, 0.0]}


def test_opposite_polarities_of_one_aspect_become_mixed():
    assert tc.triples([("1", "FOOD_DRINKS", "positive"), ("1", "FOOD_DRINKS", "negative"), ("1", "PRICE", "negative")]) == {
        ("1", "FOOD_DRINKS", "mixed"), ("1", "PRICE", "negative")}


def test_cafe_score_counts_aspects_not_categories():
    y = one_hot("FOOD_DRINKS#QUALITY", "SERVICE#GENERAL")
    probs = 0.1 + 0.7 * one_hot("FOOD_DRINKS#STYLE_OPTIONS", "SERVICE#GENERAL")      # another category of the same aspect
    found = tc.score_a("cafe", y, probs)
    assert found["score"] == found["exact_sentences"] == 1 and 0.1 < found["threshold"] <= 0.8
    assert found["recall"] == {"SERVICE": "1/1", "FOOD_DRINKS": "1/1"}
    assert tc.score_a("hotel", y, probs)["score"] < 1 and tc.score_a("cafe", y, probs, threshold=0.9)["score"] == 0


def test_polarity_is_the_average_of_both_models(monkeypatch):
    monkeypatch.setattr(rt.ABSAPipeline, "sentiment", lambda self, texts, categories: np.array([[0.7, 0.3, 0.0]]))
    pipe = tc.CafePipeline.__new__(tc.CafePipeline)
    pipe.hotel, pipe.average = SimpleNamespace(sentiment=lambda texts, categories: np.array([[0.1, 0.9, 0.0]])), True
    assert np.allclose(pipe.sentiment(["x"], ["SERVICE#GENERAL"]), [[0.4, 0.6, 0.0]])
    alone = tc.variant(pipe, average=False)
    assert np.allclose(alone.sentiment(["x"], ["SERVICE#GENERAL"]), [[0.7, 0.3, 0.0]]) and pipe.average is True


@pytest.fixture
def files(tmp_path, monkeypatch):
    """20 train/dev sentences of 10 reviews, one TEST and one tune sentence."""
    rows = [{"id": f"D{n:03}", "split": "train_dev", "sentence": f"جملة تدريب رقم {n}", "group": n // 2} for n in range(20)]
    rows += [{"id": "T001", "split": "TEST", "sentence": "الشاي كان بارد جدا اليوم", "group": 90},
             {"id": "X001", "split": "tune", "sentence": "الكنب مريح والاضاءة هادية", "group": 91}]
    (tmp_path / "sample.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(cl, "OUT", tmp_path)
    monkeypatch.setattr(cl, "N_TRAIN", 20)
    labels = {r["id"]: {"labels": {("NONE", "")} if r["id"] == "D000" else {("DRINKS", "positive"), ("PRICE", "negative")}} for r in rows[:20]}
    monkeypatch.setattr(cl, "train_labels", lambda: labels)
    return labels


def test_split_keeps_a_review_on_one_side(files):
    split = tc.cafe_split()
    (train, train_ops), (dev, dev_ops) = split["train"], split["dev"]
    assert len(train) == 16 and len(dev) == 4 and not set(train.group) & set(dev.group)
    assert set(train_ops.sid) <= set(train.sid) and set(dev_ops.sid) <= set(dev.sid)
    ops = pd.concat([train_ops, dev_ops])
    assert "D000" not in set(ops.sid) and set(ops.category) == {"FOOD_DRINKS#QUALITY", "FOOD_DRINKS#PRICES"} and len(ops) == 38


def test_a_test_sentence_can_never_be_trained_on(files):
    files["T001"] = files.pop("D001")
    with pytest.raises(AssertionError):
        tc.cafe_split()


def test_unseen_reviews_share_nothing_with_train_or_test(files, monkeypatch):
    texts = ["جملة تدريب رقم 7. والباقي كلام جديد خالص", "الشاي كان بارد جداً اليوم!!", "الكنب مريح والاضاءة هادية", "مواقف السيارات بعيدة"]
    monkeypatch.setattr(tc, "load", lambda path: (pd.DataFrame({"text": texts, "aspect": "الخدمة", "polarity": "سلبي"}), {}))
    assert tc.unseen_reviews().text.tolist() == texts[2:]
