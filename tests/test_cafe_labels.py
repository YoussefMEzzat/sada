"""Tests of the café labelling files (tools/cafe_labels.py). The sentences here are made up."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]
import cafe_labels as cl  # noqa: E402

SAMPLE = {"D001": {"id": "D001", "split": "train_dev", "sentence": "القهوة حلوة والخدمة بطيئة"},
          "T001": {"id": "T001", "split": "TEST", "sentence": "=1+1 كافيه"}}


def row(i="D001", aspect="DRINKS", polarity="positive", my_aspect=None, my_polarity=None, done="yes", **more):
    return {"id": i, "split": SAMPLE[i]["split"], "sentence": SAMPLE[i]["sentence"], "suggested_aspect": aspect,
            "suggested_polarity": polarity, "my_aspect": my_aspect, "my_polarity": my_polarity, "done": done, "notes": None, **more}


def read(*rows):
    return cl.read_labels(pd.DataFrame(rows), SAMPLE, wide=False)


def test_accept_correct_add_and_delete():
    labels, problems = read(row(), row(aspect="FOOD", my_aspect="service", my_polarity="Negative"), row(aspect="PRICE", my_aspect="DELETE"),
                            row("T001", "NONE", None))
    assert labels == {"D001": {("DRINKS", "positive"), ("SERVICE", "negative")}, "T001": {("NONE", "")}} and problems == []


def test_a_sentence_counts_only_when_all_its_rows_are_done():
    assert read(row(), row(aspect="SERVICE", done=None)) == ({}, [])


@pytest.mark.parametrize("rows, problem", [
    ([row(my_aspect="COFFEE")], "not an aspect"), ([row(aspect="NONE", polarity=None, my_aspect="FOOD")], "needs a polarity"),
    ([row(), row()], "twice"), ([row(), row(aspect="NONE", polarity=None)], "NONE together"), ([row(my_aspect="DELETE")], "every row is deleted"),
    ([row(sentence="حاجة تانية")], "sentence was changed"), ([row(split="TEST")], "split was changed"), ([row(done="ok")], "done must be"),
    ([{**row(), "id": "D999"}], "unknown id")])
def test_problems_are_reported(rows, problem):
    assert any(problem in p for p in read(*rows)[1])


def test_second_reviewer_file():
    base = {"id": "T001", "sentence": SAMPLE["T001"]["sentence"], "done": "yes", "notes": None, "aspect_1": "FOOD", "polarity_1": "neutral",
            "aspect_2": "PRICE", "polarity_2": "negative", "aspect_3": None, "polarity_3": None}
    assert cl.read_labels(pd.DataFrame([base]), SAMPLE, wide=True) == ({"T001": {("FOOD", "neutral"), ("PRICE", "negative")}}, [])


def test_agreement():
    a = {"1": {("FOOD", "positive")}, "2": {("DRINKS", "positive")}, "3": {("DRINKS", "negative")}, "4": {("NONE", "")}}
    same = cl.agreement(a, a)
    assert same["same_labels_pct"] == 100 and same["aspect_kappa"]["DRINKS"] == 1 and same["polarity_kappa"] == 1 and not same["different"]
    other = cl.agreement(a, {**a, "3": {("DRINKS", "positive")}, "4": {("FOOD", "positive")}})
    assert other["different"] == ["3", "4"] and other["aspect_kappa"]["FOOD"] == 0.5
    assert cl.agreement(a, {})["sentences"] == 0


def test_qwen_reply_parsing():
    assert cl.parse('{"DRINKS": "positive", "PARKING": "negative", "FOOD": "great"}') == {"DRINKS": "positive"}
    assert cl.parse('{"NONE": "neutral"}') == cl.parse("no idea") == {"NONE": ""}


def test_damaged_sentences():
    assert cl.DAMAGED_RE.search("قهوة غير ة") and cl.DAMAGED_RE.search("ا العريق") and not cl.DAMAGED_RE.search("قهوة و حلا ممتازة")


def review(i="D001", labels=(("DRINKS", "positive"),), unsure=False):
    return {"id": i, "labels": [list(p) for p in labels], "unsure": unsure}


def test_human_labels_win_over_claudes_review():
    assert cl.merge_labels({}, [review(unsure=True)], SAMPLE) == {"D001": {"labels": {("DRINKS", "positive")}, "source": "claude", "unsure": True}}
    human = {"D001": {("SERVICE", "negative")}, "T001": {("NONE", "")}}
    assert cl.merge_labels(human, [review()], SAMPLE) == {"D001": {"labels": {("SERVICE", "negative")}, "source": "human", "unsure": False}}


@pytest.mark.parametrize("rows", [[review("T001")], [review(), review()], [review(labels=())], [review(labels=[("DRINKS", "")])],
                                  [review(labels=[("NONE", ""), ("FOOD", "positive")])], [review(labels=[("NONE", "positive")])]])
def test_wrong_reviews_are_refused(rows):
    with pytest.raises(ValueError):
        cl.merge_labels({}, rows, SAMPLE)


def test_files_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "OUT", tmp_path)
    monkeypatch.setattr(cl, "suggestions", lambda: [(SAMPLE["D001"], {"DRINKS": "positive", "SERVICE": "negative"}, "-"),
                                                    (SAMPLE["T001"], {"NONE": ""}, "OVERALL positive")])
    cl.export()
    main = pd.read_excel(tmp_path / cl.MAIN_FILE, sheet_name="labels", dtype=str)
    second = pd.read_excel(tmp_path / cl.SECOND_FILE, sheet_name="test", dtype=str)
    assert list(main.columns) == list(cl.COLUMNS) and main.id.tolist() == ["D001", "D001", "T001"]
    assert main.sentence[2] == "=1+1 كافيه" and second.id.tolist() == ["T001"]          # text, not a formula
    assert not [c for c in second.columns if "suggest" in c or "model" in c]              # the second reviewer is not influenced
    main["done"] = second["done"] = "yes"
    assert cl.read_labels(main, SAMPLE, wide=False)[1] == []
    with pytest.raises(SystemExit):
        cl.export()                                                                       # never overwrites labels
