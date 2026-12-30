"""Tests of the café models in the app (app/cafe.py). The real weights are not needed: tiny random models take their place."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertForTokenClassification, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tests")]
import cafe  # noqa: E402
import english  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402
from test_english import EnglishStub, frame  # noqa: E402
from test_upload import StubEncoder, StubPipeline  # noqa: E402

WORDS = "القهوة ممتازة والخدمة سيئة جدا الكنب مريح".split()
ARABIC, ENGLISH = "الخدمة سيئة جدا", "Service was slow!"


def save_models(folder, tasks, threshold, seed):
    torch.manual_seed(seed)
    size = {"vocab_size": 60, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 16}
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, *sorted({w for d in rt.CATEGORY_AR.values() for w in d.split()})]
    for task in tasks:
        path = folder / f"task_{task}"
        path.mkdir(parents=True)
        (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        BertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
        kind, labels = (BertForTokenClassification, 3) if task == "c" else (BertForSequenceClassification, 34 if task == "a" else 3)
        kind(BertConfig(**{**size, "vocab_size": len(vocab)}, num_labels=labels)).save_pretrained(path)
        (path / "absa_meta.json").write_text(json.dumps({"thresholds": [threshold] * 34}))
    return folder


@pytest.fixture(scope="module")
def pipes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    cpu = torch.device("cpu")
    hotel = rt.ABSAPipeline(save_models(folder / "hotel", "abc", 0.6, seed=1), device=cpu)
    weights = save_models(folder / "cafe", "ab", 0.5, seed=2)
    alone = rt.ABSAPipeline(save_models(folder / "all_cafe", "abc", 0.5, seed=2), device=cpu)      # same seed, so the same Tasks A and B
    return SimpleNamespace(folder=weights, hotel=hotel, alone=alone, cafe=cafe.CafePipeline(hotel, weights))


def test_which_model_does_which_task(pipes):
    texts, categories = [" ".join(WORDS[:2]), " ".join(WORDS[2:5])], ["FOOD_DRINKS#QUALITY", "SERVICE#GENERAL"]
    assert np.allclose(pipes.cafe.detect(texts), pipes.alone.detect(texts)) and not np.allclose(pipes.cafe.detect(texts), pipes.hotel.detect(texts))
    both = (pipes.alone.sentiment(texts, categories) + pipes.hotel.sentiment(texts, categories)) / 2
    assert np.allclose(pipes.cafe.sentiment(texts, categories), both) and not np.allclose(both, pipes.hotel.sentiment(texts, categories))
    assert pipes.cafe.targets(texts, categories) == pipes.hotel.targets(texts, categories)
    assert pipes.cafe.parts["c"] is pipes.hotel.parts["c"] and pipes.cafe.thresholds.tolist() == [0.5] * 34
    assert pipes.hotel.thresholds.tolist() == [0.6] * 34      # the hotel pipeline itself is not changed


def test_output_has_the_format_of_the_hotel_pipeline(pipes):
    result = pipes.cafe.analyze([" ".join(WORDS)])[0]
    assert result["opinions"] and all(set(o) == {"category", "aspect", "polarity", "confidence", "p_aspect", "p_polarity", "spans", "targets"}
                                      for o in result["opinions"])


def test_available_needs_both_tasks(pipes, tmp_path):
    assert cafe.available(pipes.folder) and not cafe.available(tmp_path)
    (tmp_path / "task_a").mkdir()
    (tmp_path / "task_a" / "model.safetensors").write_bytes(b"")
    assert not cafe.available(tmp_path)


@pytest.fixture
def models():
    """The routers as app.py builds them, with stubs that note every load."""
    loads = []

    def on_demand(name, stub):
        return english.OnDemand(lambda: loads.append(name) or stub())
    hotel, cafes, en = StubPipeline(), on_demand("cafe", StubPipeline), on_demand("english", EnglishStub)
    return SimpleNamespace(loads=loads, hotel=hotel, cafes=cafes, english=en, router=english.Router(lambda: hotel, en),
                           cafe_router=english.Router(cafes, en))


def test_only_cafes_load_the_cafe_models_and_english_is_shared(models):
    models.router.analyze([ARABIC, ENGLISH])
    assert models.loads == ["english"] and models.hotel.seen == [ARABIC]
    for _ in range(2):
        assert [r["sentence"] for r in models.cafe_router.analyze([ENGLISH, ARABIC])] == [ENGLISH, ARABIC]
    assert models.loads == ["english", "cafe"] and models.hotel.seen == [ARABIC] and models.cafes().seen == [ARABIC] * 2


def test_free_drops_the_models_until_they_are_needed_again(models):
    before = models.cafes()                   # an analysis that is still running holds this reference
    models.cafes.free()
    assert before.analyze([ARABIC])[0]["opinions"]
    assert models.loads == ["cafe"] and models.cafes() is not before and models.loads == ["cafe", "cafe"]


def test_cafe_upload_in_both_languages(models):
    session = up.UploadSession()
    try:
        prepared = up.prepare_reviews(frame(t=[ARABIC, ENGLISH]), "t", business="cafe", english=True)
        result = session.run(prepared, models.cafe_router, StubEncoder(), "note")
        assert result.counts["sentences"] == 2 and result.counts["english_sentences"] == 1 and models.hotel.seen == []
        assert up.dashboard_data(result, str(up.DEFAULT_ENTITY))["top_aspect"] == "SERVICE"
    finally:
        session.close()


def test_the_numbers_shown_in_the_app_are_in_the_results():
    for system in ("hotel models", "café models"):
        scores = cafe.RESULTS[system]
        assert 0 < scores["aspect_and_polarity_right"] < 1 and any(k.startswith("negative") for k in scores["aspect_and_polarity_right_by_label"])
    assert cafe.RESULTS["reviews"] > 1000
