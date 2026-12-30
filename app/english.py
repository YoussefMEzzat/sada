"""English restaurant reviews: our RoBERTa (Tasks A, B) and DeBERTa-v3 (Task C) models, next to the Arabic pipeline.

Scores: docs/WEEK2_RESULTS.md. English is on for restaurants, and for cafés as an experiment (never measured there); it failed on
hotels. The weights are not in git (SemEval data is for non-commercial use), so without data_local/models_en the app stays Arabic only.
"""
import gc
import json
import threading
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

import runtime as rt
from clauses import refine_polarity
from language import has_arabic

MODELS_DIR = rt.ROOT / "data_local" / "models_en"
CHOICE = {"a": "roberta_A", "b": "roberta_B", "c": "deberta_C"}      # locked before the official test
RESULTS = json.loads((rt.ROOT / "docs" / "week2_test_results.json").read_text(encoding="utf-8"))["restaurants_2016"]
ENTITY_EN = {"HOTEL": "the place", "ROOMS": "rooms", "ROOMS_AMENITIES": "room amenities", "FACILITIES": "facilities",
             "SERVICE": "service", "LOCATION": "location", "FOOD_DRINKS": "food and drinks"}
ATTRIBUTE_EN = {"GENERAL": "in general", "MISCELLANEOUS": "other", "PRICES": "prices", "QUALITY": "quality",
                "CLEANLINESS": "cleanliness", "COMFORT": "comfort", "DESIGN_FEATURES": "design",
                "STYLE_OPTIONS": "variety and options"}


def describe(category):
    """The second segment of Tasks B and C. The models were trained with exactly these texts."""
    entity, attribute = category.split("#")
    return f"{ENTITY_EN[entity]}: {ATTRIBUTE_EN[attribute]}"


def decode_spans(tags, offsets, sequence_ids, text):
    """BIO tags to character spans. DeBERTa and XLM-R tokens can include the space before a word, so it is cut off."""
    spans, current = [], None
    for tag, (s, e), seq in zip(tags, offsets, sequence_ids):
        s += len(text[s:e]) - len(text[s:e].lstrip())
        if seq != 0 or s >= e:
            continue
        if tag == 1 or (tag == 2 and current is None):
            current = [s, e]
            spans.append(current)
        elif tag == 2:
            current[1] = e
        else:
            current = None
    return [tuple(x) for x in spans]


def available(folder=MODELS_DIR):
    return all((Path(folder) / name / "model.safetensors").exists() for name in CHOICE.values())


class EnglishPipeline(rt.ABSAPipeline):
    """Same analyze() and output format as the Arabic pipeline."""

    def __init__(self, folder=MODELS_DIR, device=rt.DEVICE, batch_size=64):
        self.device, self.batch_size, self.parts = device, batch_size, {}
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        for task, name in CHOICE.items():
            path = Path(folder) / name
            kind = AutoModelForTokenClassification if task == "c" else AutoModelForSequenceClassification
            self.parts[task] = (AutoTokenizer.from_pretrained(path),
                                kind.from_pretrained(path, dtype=dtype).to(device).eval(),
                                json.loads((path / "train_log.json").read_text(encoding="utf-8")))
        self.thresholds = np.full(len(rt.CATEGORIES), self.parts["a"][2]["dev"]["en"]["threshold"])

    def sentiment(self, texts, categories):
        logits = [l for _, l in self._run("b", texts, [describe(c) for c in categories])]
        return torch.softmax(torch.cat(logits), -1).numpy() if texts else np.zeros((0, 3))

    def targets(self, texts, categories):
        spans = []
        for enc, logits in self._run("c", texts, [describe(c) for c in categories]):
            tags = logits.argmax(-1).tolist()
            for i in range(len(tags)):
                spans.append(decode_spans(tags[i], enc["offset_mapping"][i].tolist(), enc.sequence_ids(i),
                                          texts[len(spans)]))
        return spans


class OnDemand:
    """A pipeline that is loaded when the first sentence needs it. free() drops it before the agent answers: with the café and the
    English models both on a 6 GB GPU, the agent's model was 6 times slower (docs/CAFE_RESULTS.md)."""

    def __init__(self, load):
        self._load, self._pipeline, self._lock = load, None, threading.Lock()

    def __call__(self):
        with self._lock:
            if self._pipeline is None:
                self._pipeline = self._load()
            return self._pipeline

    def free(self):
        with self._lock:
            self._pipeline = None      # an analysis that is still running keeps its own reference until it ends
        gc.collect()
        torch.cuda.empty_cache()


class Router:
    """Sends every sentence with an Arabic letter to the Arabic pipeline and the rest to the English one. Both then use the clause
    rule for mixed sentences (clauses.py). The arguments are functions that return a pipeline, such as OnDemand.
    Which sentences may come here is decided by language.sentences_to_analyse."""

    def __init__(self, arabic, english):
        self.arabic, self.english = arabic, english

    def analyze(self, sentences):
        results = [None] * len(sentences)
        for arabic in (True, False):
            rows = [i for i, s in enumerate(sentences) if has_arabic(s) == arabic]
            if rows:
                pipeline = self.arabic() if arabic else self.english()
                found = refine_polarity(pipeline, pipeline.analyze([sentences[i] for i in rows]))
                for i, result in zip(rows, found, strict=True):
                    results[i] = result
        return results
