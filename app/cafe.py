"""Arabic café reviews: our café models for Tasks A and B, beside the hotel models.

Scores: docs/CAFE_RESULTS.md; tools/train_cafe.py trains and measures this same class. The weights are not in git (the
training reviews were collected from Google Maps), so without data_local/models_cafe the app does not offer cafés.
"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import runtime as rt

MODELS_DIR = rt.ROOT / "data_local" / "models_cafe"
RESULTS = json.loads((rt.ROOT / "docs" / "cafe_training_results.json").read_text(encoding="utf-8"))[
    "unseen public reviews, labels of other people"]


def available(folder=MODELS_DIR):
    return all((Path(folder) / f"task_{task}" / "model.safetensors").exists() for task in "ab")


class CafePipeline(rt.ABSAPipeline):
    """The café models beside the loaded hotel models. Task A: the café model. Task B: the average of both models, because
    the café model alone misses more complaints. Task C (target words): the hotel model, it was not retrained."""

    def __init__(self, hotel, folder=MODELS_DIR, average=True):
        self.hotel, self.average, self.device, self.batch_size = hotel, average, hotel.device, hotel.batch_size
        self.parts = dict(hotel.parts)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        for task in "ab":
            path = Path(folder) / f"task_{task}"
            model = AutoModelForSequenceClassification.from_pretrained(path, dtype=dtype).to(self.device).eval()
            self.parts[task] = (AutoTokenizer.from_pretrained(path), model, json.loads((path / "absa_meta.json").read_text(encoding="utf-8")))
        self.thresholds = np.array(self.parts["a"][2]["thresholds"])

    def sentiment(self, texts, categories):
        probs = super().sentiment(texts, categories)
        return (probs + self.hotel.sentiment(texts, categories)) / 2 if self.average else probs
