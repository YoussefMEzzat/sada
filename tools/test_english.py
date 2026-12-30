"""Official test of the chosen English models. It runs once: the results file is never overwritten.

    python tools/test_english.py dev     # rehearsal on dev, must reproduce the training log
    python tools/test_english.py test    # 2016 restaurants and 2015 hotels

Same metric definitions as the Arabic notebook (sections 5.1 and 8.2 to 8.4). Task B is scored on every gold opinion.
Confidence intervals resample whole reviews, because sentences of one review are not independent.
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

import train_english as T
from runtime import ASPECTS, CAT2ASPECT, CATEGORIES, POLARITIES, SEED, clean_light, collapse_polarities, collapse_probs

# Chosen on dev, 23 December 2026 (docs/WEEK2_RESULTS.md).
CHOICE = {"A": ("roberta", 44), "B": ("roberta", 44), "C": ("deberta", 43)}
RESULTS = T.ROOT / "docs" / "week2_test_results.json"
PREDICTIONS = T.LOCAL / "english_test_predictions.json"


def load(task):
    encoder, seed = CHOICE[task]
    folder = T.BEST / f"{encoder}_{task}"
    log = json.loads((folder / "train_log.json").read_text())
    assert log["seed"] == seed, folder
    kind = T.AutoModelForTokenClassification if task == "C" else T.AutoModelForSequenceClassification
    return (kind.from_pretrained(folder, dtype=torch.float32).to("cuda").eval(),
            T.AutoTokenizer.from_pretrained(folder), log)


def f1(counts):
    """counts: [correct, predicted, gold]"""
    return float(2 * counts[0] / max(counts[1] + counts[2], 1))


def prf(counts):
    tp, n_pred, n_gold = (int(x) for x in counts)
    return {"precision": round(tp / max(n_pred, 1), 4), "recall": round(tp / max(n_gold, 1), 4),
            "f1": round(f1(counts), 4), "correct": tp, "predicted": n_pred, "gold": n_gold}


def macro(cm):
    return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def with_ci(values, rows, reviews, metric):
    """values: counts per row, rows: the review of each row. 1,000 resamples of reviews."""
    ids = {r: i for i, r in enumerate(reviews)}
    per_review = np.zeros((len(reviews), *values.shape[1:]))
    np.add.at(per_review, [ids[r] for r in rows], values)
    rng = np.random.default_rng(SEED)
    draws = [metric(per_review[rng.integers(0, len(reviews), len(reviews))].sum(0)) for _ in range(1000)]
    return [round(float(x), 4) for x in np.percentile(draws, [2.5, 97.5])]


def score(sents, ops, models, train_categories, every_opinion=True):
    device, reviews = torch.device("cuda"), sents.rid.unique().tolist()
    review_of, clean = dict(zip(sents.sid, sents.rid)), dict(zip(sents.sid, sents.text.map(clean_light)))
    tables = T.tables(sents, ops, "en")
    out = {"reviews": len(reviews), "sentences": len(sents), "opinions": len(ops),
           "opinions_in_categories_never_trained": int((~ops.category.isin(train_categories)).sum())}

    model, tokenizer, log = models["A"]
    y = np.stack(tables["A"].y.values).astype(bool)
    pred = T.predict(model, "A", tokenizer, tables["A"], device) >= log["dev"]["en"]["threshold"]
    y9, pred9 = collapse_probs(y.astype(float)) > 0.5, collapse_probs(pred.astype(float)) > 0.5
    used = np.flatnonzero(y.any(axis=0))
    out["A"] = {}
    for name, g, p in (("34", y, pred), ("9", y9, pred9)):
        counts = np.stack([(g & p).sum(1), p.sum(1), g.sum(1)], axis=1)
        out["A"][name] = {**prf(counts.sum(0)), "ci95": with_ci(counts, sents.rid, reviews, f1)}
    out["A"]["macro_f1_present_categories"] = round(f1_score(y[:, used], pred[:, used], average="macro", zero_division=0), 4)
    p, r, f, n = precision_recall_fscore_support(y9, pred9, average=None, zero_division=0)
    out["A"]["per_aspect"] = {a: {"precision": round(p[i], 3), "recall": round(r[i], 3), "f1": round(f[i], 3),
                                  "support": int(n[i]), "predicted": int(pred9[:, i].sum())} for i, a in enumerate(ASPECTS)}

    model, tokenizer, _ = models["B"]
    b = ops.reset_index(drop=True)
    if not every_opinion:       # the dev table of the training log
        b = b[b.groupby(["sid", "category"]).polarity.transform("nunique") == 1].drop_duplicates(["sid", "category"])
    b = b.assign(text=b.sid.map(clean), pair=[T.describe(c, "en") for c in b.category],
                 y=b.polarity.map(POLARITIES.index))
    pol = T.predict(model, "B", tokenizer, b, device)
    cm = confusion_matrix(b.y, pol, labels=[0, 1, 2])
    each = np.zeros((len(b), 3, 3))
    each[np.arange(len(b)), b.y, pol] = 1
    rows = b.sid.map(review_of)
    out["B"] = {"accuracy": round(float((b.y == pol).mean()), 4),
                "accuracy_ci95": with_ci(each, rows, reviews, lambda m: np.trace(m) / m.sum()),
                "macro_f1": round(macro(cm), 4), "macro_f1_ci95": with_ci(each, rows, reviews, macro),
                "per_class_f1": dict(zip(POLARITIES, f1_score(b.y, pol, average=None, labels=[0, 1, 2],
                                                              zero_division=0).round(4).tolist())),
                "support": dict(zip(POLARITIES, cm.sum(1).tolist())), "confusion": cm.tolist()}

    model, tokenizer, _ = models["C"]
    c = tables["C"]
    c_rows = [review_of[sid] for (sid, _), _ in ops.groupby(["sid", "category"], sort=False)]
    spans = T.predict(model, "C", tokenizer, c, device)
    exact = np.array([[len(set(g) & set(s)), len(s), len(g)] for g, s in zip(c.y, spans)])
    touch = lambda x, others: any(x[0] < o[1] and o[0] < x[1] for o in others)  # noqa: E731
    hit_p = sum(touch(x, g) for g, s in zip(c.y, spans) for x in s)
    hit_g = sum(touch(x, s) for g, s in zip(c.y, spans) for x in g)
    pp, rr = hit_p / max(exact[:, 1].sum(), 1), hit_g / max(exact[:, 2].sum(), 1)
    out["C"] = {"exact": {**prf(exact.sum(0)), "ci95": with_ci(exact, c_rows, reviews, f1)},
                "partial": {"precision": round(pp, 4), "recall": round(rr, 4), "f1": round(2 * pp * rr / max(pp + rr, 1e-9), 4)}}

    # End to end: polarity for the predicted categories, then triples
    pairs = [(sid, CATEGORIES[j]) for i, sid in enumerate(sents.sid) for j in np.flatnonzero(pred[i])]
    model, tokenizer, _ = models["B"]
    e = T.pd.DataFrame({"text": [clean[s] for s, _ in pairs], "pair": [T.describe(x, "en") for _, x in pairs], "y": 0})
    got = {(s, x, POLARITIES[k]) for (s, x), k in zip(pairs, T.predict(model, "B", tokenizer, e, device))}
    gold = {(o.sid, o.category, o.polarity) for o in ops.itertuples()}

    def by_aspect(triples):
        groups = {}
        for sid, cat, polarity in triples:
            groups.setdefault((sid, CAT2ASPECT[cat]), []).append(polarity)
        return {(sid, a, collapse_polarities(ps)) for (sid, a), ps in groups.items()}

    out["end_to_end"] = {}
    for name, g, s in (("34", gold, got), ("9", by_aspect(gold), by_aspect(got))):
        counts = np.zeros((len(sents), 3))
        row = {sid: i for i, sid in enumerate(sents.sid)}
        for col, group in enumerate((g & s, s, g)):
            for triple in group:
                counts[row[triple[0]], col] += 1
        out["end_to_end"][name] = {**prf(counts.sum(0)), "ci95": with_ci(counts, sents.rid, reviews, f1)}
    raw = {"A": pred.astype(int).tolist(), "B": pol.tolist(), "C": spans, "end_to_end": sorted(got)}
    return out, raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    split = parser.parse_args().split
    if split == "test" and RESULTS.exists():
        raise SystemExit(f"The official test was already run: {RESULTS}")
    parts = T.split_train(*T.read_english("train"), T.read_english("test")[0], T.read_english("hotels")[0])
    trained = set(parts["train"][1].category)
    models = {task: load(task) for task in "ABC"}
    if split == "dev":
        out, _ = score(*parts["dev"], models, trained, every_opinion=False)
        logs = {t: models[t][2]["dev"]["en"] for t in "ABC"}
        assert abs(out["A"]["34"]["f1"] - logs["A"]["micro_f1"]) < 2e-4
        assert abs(out["A"]["macro_f1_present_categories"] - logs["A"]["score"]) < 2e-4
        assert abs(out["B"]["macro_f1"] - logs["B"]["score"]) < 2e-4
        assert abs(out["C"]["exact"]["f1"] - logs["C"]["score"]) < 2e-4
        print(json.dumps(out))
        print("Rehearsal matches the training log.")
    else:
        results, raw = {}, {}
        for name, file in (("restaurants_2016", "test"), ("hotels_2015", "hotels")):
            results[name], raw[name] = score(*T.read_english(file), models, trained)
        PREDICTIONS.write_text(json.dumps(raw))
        RESULTS.write_text(json.dumps({"choice": CHOICE, **results}, indent=1))
        print(json.dumps(results, indent=1))
