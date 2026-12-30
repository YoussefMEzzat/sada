"""Before / after of the clause rule (app/clauses.py). Tasks A and C are untouched; only Task B sees shorter text.

    python tools/test_clauses.py dev      # used to design the rule
    python tools/test_clauses.py test     # after the rule was fixed

Task B covers every gold opinion with its gold category, but the clause is found with the *predicted* target words, as
in the app. "Mixed" sentences hold gold opinions with different polarities.
"""
import json
import sys

import numpy as np
import torch

import test_english as E
import train_english as T
from clauses import accept, clause_of, refine_polarity, split_clauses
from english import EnglishPipeline
from runtime import CAT2ASPECT, MODELS_DIR, POLARITIES, ABSAPipeline, clean_light, collapse_polarities


def sets(split):
    en, ar = T.read_english, T.read_arabic
    if split == "dev":
        return {"English restaurants, dev": ("en", *T.split_train(*en("train"), en("test")[0], en("hotels")[0])["dev"]),
                "Arabic hotels, dev": ("ar", *T.split_train(*ar("train"), ar("test")[0], key=str.strip)["dev"])}
    return {"English restaurants, 2016 test": ("en", *en("test")), "English hotels, 2015 test": ("en", *en("hotels")),
            "Arabic hotels, 2016 test": ("ar", *ar("test"))}


def triples(sents, results):
    groups = {}
    for sid, r in zip(sents.sid, results):
        for o in r["opinions"]:
            groups.setdefault((sid, o["aspect"]), []).append(o["polarity"])
    return {(*k, collapse_polarities(v)) for k, v in groups.items()}


def f1(gold, pred):
    return round(2 * len(gold & pred) / (len(gold) + len(pred)), 4)


def measure(pipe, sents, ops, show):
    clean = dict(zip(sents.sid, sents.text.map(clean_light)))
    ops = ops.reset_index(drop=True)
    texts, y = ops.sid.map(clean).tolist(), ops.polarity.map(POLARITIES.index).to_numpy()
    before = pipe.sentiment(texts, ops.category.tolist()).argmax(1)
    pairs = list(dict.fromkeys(zip(ops.sid, ops.category)))
    found = dict(zip(pairs, pipe.targets([clean[s] for s, _ in pairs], [c for _, c in pairs])))
    others = {(s, c): [x for (s2, c2), spans in found.items() if s2 == s and CAT2ASPECT[c2] != CAT2ASPECT[c] for x in spans]
              for s, c in pairs}
    clause = [clause_of(t, found[s, c], others[s, c]) for t, s, c in zip(texts, ops.sid, ops.category)]
    rows, after = [i for i, c in enumerate(clause) if c], before.copy()
    if rows:
        new = pipe.sentiment([clause[i] for i in rows], ops.category[rows].tolist()).argmax(1)
        after[rows] = [accept(b, a) for b, a in zip(before[rows], new)]
    mixed = (ops.groupby("sid").polarity.transform("nunique") > 1).to_numpy()
    has = ops.sid.map(lambda s: len(split_clauses(clean[s])) > 1).to_numpy()

    def scores(pred):
        cm = np.zeros((3, 3))
        np.add.at(cm, (y, pred), 1)
        ok = pred == y
        return {"accuracy": round(ok.mean(), 4), "macro_f1": round(E.macro(cm), 4), "mixed_accuracy": round(ok[mixed].mean(), 4),
                "other_accuracy": round(ok[~mixed].mean(), 4)}

    whole = pipe.analyze(sents.text.tolist())
    split = refine_polarity(pipe, whole)
    gold = {}
    for o in ops.itertuples():
        gold.setdefault((o.sid, CAT2ASPECT[o.category]), []).append(o.polarity)
    gold = {(*k, collapse_polarities(v)) for k, v in gold.items()}
    if show:
        for i in np.flatnonzero(before != after):
            print("  ", "FIXED " if after[i] == y[i] else "BROKEN" if before[i] == y[i] else "wrong ", ops.category[i],
                  ops.polarity[i], "->", POLARITIES[after[i]], "|", clause[i], "|", texts[i][:170])
    return {"opinions": len(ops), "mixed_opinions": int(mixed.sum()), "mixed_with_contrast_word": int((mixed & has).sum()),
            "reclassified": len(rows), "fixed": int(((before != y) & (after == y)).sum()),
            "broken": int(((before == y) & (after != y)).sum()),
            "before": {**scores(before), "end_to_end_f1": f1(gold, triples(sents, whole))},
            "after": {**scores(after), "end_to_end_f1": f1(gold, triples(sents, split))}}


if __name__ == "__main__":
    split = sys.argv[1]
    pipes, out = {"en": EnglishPipeline, "ar": lambda: ABSAPipeline(MODELS_DIR)}, {}
    for lang in ("en", "ar"):
        pipe = pipes[lang]()
        for name, (l, sents, ops) in sets(split).items():
            if l == lang:
                print("==", name)
                out[name] = measure(pipe, sents, ops, show=split == "dev")
                print(json.dumps(out[name], indent=1, default=float))
        del pipe
        torch.cuda.empty_cache()
    if split == "test":
        (T.ROOT / "docs" / "clause_results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
