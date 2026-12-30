"""Measure the current hotel models on the public café reviews (Zenodo 17781916). No training, no tuning.

    python tools/measure_cafe.py data_local/cafe_zenodo_17781916/cleaned01_fixed.xlsx

Prints JSON with aggregate numbers only (add --show-errors N to print examples locally; do not commit them).
Each review has ONE labelled aspect, even when it mentions several. So an extra predicted aspect may be right, precision
and F1 cannot be computed, and the scores below are recalls: they are not comparable with the SemEval F1.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import runtime as rt  # noqa: E402

POLARITY = {"ايجابي": "positive", "سلبي": "negative", "محايد": "neutral"}
# Café aspect -> (our aspects that count as a hit, category used to test Task B alone).
# "الجلسات" (lounge) has no exact match: its rows are about seating, the place in general and its location.
ASPECTS = {"المأكولات": (("FOOD_DRINKS",), "FOOD_DRINKS#QUALITY"), "المشروبات": (("FOOD_DRINKS",), "FOOD_DRINKS#QUALITY"),
           "الخدمة": (("SERVICE",), "SERVICE#GENERAL"), "الاسعار": (("PRICE",), "FOOD_DRINKS#PRICES"),
           "الجلسات": (("FACILITIES", "HOTEL", "LOCATION"), "FACILITIES#GENERAL")}
# Some rows end with their own labels, e.g. "...;الخدمة;سلبي" (also spelled سلبى, or with ":" as separator).
LEAK_RE = re.compile(rf"[;:]\s*({'|'.join(ASPECTS)})\s*;\s*(ايجابي|سلبي|سلبى|محايد)?\W*$")


def load(path):
    """-> (clean frame, counts). Removes labels leaked into the text, then duplicates and contradictory copies."""
    df = pd.read_excel(path).rename(columns={"Review": "text", "Attribute": "aspect", "Result": "polarity"})
    df["text"] = df.text.astype(str)
    leaks = df.text.str.extract(LEAK_RE)
    has_leak = leaks[0].notna()
    counts = {"rows": len(df), "label_leaked_into_text": int(has_leak.sum()),
              "leaked_label_differs_from_column": int((has_leak & ((leaks[0] != df.aspect) | (
                  leaks[1].notna() & (leaks[1].str.replace("ى", "ي") != df.polarity)))).sum())}
    df["text"] = df.text.str.replace(LEAK_RE, "", regex=True)
    counts["leak_left_after_cleaning"] = int(df.text.str.contains(rf"[;:]\s*(?:{'|'.join(ASPECTS)})\s*;").sum())
    df["key"] = df.text.str.replace(r"\s+", " ", regex=True).str.strip()
    clash = df.groupby("key")[["aspect", "polarity"]].transform("nunique").max(axis=1) > 1
    counts["rows_with_contradictory_copies"] = int(clash.sum())
    df = df[~clash]
    counts["exact_duplicates"] = int(df.duplicated("key").sum())
    df = df.drop_duplicates("key").reset_index(drop=True)
    counts["rows_measured"] = len(df)
    return df, counts


def pct(values):
    """Percentage with a 95% bootstrap interval over reviews."""
    v = np.asarray(values, float)
    means = np.random.default_rng(rt.SEED).choice(v, (1000, len(v))).mean(axis=1)
    return {"pct": round(100 * v.mean(), 1), "ci95": [round(100 * float(q), 1) for q in np.quantile(means, [.025, .975])],
            "n": len(v)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xlsx")
    parser.add_argument("--show-errors", type=int, default=0)
    args = parser.parse_args()
    df, counts = load(args.xlsx)
    pipeline = rt.ABSAPipeline(rt.MODELS_DIR)

    # Same path as the upload tab: split into sentences, analyse, join per review.
    rows = [(i, s) for i, t in enumerate(df.text) for s in rt.split_sentences(t) if not rt.is_no_complaint(s)]
    found = [[] for _ in range(len(df))]
    for (i, _), result in zip(rows, pipeline.analyze([s for _, s in rows])):
        found[i] += result["opinions"]
    df["gold"] = df.polarity.map(POLARITY)
    hit, predicted = [], []
    for opinions, aspect in zip(found, df.aspect):
        polarities = [o["polarity"] for o in opinions if o["aspect"] in ASPECTS[aspect][0]]
        hit.append(bool(polarities))
        predicted.append(rt.collapse_polarities(polarities) if polarities else None)
    df["hit"], df["predicted"] = hit, predicted
    df["both"] = df.predicted == df.gold
    df["nothing"] = [not o for o in found]
    df["impossible"] = [any(o["aspect"] in ("ROOMS", "ROOMS_AMENITIES") for o in ops) for ops in found]
    # Task B alone: the right aspect is given, so this isolates the sentiment model.
    p = pipeline.sentiment([rt.clean_light(t) for t in df.text], [ASPECTS[a][1] for a in df.aspect])
    df["task_b"] = [rt.POLARITIES[k] for k in p.argmax(axis=1)]
    labels = rt.POLARITIES

    def scores(d):
        h = d[d.hit]
        return {"aspect_found": pct(d.hit), "aspect_and_polarity_right": pct(d.both),
                "polarity_right_when_aspect_found": pct(h.both),
                "polarity_right_given_aspect": pct(d.task_b == d.gold)}

    report = {"data": counts, "all": scores(df), "without_lounge": scores(df[df.aspect != "الجلسات"]),
              "by_aspect": {a: scores(d) for a, d in df.groupby("aspect")},
              "no_opinion_at_all": pct(df.nothing), "room_aspect_predicted": pct(df.impossible),
              "lounge_found_as_facilities_only": pct([any(o["aspect"] == "FACILITIES" for o in ops) for ops, a in
                                                      zip(found, df.aspect) if a == "الجلسات"]),
              "always_positive_baseline": pct(df.gold == "positive"),
              "task_b_macro_f1": round(f1_score(df.gold, df.task_b, labels=labels, average="macro"), 3),
              "task_b_recall": {k: pct(d.task_b == k) for k, d in df.groupby("gold")},
              "task_b_confusion_rows_gold": pd.crosstab(df.gold, df.task_b).to_dict("index")}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.show_errors:
        n = args.show_errors
        df["aspects"] = [",".join(sorted({o["aspect"] for o in ops})) for ops in found]
        print("\n# polarity disagreements")
        print(df[df.task_b != df.gold].sample(n, random_state=1)[["key", "gold", "task_b"]].to_string(max_colwidth=120))
        print("\n# aspect not found")
        print(df[~df.hit].sample(n, random_state=1)[["key", "aspect", "aspects"]].to_string(max_colwidth=120))


if __name__ == "__main__":
    main()
