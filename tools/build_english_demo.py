"""Build demo_en/: English reviews of 20 restaurants for the demo dashboard and the agents.

    python tools/build_english_demo.py [--texts-only]        # needs data_local/zomato_pt_en/ and data_local/models_en/

Source: PT-EN Zomato dataset, CC BY 4.0, https://doi.org/10.17632/448d7kts3k.1, collected by Zomato Portugal. Download the file by
hand: the site does not let programs fetch it. Rule: the 20 restaurants with the most English reviews, without cafés and pastry
shops, because our English models learned from restaurants.

Names are hidden. A restaurant gets a made-up name with its kitchen, and names inside the text become [restaurant] and [name].
The words to hide are in data_local/zomato_pt_en/names.json, which stays out of git because it holds the real names.
After that the reviews take exactly the way of a file that is uploaded in the app.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import english  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402

SOURCE, OUT = ROOT / "data_local" / "zomato_pt_en", ROOT / "demo_en"
ABOUT = {"source": "PT-EN Zomato dataset, version 1, 5 August 2024, https://doi.org/10.17632/448d7kts3k.1",
         "authors": "Marcos Silva, Daniel De Olival, Alexandre Branco, Fábio Mendonça, Sheikh Shanawaz Mostafa, Fernando Morgado-Dias",
         "licence": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
         "changes": "20 restaurants selected; restaurant names replaced; names of people hidden; user columns and backslashes removed; "
                    "spaces around punctuation marks tidied; aspects and sentiment added by our models"}
SHA256 = "3abc9fd15cdf442cbfd479572f72c8e30e3c0bd1d20f4d5995a8ca7beeb2fe04"
N_RESTAURANTS, MIN_WORDS, N_SAMPLE = 20, 5, 5
COLUMNS = ["review_id", "text", "rating", "created_at", "res_id", "res_et"]      # never the columns about users
CAFE_RE = re.compile(r"caf[eé]|pastry|bakery", re.I)
# Reviews that Google called English although a part is Portuguese or Spanish. "que", "com", ... are not English words.
PORTUGUESE_RE = re.compile(r"\b(?:não|nao|muito|muita|comida|uma|com|são|que|também|restaurante|atendimento|serviço|servicio|recomendo"
                           r"|mais|para|pela|pelo|dos|das|aos|está|foi|vale|pena|ontem|sem)\b", re.I)


def read_english(archive):
    """The rows whose text was written in English (text_language "en"). One pass, nothing is extracted to disk."""
    digest = hashlib.sha256()
    with open(archive, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    assert digest.hexdigest() == SHA256, "This is not the published file."
    csv.field_size_limit(10_000_000)
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as raw:
        reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
        at = {name: i for i, name in enumerate(next(reader))}
        wanted = [at[c] for c in COLUMNS]
        rows = [[r[i] for i in wanted] for r in reader if r[at["text_language"]] == "en"]
    return pd.DataFrame(rows, columns=COLUMNS)


def is_english(text):
    return len({w.lower() for w in PORTUGUESE_RE.findall(text)}) < 3


def choose(rows):
    """-> the reviews of the restaurants with the most English reviews; a tie goes to the lower id"""
    rows = rows[rows.text.map(lambda t: len(t.split()) >= MIN_WORDS and is_english(t))]
    rows = rows[~rows.res_id.isin(rows.res_id[rows.res_et.map(lambda kind: bool(CAFE_RE.search(kind)))])]
    counts = rows.res_id.value_counts()
    chosen = sorted(counts.index, key=lambda i: (-counts[i], int(i)))[:N_RESTAURANTS]
    return rows[rows.res_id.isin(chosen)]


def tidy_spaces(text):
    """"good , friendly" -> "good, friendly" and "the service.Waiters" -> "the service. Waiters"; no word changes. An agent may quote only
    exact copies, and its model writes normal spaces. The second case also hid the end of a sentence."""
    text = re.sub(r"(?<=[\w)\]'’\"”])\s+(?=[.,!?;](?:\s|$|[^\W\d_]))", "", text)
    text = re.sub(r"(?<=[^\W\d_]{2})([,!?;])(?=[^\W\d_]|\[)", r"\1 ", text)
    return re.sub(r"(?<=[a-zà-ÿ)\]]{2})\.(?=[A-ZÀ-Þ\[])|(?<=[^\W\d_]{4})\.(?!com\b)(?=[^\W\d_]{2})", ". ", text)      # not in "to.die.for"


def hide_names(text, own, everywhere, people):
    """own: patterns for the restaurant of this review; everywhere: names that are clear in any review; people: regular expression"""
    text = re.sub(r"\\+(?=['\"])", "", text)              # the file writes it's as it\'s
    text = re.sub(r"\{uid:\d+\}", " ", text)
    text = re.sub("|".join([*own, *everywhere]), "[restaurant]", text, flags=re.I)
    text = re.sub(r"(?<!\w)@\w{3,}", "[name]", text)
    return tidy_spaces(re.sub(r"\s+", " ", re.sub(people, "[name]", text, flags=re.I))).strip()


def write_csv(path, table):
    path.write_bytes(table.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig"))


def rating_check(con):
    """Do the predicted opinions follow the stars that the customers gave? A sanity check, not an accuracy."""
    rows = pd.read_sql("SELECT r.review_id, r.rating, a.polarity FROM aspect_opinions a JOIN reviews r USING(review_id)", con)
    rows["stars"] = pd.cut(rows.rating, [0, 2.5, 3.5, 5], labels=["1 to 2.5", "3 to 3.5", "4 to 5"])
    result = {}
    for stars, group in rows.groupby("stars", observed=True):
        votes = group.groupby("review_id").polarity.agg(lambda p: (p == "positive").sum() - (p == "negative").sum())
        result[stars] = {"reviews": len(votes), "opinions": len(group),
                         "positive opinions": round(float((group.polarity == "positive").mean()), 3),
                         "negative opinions": round(float((group.polarity == "negative").mean()), 3),
                         "mostly positive reviews": round(float((votes > 0).mean()), 3),
                         "mostly negative reviews": round(float((votes < 0).mean()), 3)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts-only", action="store_true", help="write the CSV files only, without the models")
    args = parser.parse_args()
    names = json.loads((SOURCE / "names.json").read_text(encoding="utf-8"))
    everything = read_english(SOURCE / "PT-EN Zomato Dataset.zip")
    rows = choose(everything)
    missing = set(rows.res_id) - set(names["restaurants"])
    assert not missing, f"names.json has no entry for {missing}"
    own = {i: r["patterns"] for i, r in names["restaurants"].items()}
    table = pd.DataFrame({
        "restaurant": rows.res_id.map(lambda i: names["restaurants"][i]["alias"]), "date": rows.created_at, "rating": rows.rating,
        "review": [hide_names(t, own[i], names["everywhere"], names["people"]) for t, i in zip(rows.text, rows.res_id)],
        "id": rows.review_id.astype(int)}).sort_values(["restaurant", "date", "id"]).drop(columns="id")
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "reviews.csv", table)
    average = table.rating.astype(float).groupby(table.restaurant).mean().sort_values()
    sample = table[table.restaurant.isin(average.index[:N_SAMPLE])]      # the lowest ratings, so that there is something to fix
    write_csv(OUT / "sample_upload.csv", sample)
    print(f"{len(everything):,} English reviews in the file; {len(table):,} of {table.restaurant.nunique()} restaurants chosen; sample {len(sample)}")
    if args.texts_only:
        return

    from sentence_transformers import SentenceTransformer
    raw, _ = up.parse_file((OUT / "reviews.csv").read_bytes(), "reviews.csv")
    prepared = up.prepare_reviews(up.build_frame(raw), "review", "restaurant", "rating", "date", business="restaurant", english=True)
    models = english.OnDemand(english.EnglishPipeline)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        analysis = up.analyse_reviews(prepared, english.Router(None, models), SentenceTransformer(rt.E5_NAME, device=str(rt.DEVICE)),
                                      "", folder)
        stats = {**ABOUT,
                 "English reviews in the file": len(everything), "restaurants": table.restaurant.nunique(), "rows": prepared.counts,
                 "analysis": analysis.counts, "dates": [table.date.min()[:10], table.date.max()[:10]],
                 "polarity": dict(collections.Counter(p for p, in analysis.tools.con.execute("SELECT polarity FROM aspect_opinions"))),
                 "opinions by stars": rating_check(analysis.tools.con)}
        analysis.tools.con.close()
        shutil.copyfile(Path(folder) / "uploaded.sqlite", OUT / "absa.sqlite")
        np.save(OUT / "e5_embeddings.npy", analysis.tools.retriever.emb)
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1), f"\n{analysis.seconds:.0f} s for the models")


if __name__ == "__main__":
    main()
