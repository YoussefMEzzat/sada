"""Café Tasks A and B (week 3): train on the Arabic hotel data plus the café train/dev labels.

    python tools/train_cafe.py trial     # one small run per task, saves nothing
    python tools/train_cafe.py train     # all runs; finished runs are skipped, so it can be resumed
    python tools/train_cafe.py compare   # before / after: café dev, unseen public reviews, hotel dev

Every choice uses dev only: 20% of the 700 café sentences, split by review, and the hotel dev set of the notebook.
The 300 café TEST sentences are only read to keep their reviews out. The café labels come from Claude's review, not from people
(docs/ROADMAP.md), so dev scores show agreement with those labels.
The best model per task goes to data_local/models_cafe/ (outside git). models/ is only read.
"""
import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import train_english as T  # sets the paths first
import numpy as np
import pandas as pd
import torch
from rapidfuzz import fuzz, process
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import cafe_labels as cl
from cafe import MODELS_DIR as BEST, CafePipeline
from clauses import refine_polarity
from measure_cafe import ASPECTS as PUBLIC, POLARITY, load
from runtime import (ASPECTS, CAT2ASPECT, CATEGORIES, CATEGORY_AR, MODELS_DIR, POLARITIES, SEED, ABSAPipeline, clean_light,
                     collapse_polarities, collapse_probs, is_no_complaint, set_seed, split_sentences)

ARABERT = Path.home() / ".cache/huggingface/hub/models--aubmindlab--bert-base-arabertv02/snapshots"
RUNS = T.LOCAL / "cafe_runs.jsonl"
RESULTS = T.ROOT / "docs" / "cafe_training_results.json"
CATEGORY = {"DRINKS": "FOOD_DRINKS#QUALITY", "FOOD": "FOOD_DRINKS#QUALITY", "PRICE": "FOOD_DRINKS#PRICES", "SERVICE": "SERVICE#GENERAL",
            "AMBIENCE": "FACILITIES#GENERAL", "CLEANLINESS": "HOTEL#CLEANLINESS", "LOCATION": "LOCATION#GENERAL", "OVERALL": "HOTEL#GENERAL"}
# name -> (start weights, copies of each café sentence per epoch, learning rates, epochs)
CONFIGS = {"base_x1": ("base", 1, {"A": 5e-5, "B": 3e-5}, 6), "base_x3": ("base", 3, {"A": 5e-5, "B": 3e-5}, 6),
           "hotel_x3": ("hotel", 3, {"A": 2e-5, "B": 2e-5}, 4)}
GRID = np.round(np.arange(0.05, 0.95, 0.05), 2)


def cafe_split():
    """-> {"train"/"dev": (sentences, opinions)} from the train/dev labels; one review stays on one side."""
    labels = cl.train_labels()
    rows = [r for r in json.loads((cl.OUT / "sample.json").read_text(encoding="utf-8")) if r["id"] in labels]
    assert len(rows) == cl.N_TRAIN and all(r["split"] == "train_dev" for r in rows)
    sents = pd.DataFrame([{"sid": r["id"], "text": r["sentence"], "group": r["group"]} for r in rows])
    ops = pd.DataFrame([{"sid": i, "category": CATEGORY[a], "polarity": p, "target": "NULL", "start": 0, "end": 0}
                        for i, x in labels.items() for a, p in sorted(x["labels"]) if a != "NONE"])
    train, dev = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(sents, groups=sents.group))
    return {k: (part := sents.iloc[idx].reset_index(drop=True), ops[ops.sid.isin(part.sid)]) for k, idx in (("train", train), ("dev", dev))}


def load_data():
    """-> {"train"/"dev": {"hotel"/"cafe": {"A"/"B": table}}}"""
    hotel = T.split_train(*T.read_arabic("train"), T.read_arabic("test")[0], key=str.strip)
    cafe = cafe_split()
    return {s: {"hotel": T.tables(*hotel[s], "ar"), "cafe": T.tables(*cafe[s], "ar")} for s in ("train", "dev")}


def by_aspect(y34):
    return collapse_probs(np.asarray(y34, dtype=float))


def score_a(domain, y, probs, threshold=None):
    """Hotels: macro-F1 over the 34 categories, as in the notebook. Cafés: micro-F1 over aspects, because dev has only a
    handful of sentences for the rare ones. threshold=None picks the best one on this same data."""
    def f1(t):
        if domain == "hotel":
            return f1_score(y, probs >= t, average="macro", zero_division=0)
        return f1_score(by_aspect(y) > 0, by_aspect(probs >= t) > 0, average="micro", zero_division=0)
    t = float(max(GRID, key=f1)) if threshold is None else threshold
    out = {"score": f1(t)}
    if threshold is None:
        out["threshold"] = t
    if domain == "cafe":
        gold, pred = by_aspect(y) > 0, by_aspect(probs >= t) > 0
        out["exact_sentences"] = float((gold == pred).all(1).mean())
        out["recall"] = {a: f"{int((gold & pred)[:, k].sum())}/{int(gold[:, k].sum())}" for k, a in enumerate(ASPECTS) if gold[:, k].any()}
    return out


def score_b(y, pred):
    return {"score": f1_score(y, pred, average="macro"), "accuracy": float((np.asarray(y) == pred).mean()),
            "recall_pos_neg_neu": [f"{int(((pred == k) & (y == k)).sum())}/{int((y == k).sum())}" for k in range(3)]}


def rounded(x):
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def evaluate(model, task, tokenizer, dev):
    out = {}
    for domain, tables in dev.items():
        df = tables[task]
        pred = T.predict(model, task, tokenizer, df, torch.device("cuda"))
        out[domain] = score_a(domain, np.stack(df.y.values), pred) if task == "A" else score_b(df.y.to_numpy(), pred)
    return rounded(out)


def finished():
    return [json.loads(line) for line in RUNS.read_text().splitlines()] if RUNS.exists() else []


def save(record, state, model, tokenizer):
    """Keep only the best model per task, with the metadata that ABSAPipeline reads."""
    folder = BEST / f"task_{record['task'].lower()}"
    log = folder / "train_log.json"
    if log.exists() and json.loads(log.read_text())["dev_score"] >= record["dev_score"]:
        return False
    if shutil.disk_usage(T.LOCAL).free < 1.5 * 2**30:
        raise SystemExit("Less than 1.5 GB free on the disk: stopped before saving.")
    new = BEST / f"new_{folder.name}"
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(new, state_dict=state)
    tokenizer.save_pretrained(new)
    meta = json.loads((MODELS_DIR / folder.name / "absa_meta.json").read_text(encoding="utf-8"))
    meta["run"] = f"cafe_{record['task']}_{record['config']}_s{record['seed']}"
    if record["task"] == "A":
        meta["thresholds"] = [record["dev"]["cafe"]["threshold"]] * len(CATEGORIES)
        meta["hotel_threshold"] = record["dev"]["hotel"]["threshold"]
    (new / "absa_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (new / "train_log.json").write_text(json.dumps(record, indent=1))
    for _ in range(10):       # OneDrive or the antivirus can hold a file for a moment
        try:
            if folder.exists():
                shutil.rmtree(folder)
            new.rename(folder)
            return True
        except PermissionError:
            time.sleep(3)
    raise SystemExit(f"Could not move {new} to {folder}")


def run(task, config, seed, data, trial=False):
    for done in finished():
        if not trial and (done["task"], done["config"], done["seed"]) == (task, config, seed):
            return done
    start, copies, rates, n_epochs = CONFIGS[config]
    source = next(p for p in ARABERT.iterdir()) if start == "base" else MODELS_DIR / f"task_{task.lower()}"
    train = pd.concat([data["train"]["hotel"][task]] + [data["train"]["cafe"][task]] * copies, ignore_index=True)
    dev = data["dev"]
    if trial:
        train, n_epochs = train.sample(480, random_state=SEED), 1
    device = torch.device("cuda")
    set_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=34 if task == "A" else 3, dtype=torch.float32).to(device)
    loss_fn = T.make_loss(task, train, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rates[task], weight_decay=0.01)
    steps = n_epochs * int(np.ceil(len(train) / T.BATCH))
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler()
    best, state, bad, epochs, t0 = {"dev_score": -1.0}, None, 0, [], time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        model.train()
        order, losses = train.sample(frac=1, random_state=1000 * seed + epoch), []
        for i in range(0, len(order), T.BATCH):
            inputs, labels = T.make_batch(task, tokenizer, order.iloc[i:i + T.BATCH], device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        if not np.isfinite(losses).all():
            raise SystemExit(f"Non-finite loss: {task} {config} seed={seed}. Nothing from this run is saved.")
        scores = evaluate(model, task, tokenizer, dev)
        score = round((scores["hotel"]["score"] + scores["cafe"]["score"]) / 2, 4)
        epochs.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "hotel": scores["hotel"]["score"], "cafe": scores["cafe"]["score"]})
        if score > best["dev_score"]:
            best, bad = {"dev_score": score, "best_epoch": epoch, "dev": scores}, 0
            state = {k: v.detach().half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= T.PATIENCE:
                break
    record = {"task": task, "config": config, "seed": seed, "lr": rates[task], **best, "epochs": epochs, "train_rows": len(train),
              "minutes": round((time.perf_counter() - t0) / 60, 1), "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    if not trial:
        record["saved"] = save(record, state, model, tokenizer)
        with RUNS.open("a") as f:
            f.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "epochs"}, ensure_ascii=False), flush=True)
    return record


def train_all(data):
    """Three set-ups with one seed, then two more seeds of the best one."""
    BEST.mkdir(exist_ok=True)
    if sys.platform == "win32":      # no sleep while this process runs; Windows clears it when the process ends
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for task in "AB":
        top = max([run(task, c, SEED, data) for c in CONFIGS], key=lambda r: r["dev_score"])
        for seed in (SEED + 1, SEED + 2):
            run(task, top["config"], seed, data)
    print("All runs finished.", flush=True)


# ---------------- before / after ----------------
def variant(pipe, **changes):
    """The same loaded models with another setting."""
    pipe = copy.copy(pipe)
    for name, value in changes.items():
        setattr(pipe, name, value)
    return pipe


def analyze(pipe, sentences):
    """As the app runs it, with the clause rule."""
    return refine_polarity(pipe, pipe.analyze(sentences))


def triples(opinions):
    """(sentence, aspect, polarity) of every opinion -> one per aspect; different polarities become "mixed"."""
    found = {}
    for sid, aspect, polarity in opinions:
        found.setdefault((sid, aspect), []).append(polarity)
    return {(*k, collapse_polarities(v)) for k, v in found.items()}


def per_review(sents, gold, pred):
    """[correct, predicted, gold] for each review."""
    review, rows = dict(zip(sents.sid, sents.review)), {r: k for k, r in enumerate(dict.fromkeys(sents.review))}
    out = np.zeros((len(rows), 3))
    for column, items in enumerate((gold & pred, pred, gold)):
        for item in items:
            out[rows[review[item[0]]], column] += 1
    return out


def f1(c):
    return 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)


def rate(c):
    return c[..., 0] / np.maximum(c[..., 1], 1)


def gain(before, after, metric):
    """Improvement with its 95% bootstrap interval. Whole reviews are drawn, the same ones for both systems."""
    index = np.random.default_rng(SEED).integers(0, len(before), (1000, len(before)))
    low, high = np.percentile(metric(after[index].sum(1)) - metric(before[index].sum(1)), [2.5, 97.5])
    return {"gain": float(metric(after.sum(0)) - metric(before.sum(0))), "ci95": [round(float(low), 4), round(float(high), 4)]}


def score_opinions(pipe, sents, ops):
    """-> (scores, per-review counts). Whole pipeline against fully labelled sentences, and Task B alone."""
    results = analyze(pipe, sents.text.tolist())
    gold = triples((o.sid, CAT2ASPECT[o.category], o.polarity) for o in ops.itertuples())
    pred = triples((sid, o["aspect"], o["polarity"]) for sid, r in zip(sents.sid, results) for o in r["opinions"])
    aspects = [{t[:2] for t in items} for items in (gold, pred)]
    counts = {"end to end": per_review(sents, gold, pred), "aspects": per_review(sents, *aspects)}
    differ = {t[0] for t in gold ^ pred}
    pairs, name = T.tables(sents, ops, "ar")["B"], {v: k for k, v in CATEGORY_AR.items()}
    polarity = pipe.sentiment(pairs.text.tolist(), [name[p] for p in pairs.pair]).argmax(1)
    total = counts["aspects"].sum(0)
    out = {"end_to_end_f1": f1(counts["end to end"].sum(0)), "aspect_f1": f1(total), "aspect_precision": total[0] / max(total[1], 1),
           "aspect_recall": total[0] / max(total[2], 1), "sentences_fully_right": f"{len(sents) - len(differ)}/{len(sents)}",
           "polarity_given_aspect": score_b(pairs.y.to_numpy(), polarity),
           "by_aspect": {a: "found {}/{}, wrong {}".format(*(sum(t[1] == a for t in x) for x in (aspects[0] & aspects[1], aspects[0], aspects[1] - aspects[0])))
                         for a in ASPECTS if any(t[1] == a for t in aspects[0] | aspects[1])}}
    return rounded(out), counts


def unseen_reviews():
    """Public reviews without any sentence, or near-copy of one, from train/dev or TEST. Other people labelled them (one
    aspect per review, with some label errors), so this check does not lean on Claude's labels."""
    reviews, _ = load(cl.SOURCE)
    used = [cl.key_of(r["sentence"]) for r in json.loads((cl.OUT / "sample.json").read_text(encoding="utf-8")) if r["split"] != "tune"]
    rows = [(i, cl.key_of(s)) for i, t in enumerate(reviews.text) for s in split_sentences(t)]
    near = process.cdist([k for _, k in rows], used, scorer=fuzz.token_sort_ratio, score_cutoff=cl.NEAR, workers=-1, dtype=np.uint8).any(1)
    seen = {i for (i, _), hit in zip(rows, near) if hit}
    return reviews[~reviews.index.isin(seen)].reset_index(drop=True)


def score_public(pipe, reviews):
    """-> one row per review. Only recall can be measured, so the number of aspects per review is there as a control:
    a model that names everything would also "find" the labelled aspect."""
    rows = [(i, s) for i, t in enumerate(reviews.text) for s in split_sentences(t) if not is_no_complaint(s)]
    found = [{} for _ in range(len(reviews))]
    for (i, _), result in zip(rows, analyze(pipe, [s for _, s in rows])):
        for o in result["opinions"]:
            found[i].setdefault(o["aspect"], []).append(o["polarity"])
    out = pd.DataFrame({"aspect": reviews.aspect, "gold": reviews.polarity.map(POLARITY), "named": [len(f) for f in found]})
    said = [[p for a in PUBLIC[aspect][0] for p in f.get(a, [])] for aspect, f in zip(reviews.aspect, found)]
    out["found"] = [bool(p) for p in said]
    out["right"] = [bool(p) and collapse_polarities(p) == g for p, g in zip(said, out.gold)]
    given = pipe.sentiment([clean_light(t) for t in reviews.text], [PUBLIC[a][1] for a in reviews.aspect]).argmax(1)
    out["polarity"] = [POLARITIES[k] == g for k, g in zip(given, out.gold)]
    return out


def summary(t):
    return {"aspect_found": t.found.mean(), "aspect_and_polarity_right": t.right.mean(), "polarity_given_aspect": t.polarity.mean(),
            "no_opinion_at_all": (t.named == 0).mean(), "aspects_per_review": t.named.mean(),
            "aspect_found_by_label": {f"{a} (n={len(d)})": d.found.mean() for a, d in t.groupby("aspect")},
            "polarity_by_label": {f"{g} (n={len(d)})": d.polarity.mean() for g, d in t.groupby("gold")},
            "aspect_and_polarity_right_by_label": {f"{g} (n={len(d)})": d.right.mean() for g, d in t.groupby("gold")}}


def compare(data):
    """Before / after. The hotel models are also shown with a threshold tuned on café dev, so that the gain of training is
    not mixed up with the gain of a better threshold. The official hotel test is not used: hotels keep their own models."""
    hotel = ABSAPipeline(MODELS_DIR)
    cafe = CafePipeline(hotel)
    table = data["dev"]["cafe"]["A"]
    tuned = score_a("cafe", np.stack(table.y.values), hotel.detect(table.text.tolist()))["threshold"]
    before = {"hotel models": hotel, "hotel models, threshold tuned on café dev": variant(hotel, thresholds=np.full(len(CATEGORIES), tuned))}
    systems = {**before, "café models": cafe, "café models, café Task B alone": variant(cafe, average=False)}
    out = {"models": {t: cafe.parts[t][2]["run"] for t in "ab"}, "thresholds": {"hotel models, tuned on café dev": tuned, "café models": cafe.thresholds[0]}}

    sents, ops = cafe_split()["dev"]
    results = {n: score_opinions(p, sents.rename(columns={"group": "review"}), ops) for n, p in systems.items()}
    out["café dev, Claude's labels"] = {"sentences": len(sents), **{n: r[0] for n, r in results.items()}, "gain of the café models over": {
        n: {k: gain(results[n][1][k], results["café models"][1][k], f1) for k in ("end to end", "aspects")} for n in before}}

    reviews = unseen_reviews()
    tables, one = {n: score_public(p, reviews) for n, p in systems.items()}, np.ones(len(reviews))
    out["unseen public reviews, labels of other people"] = {"reviews": len(reviews), **{n: summary(t) for n, t in tables.items()},
                                                            "gain of the café models over": {n: {
        c: gain(np.c_[tables[n][c], one], np.c_[tables["café models"][c], one], rate) for c in ("found", "right", "polarity")} for n in before}}

    sents, ops = T.split_train(*T.read_arabic("train"), T.read_arabic("test")[0], key=str.strip)["dev"]
    on_hotels = variant(cafe, thresholds=np.full(len(CATEGORIES), cafe.parts["a"][2]["hotel_threshold"]))
    results = {n: score_opinions(p, sents.rename(columns={"rid": "review"}), ops) for n, p in (("hotel models", hotel), ("café models", on_hotels))}
    out["hotel dev"] = {"sentences": len(sents), **{n: r[0] for n, r in results.items()}, "change": {
        k: gain(results["hotel models"][1][k], results["café models"][1][k], f1) for k in ("end to end", "aspects")}}
    out = rounded(out)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["trial", "train", "compare"])
    command = parser.parse_args().command
    tables = load_data()
    if command == "trial":
        print({(s, d, t): len(x) for s, p in tables.items() for d, q in p.items() for t, x in q.items() if t != "C"})
        for name, letter in (("base_x3", "A"), ("hotel_x3", "B")):
            run(letter, name, SEED, tables, trial=True)
    else:
        {"train": train_all, "compare": compare}[command](tables)
