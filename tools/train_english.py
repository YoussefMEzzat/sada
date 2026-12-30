"""English Tasks A/B/C (week 2): the short trial (speed and memory, saves nothing) and the full training.

    python tools/train_english.py trial roberta      # or deberta
    python tools/train_english.py trial xlmr --freeze-embeddings
    python tools/train_english.py train              # all runs; finished runs are skipped, so it can be resumed

Same recipe as the Arabic notebook (loss weights, batch 16, fp16, max length 128). Restaurant categories are mapped to
the 34 categories the app already uses. xlmr trains on Arabic hotels plus English restaurants.
Every choice (epoch, threshold, learning rate, encoder) uses dev only. The official tests are read only to drop their
sentences from the training data. Only the best checkpoint per encoder and task is kept, in data_local/models_en/.
Data and base models stay in data_local/ (ignored by git). models/ is never read or written.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data_local"
os.environ.setdefault("ABSA_ROOT", str(ROOT))
os.environ["HF_HOME"] = str(LOCAL / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "app"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from torch import nn  # noqa: E402
from transformers import (AutoModelForSequenceClassification, AutoModelForTokenClassification,  # noqa: E402
                          AutoTokenizer, get_linear_schedule_with_warmup)

import english  # noqa: E402
from english import decode_spans  # noqa: E402
from runtime import CATEGORIES, CATEGORY_AR, POLARITIES, SEED, clean_light, set_seed  # noqa: E402

ENCODERS = {"roberta": "FacebookAI/roberta-base", "deberta": "microsoft/deberta-v3-base",
            "xlmr": "FacebookAI/xlm-roberta-base"}
LEARNING_RATE = {"A": 5e-5, "B": 3e-5, "C": 3e-5}      # the Arabic values, a starting point for the search
BATCH, MAX_LEN, EPOCHS, PATIENCE = 16, 128, 6, 2
SEARCH = [2e-5, 3e-5, 5e-5]
RUNS, BEST = LOCAL / "english_runs.jsonl", LOCAL / "models_en"
FILES = {"train": "rest16_train/ABSA16_Restaurants_Train_SB1_v2.xml",
         "test": "rest16_test/EN_REST_SB1_TEST.xml.gold", "hotels": "hotels15_test/ABSA15_Hotels_Test.xml"}
ENTITY = {"RESTAURANT": "HOTEL", "FOOD": "FOOD_DRINKS", "DRINKS": "FOOD_DRINKS", "AMBIENCE": "FACILITIES"}


def describe(category, lang):
    """The second segment of Tasks B and C."""
    return CATEGORY_AR[category] if lang == "ar" else english.describe(category)


def map_category(category):
    entity, attribute = category.split("#")
    mapped = f"{ENTITY.get(entity, entity)}#{attribute}"
    assert mapped in CATEGORY_AR, category
    return mapped


def read_english(split):
    sents, ops = [], []
    for review in ET.parse(LOCAL / "semeval_en" / FILES[split]).getroot().iter("Review"):
        for s in review.iter("sentence"):
            sents.append({"rid": review.get("rid"), "sid": s.get("id"), "text": s.findtext("text"),
                          "out_of_scope": s.get("OutOfScope") == "TRUE"})
            ops += [{"sid": s.get("id"), "target": o.get("target"), "category": map_category(o.get("category")),
                     "polarity": o.get("polarity"), "start": int(o.get("from")), "end": int(o.get("to"))}
                    for o in s.iter("Opinion")]
    return pd.DataFrame(sents), pd.DataFrame(ops)


def read_arabic(split):
    folder = ROOT / "data" / "semeval_parsed"
    return (pd.read_csv(folder / f"{split}_sentences.csv", keep_default_na=False, dtype={"rid": str}),
            pd.read_csv(folder / f"{split}_opinions.csv", keep_default_na=False, dtype={"rid": str}))


def loose(text):
    """Ignores case and punctuation, so "I love this place!" and "I love this place." count as the same sentence."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def split_train(sents, ops, *tests, key=loose):
    """Drop out-of-scope and test sentences, then 85/15 by review. key=str.strip gives the Arabic notebook's split."""
    seen = set().union(*(set(t.text.map(key)) for t in tests))
    sents = sents[~sents.out_of_scope & ~sents.text.map(key).isin(seen)].reset_index(drop=True)
    train, dev = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(sents, groups=sents.rid))
    return {k: (part := sents.iloc[idx].reset_index(drop=True), ops[ops.sid.isin(part.sid)])
            for k, idx in (("train", train), ("dev", dev))}


def tables(sents, ops, lang):
    """The three task tables, built like the Arabic ones."""
    text = dict(zip(sents.sid, sents.text))
    y = np.zeros((len(sents), len(CATEGORIES)), dtype=np.float32)
    row = {sid: i for i, sid in enumerate(sents.sid)}
    for o in ops.itertuples():
        y[row[o.sid], CATEGORIES.index(o.category)] = 1
    a = pd.DataFrame({"text": sents.text.map(clean_light), "y": list(y)})
    b = ops[ops.groupby(["sid", "category"]).polarity.transform("nunique") == 1].drop_duplicates(["sid", "category"])
    b = pd.DataFrame({"text": b.sid.map(text).map(clean_light), "pair": [describe(c, lang) for c in b.category],
                      "y": b.polarity.map(POLARITIES.index)})
    c = pd.DataFrame([{"text": text[sid], "pair": describe(cat, lang),
                       "y": sorted({(o.start, o.end) for o in g.itertuples() if o.target != "NULL"})}
                      for (sid, cat), g in ops.groupby(["sid", "category"], sort=False)])
    return {"A": a.assign(lang=lang), "B": b.reset_index(drop=True).assign(lang=lang), "C": c.assign(lang=lang)}


def load_data(multilingual):
    """{"train"/"dev": {"A"/"B"/"C": table}}"""
    parts = [(split_train(*read_english("train"), read_english("test")[0], read_english("hotels")[0]), "en")]
    if multilingual:
        parts.append((split_train(*read_arabic("train"), read_arabic("test")[0], key=str.strip), "ar"))
    built = {s: [tables(*data[s], lang) for data, lang in parts] for s in ("train", "dev")}
    return {s: {t: pd.concat([p[t] for p in built[s]], ignore_index=True) for t in "ABC"} for s in built}


def bio_labels(offsets, sequence_ids, spans):
    labels, started = [], set()
    for (s, e), seq in zip(offsets, sequence_ids):
        if seq != 0 or s == e:
            labels.append(-100)
            continue
        hit = next((k for k, (a, b) in enumerate(spans) if s < b and e > a), None)
        labels.append(0 if hit is None else 2 if hit in started else 1)
        started.add(hit)
    return labels


def make_batch(task, tokenizer, df, device):
    pairs = [] if task == "A" else [df.pair.tolist()]
    enc = tokenizer(df.text.tolist(), *pairs, truncation="only_first" if pairs else True, max_length=MAX_LEN,
                    padding=True, return_tensors="pt", return_offsets_mapping=True)
    if task == "A":
        labels = torch.tensor(np.stack(df.y.values))
    elif task == "B":
        labels = torch.tensor(df.y.values)
    else:
        labels = torch.tensor([bio_labels(enc["offset_mapping"][i].tolist(), enc.sequence_ids(i), spans)
                               for i, spans in enumerate(df.y)])
    return {k: v.to(device) for k, v in enc.items() if k != "offset_mapping"}, labels.to(device)


def make_loss(task, train, device):
    if task == "A":
        y = np.stack(train.y.values)
        pos = y.sum(axis=0)
        weight = torch.tensor(np.minimum((len(y) - pos) / np.maximum(pos, 1), 10.0), dtype=torch.float32, device=device)
        return lambda out, y: nn.functional.binary_cross_entropy_with_logits(out, y, pos_weight=weight)
    if task == "B":
        counts = np.bincount(train.y, minlength=3)
        weight = torch.tensor(len(train) / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        return lambda out, y: nn.functional.cross_entropy(out, y, weight=weight)
    return lambda out, y: nn.functional.cross_entropy(out.reshape(-1, 3), y.reshape(-1), ignore_index=-100)


def load_model(task, encoder):
    kind = AutoModelForTokenClassification if task == "C" else AutoModelForSequenceClassification
    return kind.from_pretrained(ENCODERS[encoder], num_labels=34 if task == "A" else 3, dtype=torch.float32)


def trial(encoder, task, data, tokenizer, steps, fp16, freeze):
    """Train a few steps on real batches. Starts with the longest texts, so peak memory is the worst case.
    `freeze` keeps the word embeddings fixed: XLM-R has 250,000 of them, and training them does not fit in 6 GB."""
    device, train = torch.device("cuda"), data["train"][task]
    set_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(task, encoder).to(device).train()
    model.get_input_embeddings().weight.requires_grad_(not freeze)
    loss_fn = make_loss(task, train, device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE[task], weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=fp16)
    longest = train.loc[train.text.str.len().sort_values(ascending=False).index[:BATCH]]
    shuffled = train.sample(frac=1, random_state=SEED)
    warm, losses, skipped, start = 5, [], 0, 0.0
    for step in range(steps):
        if step == warm:
            torch.cuda.synchronize()
            start = time.perf_counter()
        i = (step * BATCH) % (len(shuffled) - BATCH)
        inputs, labels = make_batch(task, tokenizer, longest if step == 0 else shuffled.iloc[i:i + BATCH], device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            logits = model(**inputs).logits
        loss = loss_fn(logits.float(), labels)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += scaler.get_scale() < before      # fp16 overflow: this step was not applied
        scheduler.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    step_s = (time.perf_counter() - start) / (steps - warm)
    dev, t0 = data["dev"][task], time.perf_counter()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        for i in range(0, len(dev), 64):
            model(**make_batch(task, tokenizer, dev.iloc[i:i + 64], device)[0]).logits.cpu()
    dev_s = time.perf_counter() - t0
    per_epoch = int(np.ceil(len(train) / BATCH))
    return {"encoder": encoder, "task": task, "fp16": fp16, "frozen_embeddings": freeze, "train_rows": len(train), "dev_rows": len(dev),
            "ms_per_step": round(1000 * step_s, 1), "epoch_s": round(per_epoch * step_s + dev_s, 1),
            "run_6_epochs_min": round(6 * (per_epoch * step_s + dev_s) / 60, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "loss_first_10": round(float(np.mean(losses[:10])), 3), "loss_last_10": round(float(np.mean(losses[-10:])), 3),
            "bad_losses": int(np.sum(~np.isfinite(losses))), "skipped_steps": int(skipped)}


def exact_f1(gold, pred):
    hits = sum(len(set(g) & set(p)) for g, p in zip(gold, pred))
    return 2 * hits / max(sum(map(len, gold)) + sum(map(len, pred)), 1)


@torch.no_grad()
def predict(model, task, tokenizer, df, device):
    """Task A: sigmoid scores. Task B: classes. Task C: character spans."""
    model.eval()
    out = []
    for i in range(0, len(df), 64):
        part = df.iloc[i:i + 64]
        inputs, _ = make_batch(task, tokenizer, part, device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**inputs).logits.float()
        if task == "A":
            out.append(logits.sigmoid().cpu().numpy())
        elif task == "B":
            out.append(logits.argmax(-1).cpu().numpy())
        else:
            enc = tokenizer(part.text.tolist(), part.pair.tolist(), truncation="only_first", max_length=MAX_LEN,
                            padding=True, return_offsets_mapping=True)
            tags = logits.argmax(-1).cpu().tolist()
            out += [decode_spans(tags[j], enc["offset_mapping"][j], enc.sequence_ids(j), text)
                    for j, text in enumerate(part.text)]
    return out if task == "C" else np.concatenate(out)


def evaluate(model, task, tokenizer, dev, device):
    """Dev scores per language. "score" follows the Arabic recipe: macro-F1 for A and B, exact span F1 for C.
    Task A macro-F1 covers the categories with dev examples; the restaurant data has only 12 of the 34."""
    result = {}
    for lang, df in dev.groupby("lang"):
        pred = predict(model, task, tokenizer, df, device)
        if task == "A":
            y = np.stack(df.y.values)
            used = np.flatnonzero(y.sum(axis=0))
            macro = lambda t: f1_score(y[:, used], pred[:, used] >= t, average="macro", zero_division=0)  # noqa: E731
            best = max(np.round(np.arange(0.05, 0.95, 0.05), 2), key=macro)
            result[lang] = {"score": macro(best), "threshold": float(best),
                            "micro_f1": f1_score(y, pred >= best, average="micro", zero_division=0)}
        elif task == "B":
            result[lang] = {"score": f1_score(df.y, pred, average="macro"), "accuracy": float((df.y == pred).mean()),
                            "f1_pos_neg_neu": f1_score(df.y, pred, average=None, labels=[0, 1, 2]).round(4).tolist()}
        else:
            result[lang] = {"score": exact_f1(df.y, pred)}
    return {k: {m: round(float(v), 4) if not isinstance(v, list) else v for m, v in d.items()} for k, d in result.items()}


def finished():
    return [json.loads(line) for line in RUNS.read_text().splitlines()] if RUNS.exists() else []


def keep_if_best(record, state, model, tokenizer):
    """Replace the saved checkpoint of this encoder and task only when the new dev score is higher."""
    folder = BEST / f"{record['encoder']}_{record['task']}"
    log = folder / "train_log.json"
    if log.exists() and json.loads(log.read_text())["dev_score"] >= record["dev_score"]:
        return False
    if shutil.disk_usage(LOCAL).free < 1.5 * 2**30:
        raise SystemExit("Less than 1.5 GB free on the disk: stopped before saving.")
    new = BEST / f"new_{folder.name}"
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(new, state_dict=state)
    tokenizer.save_pretrained(new)
    (new / "train_log.json").write_text(json.dumps(record, indent=1))
    for attempt in range(10):       # OneDrive or the antivirus can hold a file for a moment
        try:
            if folder.exists():
                shutil.rmtree(folder)
            new.rename(folder)
            return True
        except PermissionError:
            time.sleep(3)
    raise SystemExit(f"Could not move {new} to {folder}")


def train_run(encoder, task, lr, seed, data, tokenizer):
    """One full run with early stopping on dev. Returns its record; skipped when it is already in the run log."""
    for done in finished():
        if (done["encoder"], done["task"], done["lr"], done["seed"]) == (encoder, task, lr, seed):
            return done
    device, train, dev = torch.device("cuda"), data["train"][task], data["dev"][task]
    set_seed(seed)
    torch.cuda.empty_cache()
    model = load_model(task, encoder).to(device)
    model.get_input_embeddings().weight.requires_grad_(encoder != "xlmr")
    loss_fn = make_loss(task, train, device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(train) / BATCH))
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler()
    best, state, bad, epochs, t0 = {"dev_score": -1.0}, None, 0, [], time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order, losses = train.sample(frac=1, random_state=1000 * seed + epoch), []
        for i in range(0, len(order), BATCH):
            inputs, labels = make_batch(task, tokenizer, order.iloc[i:i + BATCH], device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        if not np.isfinite(losses).all():
            raise SystemExit(f"Non-finite loss: {encoder} {task} lr={lr} seed={seed}. Nothing from this run is saved.")
        scores = evaluate(model, task, tokenizer, dev, device)
        score = round(float(np.mean([d["score"] for d in scores.values()])), 4)     # XLM-R: mean of both languages
        epochs.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "dev_score": score})
        if score > best["dev_score"]:
            best, bad = {"dev_score": score, "best_epoch": epoch, "dev": scores}, 0
            state = {k: v.detach().half().cpu() if v.is_floating_point() else v.cpu()
                     for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    record = {"encoder": encoder, "task": task, "lr": lr, "seed": seed, "frozen_embeddings": encoder == "xlmr",
              **best, "epochs": epochs, "minutes": round((time.perf_counter() - t0) / 60, 1)}
    record["saved"] = keep_if_best(record, state, model, tokenizer)
    with RUNS.open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "epochs"}), flush=True)
    return record


def train_all():
    """RoBERTa against DeBERTa with 3 learning rates, two more seeds of the better one per task, then XLM-R."""
    BEST.mkdir(exist_ok=True)
    if os.name == "nt":      # no sleep while this process runs; Windows clears it when the process ends
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    restaurants = load_data(multilingual=False)
    tokenizers = {e: AutoTokenizer.from_pretrained(name) for e, name in ENCODERS.items()}
    runs = {t: [train_run(e, t, lr, SEED, restaurants, tokenizers[e]) for e in ("roberta", "deberta") for lr in SEARCH]
            for t in "ABC"}
    for task, records in runs.items():
        top = max(records, key=lambda x: x["dev_score"])
        for seed in (SEED + 1, SEED + 2):
            train_run(top["encoder"], task, top["lr"], seed, restaurants, tokenizers[top["encoder"]])
    both = load_data(multilingual=True)
    for task in "ABC":
        for seed in (SEED, SEED + 1, SEED + 2):
            train_run("xlmr", task, LEARNING_RATE[task], seed, both, tokenizers["xlmr"])
    print("All runs finished.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["trial", "train"])
    parser.add_argument("encoder", nargs="?", choices=ENCODERS, default="roberta", help="trial only")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        train_all()
        raise SystemExit
    data = load_data(multilingual=args.encoder == "xlmr")
    tokenizer = AutoTokenizer.from_pretrained(ENCODERS[args.encoder])
    for task in "ABC":
        print(json.dumps(trial(args.encoder, task, data, tokenizer, args.steps, not args.fp32, args.freeze_embeddings)), flush=True)
