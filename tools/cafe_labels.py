"""Café sentences for human labelling: pick them, pre-label them, write the Excel files, and check the finished work.

    python tools/cafe_labels.py sample       # 700 train/dev + 300 test sentences
    python tools/cafe_labels.py prelabel     # suggestions of our hotel models and of Qwen (needs CUDA, resumes)
    python tools/cafe_labels.py export       # the Excel files; refuses to overwrite files that already exist
    python tools/cafe_labels.py check        # problems, progress and agreement, whenever you like
    python tools/cafe_labels.py train        # the train/dev labels: people first, then Claude's review of Qwen's suggestions

Everything with review text stays in data_local/cafe_labels/, outside git. Rules for people: docs/CAFE_LABELING_GUIDE.md.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402

import runtime as rt  # noqa: E402
from measure_cafe import POLARITY, load  # noqa: E402

SOURCE = ROOT / "data_local" / "cafe_zenodo_17781916" / "cleaned01_fixed.xlsx"
OUT = ROOT / "data_local" / "cafe_labels"
GUIDE = ROOT / "docs" / "CAFE_LABELING_GUIDE.md"
SEED, N_TRAIN, N_TEST, N_TUNE = 42, 700, 300, 200
# The public file lost words in some reviews and left their last letter: "قهوة غير ة". Nobody can label those.
DAMAGED_RE = re.compile(r"(?<!\S)[ةهادًٌٍ](?=[\s.,،؛!]|$)")
NEAR = 90                       # rapidfuzz token_sort_ratio from which two sentences count as the same
ASPECTS = ["DRINKS", "FOOD", "PRICE", "SERVICE", "AMBIENCE", "CLEANLINESS", "LOCATION", "OVERALL", "NONE"]
POLARITIES = ["positive", "negative", "neutral"]
# Our models' aspects -> café labels. They have one label for food and drinks, so Qwen has to tell those two apart.
FROM_OURS = {"FOOD_DRINKS": "FOOD_DRINKS", "PRICE": "PRICE", "SERVICE": "SERVICE", "FACILITIES": "AMBIENCE", "ROOMS": "AMBIENCE",
             "ROOMS_AMENITIES": "AMBIENCE", "CLEANLINESS": "CLEANLINESS", "LOCATION": "LOCATION", "HOTEL": "OVERALL"}


# ---------------- sample ----------------
def key_of(sentence):
    """The text used to compare sentences: no punctuation, one spelling of the Arabic letters."""
    return " ".join(re.sub(r"[^\w ]", " ", rt.normalize_aggressive(sentence)).split())


def candidates():
    """Every sentence of the cleaned café file, one per text, with a group number that joins near-duplicates and
    sentences of one review. A group goes to one split only."""
    reviews, _ = load(SOURCE)
    rows = [{"review": i, "position": k, "sentence": s, "public_aspect": r.aspect, "public_polarity": POLARITY[r.polarity],
             "alone": len(parts) == 1}
            for i, r in enumerate(reviews.itertuples())
            for parts in [[s for s in rt.split_sentences(r.text) if not rt.is_no_complaint(s)]] for k, s in enumerate(parts)]
    df = pd.DataFrame(rows)
    damaged = df.sentence.str.contains(DAMAGED_RE)
    print(int(damaged.sum()), "of", len(df), "sentences left out: words are missing in the source file")
    df = df[~damaged]
    df["key"] = df.sentence.map(key_of)
    df = df[df.key.str.contains(r"[\u0600-\u06FF]")].drop_duplicates("key").reset_index(drop=True)
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    scores = process.cdist(df.key, df.key, scorer=fuzz.token_sort_ratio, score_cutoff=NEAR, workers=-1, dtype=np.uint8)
    for i, j in zip(*np.nonzero(np.triu(scores, 1))):
        parent[root(j)] = root(i)
    df["near"] = [root(i) for i in range(len(df))]
    for _, index in df.groupby("review").groups.items():
        for j in index[1:]:
            parent[root(j)] = root(index[0])
    df["group"] = [root(i) for i in range(len(df))]
    return df


def sample():
    df = candidates()
    pool = df.sample(frac=1, random_state=SEED)
    # Near-duplicates cost labelling time and add nothing: one per cluster, at random.
    pool = pool.drop_duplicates("near")
    # Test first: a plain random sample, so that its scores describe real café sentences.
    test = pool.head(N_TEST)
    pool = pool[~pool.group.isin(test.group)]
    # Sentences for choosing the pre-labelling rule; nobody labels them and they are in neither split.
    tune = pool[pool.alone].head(N_TUNE)
    pool = pool[~pool.group.isin(tune.group)]
    # Train: 60% from reviews about food or drinks (our models miss those), and 20% neutral reviews in each part.
    parts = []
    is_food = pool.public_aspect.isin(["المأكولات", "المشروبات"])
    for part, size in ((pool[is_food], int(N_TRAIN * .6)), (pool[~is_food], N_TRAIN - int(N_TRAIN * .6))):
        neutral = part[part.public_polarity == "neutral"].head(int(size * .2))
        parts += [neutral, part[part.public_polarity != "neutral"].head(size - len(neutral))]
    train = pd.concat(parts).sample(frac=1, random_state=SEED)
    out = pd.concat([train.assign(split="train_dev"), test.assign(split="TEST"), tune.assign(split="tune")])
    out = out[out.sentence.str.strip() != ""].reset_index(drop=True)
    number = out.groupby("split").cumcount() + 1
    out["id"] = out.split.map({"train_dev": "D", "TEST": "T", "tune": "X"}) + number.astype(str).str.zfill(3)
    counts = out.split.value_counts().to_dict()
    assert counts == {"train_dev": N_TRAIN, "TEST": N_TEST, "tune": N_TUNE}, counts
    assert (out.groupby("group").split.nunique() == 1).all() and (out.groupby("review").split.nunique() == 1).all()
    OUT.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["key", "near", "alone"]).to_json(OUT / "sample.json", orient="records", force_ascii=False, indent=1)
    print(len(df), "different sentences in the file;", counts)
    print(pd.crosstab(out.split, out.public_aspect).to_string(), pd.crosstab(out.split, out.public_polarity).to_string(), sep="\n")


# ---------------- pre-labels ----------------
PROMPT = """You label Arabic café reviews (Saudi dialect). For ONE sentence list every aspect it gives an opinion about, with the \
polarity of that opinion.
Aspects:
DRINKS = coffee or any drink: taste, quality, temperature, variety. Drink names: قهوة, لاتيه, فلات وايت, كورتادو, كبتشينو, موكا, \
نسكافيه, اسبريسو, ايس كوفي, كرك, شاي, كوفي
FOOD = food, sweets, donuts, pastry: taste, freshness, variety. Food names: دونات, كروسان, كوكيز, كيك, حلا, ساندويش
PRICE = price or value for money, of anything
SERVICE = staff, behaviour, speed, waiting for the order, wrong orders
AMBIENCE = seating, decor, calm, crowding, air conditioning, wifi, parking
CLEANLINESS = cleanliness of the place, the tools or the staff
LOCATION = where the branch is, easy to reach
OVERALL = the café as a whole, without details, or a general recommendation
NONE = no opinion: a fact, a question, or unclear text
Polarity: positive, negative, or neutral (only for so-so words such as عادي, مقبول, لا بأس).
Slang praise: خطير, يمي, الذ, احلى, اجمل, ادمان, ما يعلى عليه, يصمد الراس.
Rules: label only what is written. Praise of a named thing is not also OVERALL. "The coffee is expensive" is only PRICE. \
Coffee and donuts together are DRINKS and FOOD. A polite complaint or a wish for something missing is negative.
Reply with one JSON object only, aspect to polarity."""
SHOTS = [("كافيه حلو وقهوته ممتازة", '{"OVERALL": "positive", "DRINKS": "positive"}'), ("الكروسان ناشف وغالي", '{"FOOD": "negative", "PRICE": "negative"}'),
         ("بيفتح الساعة ٧", '{"NONE": "neutral"}'), ("ممتاز في القهوة", '{"DRINKS": "positive"}'),
         ("الخدمة عادية والمكان هادي", '{"SERVICE": "neutral", "AMBIENCE": "positive"}'), ("القهوة والدونات لذيذة", '{"DRINKS": "positive", "FOOD": "positive"}'),
         ("ياريت يزودوا الجلسات", '{"AMBIENCE": "negative"}'), ("احلى فلات وايت", '{"DRINKS": "positive"}'), ("أنصح بيه", '{"OVERALL": "positive"}')]


def parse(reply):
    """-> {aspect: polarity}, unknown labels dropped; {"NONE": ""} if nothing valid is left."""
    found = rt.extract_json(reply)
    found = {a: p for a, p in found.items() if a in ASPECTS[:-1] and p in POLARITIES} if isinstance(found, dict) else {}
    return found or {"NONE": ""}


def prelabel(batch=6):          # larger batches of long sentences do not fit in 6 GB
    """Both models on every sentence. Qwen's replies are saved after each batch, so an interrupted run continues."""
    rows = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    path = OUT / "ours.json"
    if not path.exists():
        pipeline = rt.ABSAPipeline(rt.MODELS_DIR)
        results = pipeline.analyze([r["sentence"] for r in rows])
        ours = {r["id"]: [[FROM_OURS[o["aspect"]], o["polarity"]] for o in res["opinions"]] for r, res in zip(rows, results)}
        # Task B alone, for the polarity of aspects that only Qwen finds
        category = {"DRINKS": "FOOD_DRINKS#QUALITY", "FOOD": "FOOD_DRINKS#QUALITY", "PRICE": "FOOD_DRINKS#PRICES", "SERVICE": "SERVICE#GENERAL",
                    "AMBIENCE": "FACILITIES#GENERAL", "CLEANLINESS": "HOTEL#CLEANLINESS", "LOCATION": "LOCATION#GENERAL", "OVERALL": "HOTEL#GENERAL"}
        pairs = [(r, a) for r in rows for a in category]
        probs = pipeline.sentiment([rt.clean_light(r["sentence"]) for r, _ in pairs], [category[a] for _, a in pairs])
        given = {}
        for (r, a), p in zip(pairs, probs):
            given.setdefault(r["id"], {})[a] = [rt.POLARITIES[int(p.argmax())], round(float(p.max()), 3)]
        path.write_text(json.dumps({"found": ours, "polarity_given_aspect": given}, ensure_ascii=False), encoding="utf-8")
        del pipeline
        rt.torch.cuda.empty_cache()
    path = OUT / "qwen.jsonl"
    done = {json.loads(line)["id"] for line in path.open(encoding="utf-8")} if path.exists() else set()
    todo = sorted((r for r in rows if r["id"] not in done), key=lambda r: (r["split"] != "tune", len(r["sentence"])))
    if not todo:
        return
    llm = rt.LocalLLM(rt.LLM_ID)
    tok = llm.tokenizer
    tok.padding_side = "left"
    shots = [m for q, a in SHOTS for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
    for k in range(0, len(todo), batch):
        part = todo[k:k + batch]
        prompts = [tok.apply_chat_template([{"role": "system", "content": PROMPT}, *shots, {"role": "user", "content": r["sentence"]}],
                                           add_generation_prompt=True, tokenize=False) for r in part]
        inputs = tok(prompts, return_tensors="pt", padding=True).to(llm.model.device)
        with rt.torch.no_grad():
            out = llm.model.generate(**inputs, max_new_tokens=70, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id)
        replies = tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": r["id"], "labels": parse(a), "reply": a}, ensure_ascii=False) + "\n" for r, a in zip(part, replies))
        print(f"{k + len(part)}/{len(todo)}", flush=True)


# ---------------- Excel files ----------------
COLUMNS = {"id": 7, "split": 11, "sentence": 70, "suggested_aspect": 17, "suggested_polarity": 18, "my_aspect": 15, "my_polarity": 13,
           "done": 7, "notes": 30, "hotel_models": 34}
SECOND = {"id": 7, "sentence": 70, "aspect_1": 15, "polarity_1": 12, "aspect_2": 15, "polarity_2": 12, "aspect_3": 15, "polarity_3": 12,
          "done": 7, "notes": 30}
MAIN_FILE, SECOND_FILE = "cafe_labels.xlsx", "cafe_test_second_reviewer.xlsx"


def write_sheet(book, title, columns, rows, editable, shade):
    """One row per dict. shade(row) -> fill colour. Text is written as text, so no sentence can act as a formula."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    sheet = book.create_sheet(title)
    line = Border(bottom=Side(style="thin", color="D9D9D9"))
    for c, (name, width) in enumerate(columns.items(), 1):
        cell = sheet.cell(1, c, name)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", start_color="1F4E5F")
        sheet.column_dimensions[get_column_letter(c)].width = width
    for r, row in enumerate(rows, 2):
        for c, name in enumerate(columns, 1):
            cell = sheet.cell(r, c)
            cell.value = row.get(name) or None
            if cell.value is not None:
                cell.data_type = "s"
            cell.border = line
            is_text = name in ("sentence", "notes")
            cell.alignment = Alignment(wrap_text=is_text, vertical="top", readingOrder=2 if is_text else 0,
                                       horizontal="right" if is_text else "left")
            cell.fill = PatternFill("solid", start_color="FFFDE7" if name in editable else shade(row))
            if name == "split" and row.get("split") == "TEST":
                cell.font = Font(bold=True, color="C62828")
    last = len(rows) + 400          # room for rows that a reviewer adds
    for names, values in ((("my_aspect",), ASPECTS + ["DELETE"]), (("aspect_1", "aspect_2", "aspect_3"), ASPECTS),
                          (("my_polarity", "polarity_1", "polarity_2", "polarity_3"), POLARITIES), (("done",), ["yes"])):
        rule = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True, showErrorMessage=True,
                              errorTitle="Not in the list", error="Choose one of: " + ", ".join(values))
        for name in names:
            if name in columns:
                letter = get_column_letter(list(columns).index(name) + 1)
                rule.add(f"{letter}2:{letter}{last}")
        if rule.sqref:
            sheet.add_data_validation(rule)
    sheet.freeze_panes = sheet.cell(2, list(columns).index("sentence") + 2)
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(rows) + 1}"
    return sheet


def write_guide(book):
    from openpyxl.styles import Alignment, Font
    sheet = book.create_sheet("guide")
    sheet.sheet_view.rightToLeft = True
    for column, width in (("A", 80), ("B", 70), ("C", 45)):
        sheet.column_dimensions[column].width = width
    for line in GUIDE.read_text(encoding="utf-8").splitlines():
        text = re.sub(r"[*`]", "", line)
        if re.fullmatch(r"\|[-| ]+\|", text):
            continue
        sheet.append([c.strip() for c in text.strip("|").split("|")] if text.startswith("|") else [text.lstrip("# ")])
        for cell in sheet[sheet.max_row]:
            cell.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2, horizontal="right")
            cell.font = Font(bold=line.startswith("#"), size=14 if line.startswith("#") else 11)


def suggestions():
    """-> [(sample row, {aspect: polarity} from Qwen, text with the opinions of our hotel models)] for the 1,000 sentences"""
    rows = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    ours = json.loads((OUT / "ours.json").read_text(encoding="utf-8"))["found"]
    qwen = {d["id"]: d["labels"] for d in map(json.loads, (OUT / "qwen.jsonl").open(encoding="utf-8"))}
    return [(r, qwen[r["id"]], "; ".join(f"{a} {p}" for a, p in ours[r["id"]]) or "-") for r in rows if r["split"] != "tune"]


def export():
    from openpyxl import Workbook
    for name in (MAIN_FILE, SECOND_FILE):
        if (OUT / name).exists():
            sys.exit(f"{OUT / name} exists and may hold finished labels. Move it away first.")
    data = suggestions()
    rows = [{**r, "suggested_aspect": a, "suggested_polarity": p, "hotel_models": ours} for r, labels, ours in data for a, p in labels.items()]
    book = Workbook()
    book.remove(book.active)
    write_sheet(book, "labels", COLUMNS, rows, ("my_aspect", "my_polarity", "done", "notes"),
                lambda r: "FFE0B2" if r["split"] == "TEST" else "F5F7F8" if int(r["id"][1:]) % 2 else "FFFFFF")
    write_guide(book)
    book.save(OUT / MAIN_FILE)
    test = [{"id": r["id"], "sentence": r["sentence"]} for r, _, _ in data if r["split"] == "TEST"]
    np.random.default_rng(SEED).shuffle(test)
    book = Workbook()
    book.remove(book.active)
    write_sheet(book, "test", SECOND, test, [c for c in SECOND if c not in ("id", "sentence")], lambda r: "FFE0B2")
    write_guide(book)
    book.save(OUT / SECOND_FILE)
    print(f"{len(data)} sentences in {len(rows)} rows -> {OUT / MAIN_FILE}\n{len(test)} test sentences -> {OUT / SECOND_FILE}")


# ---------------- check ----------------
def cell(value):
    return "" if value is None or value != value else str(value).strip()


def read_labels(table, sample, wide):
    """-> ({id: {(aspect, polarity)}} for finished sentences, problems). wide: the second reviewer's file."""
    labels, problems, open_ids, deleted = {}, [], set(), set()
    for n, row in enumerate(table.to_dict("records"), 2):
        row = {k: cell(v) for k, v in row.items()}
        i = row["id"]
        if not any(row.values()):
            continue
        if i not in sample:
            problems.append(f"row {n}: unknown id '{i}'")
            continue
        if row["sentence"] != sample[i]["sentence"].strip():
            problems.append(f"row {n} ({i}): the sentence was changed")
        if "split" in row and row["split"] != sample[i]["split"]:
            problems.append(f"row {n} ({i}): the split was changed")
        if row["done"].lower() not in ("yes", ""):
            problems.append(f"row {n} ({i}): done must be 'yes' or empty")
        if row["done"].lower() != "yes":
            open_ids.add(i)
            continue
        if wide:
            pairs = [(row[f"aspect_{k}"], row[f"polarity_{k}"]) for k in (1, 2, 3) if row[f"aspect_{k}"] or row[f"polarity_{k}"]]
            if not pairs:
                problems.append(f"row {n} ({i}): done, but no aspect")
        else:
            pairs = [(row["my_aspect"] or row["suggested_aspect"], row["my_polarity"] or row["suggested_polarity"])]
        for aspect, polarity in pairs:
            aspect, polarity = aspect.upper(), polarity.lower()
            if aspect == "DELETE" and not wide:
                deleted.add(i)
                continue
            if aspect not in ASPECTS:
                problems.append(f"row {n} ({i}): '{aspect}' is not an aspect")
            elif aspect != "NONE" and polarity not in POLARITIES:
                problems.append(f"row {n} ({i}): {aspect} needs a polarity")
            else:
                pair = (aspect, "" if aspect == "NONE" else polarity)
                if pair in labels.setdefault(i, set()):
                    problems.append(f"row {n} ({i}): {aspect} is there twice")
                labels[i].add(pair)
    problems += [f"{i}: every row is deleted; use NONE if there is no opinion" for i in sorted(deleted - set(labels) - open_ids)]
    problems += [f"{i}: NONE together with an aspect" for i, pairs in labels.items() if len(pairs) > 1 and ("NONE", "") in pairs]
    return {i: pairs for i, pairs in labels.items() if i not in open_ids}, problems


def kappa(a, b):
    """Cohen's kappa of two lists of labels; None if both reviewers only ever used one label."""
    expected = sum((a.count(x) / len(a)) * (b.count(x) / len(b)) for x in set(a) | set(b)) if a else 1
    return round((np.mean([x == y for x, y in zip(a, b)]) - expected) / (1 - expected), 3) if expected < 1 else None


def agreement(first, second):
    """Agreement on the test sentences that both reviewers finished."""
    ids = sorted(set(first) & set(second))
    aspects = {x: ({i: {a for a, _ in labels[i]} for i in ids}) for x, labels in (("1", first), ("2", second))}
    shared = [(i, a) for i in ids for a in sorted(aspects["1"][i] & aspects["2"][i]) if a != "NONE"]

    def polarity(labels, i, aspect):
        return "+".join(sorted(p for a, p in labels[i] if a == aspect))

    return {"sentences": len(ids), "same_labels_pct": round(100 * float(np.mean([first[i] == second[i] for i in ids])), 1) if ids else None,
            "aspect_kappa": {a: kappa([a in aspects["1"][i] for i in ids], [a in aspects["2"][i] for i in ids]) for a in ASPECTS} if ids else {},
            "polarity_kappa": kappa([polarity(first, i, a) for i, a in shared], [polarity(second, i, a) for i, a in shared]),
            "different": [i for i in ids if first[i] != second[i]]}


def check():
    sample = {r["id"]: r for r in json.loads((OUT / "sample.json").read_text(encoding="utf-8")) if r["split"] != "tune"}
    main = pd.read_excel(OUT / MAIN_FILE, sheet_name="labels", dtype=str)
    second = pd.read_excel(OUT / SECOND_FILE, sheet_name="test", dtype=str)
    first, problems = read_labels(main, sample, wide=False)
    other, more = read_labels(second, sample, wide=True)
    missing = [i for i in sample if i not in set(main.id)]
    for name, found in ((MAIN_FILE, problems + [f"{i}: the sentence is missing" for i in missing]), (SECOND_FILE, more)):
        print(f"{name}: {len(found)} problems", *found[:40], sep="\n  ")
    for split in ("train_dev", "TEST"):
        ids = [i for i in sample if sample[i]["split"] == split]
        print(f"{split}: {sum(i in first for i in ids)} of {len(ids)} finished")
    print(f"TEST, second reviewer: {len(other)} of {N_TEST} finished")
    suggested = {r["id"]: {(a, p) for a, p in labels.items()} for r, labels, _ in suggestions()}
    if first:
        print(f"suggestions accepted unchanged: {100 * np.mean([first[i] == suggested[i] for i in first]):.1f}% of the finished sentences")
    result = agreement(first, other)
    if result["sentences"]:
        print("agreement of the two reviewers:", json.dumps({k: v for k, v in result.items() if k != "different"}, indent=1))
        print("to settle together:", ", ".join(result["different"]) or "nothing")


# ---------------- train/dev labels ----------------
REVIEW_FILE, TRAIN_FILE = "claude_review.jsonl", "cafe_train_labels.xlsx"
TRAIN = {"id": 7, "sentence": 70, "suggestion": 34, "label": 34, "source": 9, "changed": 9, "unsure": 8}


def merge_labels(human, review, sample):
    """-> {id: {"labels": {(aspect, polarity)}, "source": "human" or "claude", "unsure": bool}} for train/dev.
    A label from a person always wins. TEST sentences are measured on, so only people may label them."""
    merged = {}
    for r in review:
        pairs = {tuple(p) for p in r["labels"]}
        if sample[r["id"]]["split"] != "train_dev" or r["id"] in merged:
            raise ValueError(f"{r['id']}: not a train/dev sentence, or there twice")
        if not pairs or any((a, p) != ("NONE", "") and (a not in ASPECTS[:-1] or p not in POLARITIES) for a, p in pairs) \
                or (len(pairs) > 1 and ("NONE", "") in pairs):
            raise ValueError(f"{r['id']}: wrong labels {sorted(pairs)}")
        merged[r["id"]] = {"labels": pairs, "source": "claude", "unsure": r["unsure"]}
    merged.update({i: {"labels": pairs, "source": "human", "unsure": False} for i, pairs in human.items() if sample[i]["split"] == "train_dev"})
    return merged


def train_labels():
    sample = {r["id"]: r for r in json.loads((OUT / "sample.json").read_text(encoding="utf-8")) if r["split"] != "tune"}
    human, problems = read_labels(pd.read_excel(OUT / MAIN_FILE, sheet_name="labels", dtype=str), sample, wide=False)
    if problems:
        sys.exit("\n  ".join([f"{MAIN_FILE} has problems, fix them first:", *problems[:40]]))
    return merge_labels(human, [json.loads(line) for line in (OUT / REVIEW_FILE).open(encoding="utf-8")], sample)


def train():
    """Write the train/dev labels to a file for reading. It is made new each time: corrections belong in cafe_labels.xlsx."""
    from openpyxl import Workbook
    labels = train_labels()

    def text(pairs):
        return "; ".join(" ".join(p).strip() for p in sorted(pairs, key=lambda p: (ASPECTS.index(p[0]), p[1])))

    rows = []
    for r, suggested, _ in suggestions():
        if r["id"] in labels:
            new, old = labels[r["id"]], {(a, "" if a == "NONE" else p) for a, p in suggested.items()}
            rows.append({"id": r["id"], "sentence": r["sentence"], "suggestion": text(old), "label": text(new["labels"]), "source": new["source"],
                         "changed": "yes" if new["labels"] != old else "", "unsure": "yes" if new["unsure"] else ""})
    book = Workbook()
    book.remove(book.active)
    write_sheet(book, "train_dev", TRAIN, rows, (), lambda r: "FFE0B2" if r["unsure"] else "E3F2FD" if r["changed"] else "FFFFFF")
    book.save(OUT / TRAIN_FILE)
    table = pd.DataFrame(rows)
    print(f"{len(rows)} of {N_TRAIN} sentences -> {OUT / TRAIN_FILE}\nsource: {table.source.value_counts().to_dict()}, "
          f"changed from Qwen's suggestion: {(table.changed != '').sum()}, unsure: {(table.unsure != '').sum()}")
    pairs = pd.DataFrame([(a, p or "-") for x in labels.values() for a, p in x["labels"]], columns=["aspect", "polarity"])
    print(pd.crosstab(pairs.aspect, pairs.polarity).reindex(ASPECTS, fill_value=0).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sample", "prelabel", "export", "check", "train"])
    globals()[parser.parse_args().command]()
