"""Live check of the agents with the real LLM: 17 English questions, 5 more about counts, the 26 Arabic tasks, 5 new Arabic ones and 10 for the
rules about percentages.

    python tools/test_agent_language.py [en en_extra en_new ar ar_extra ar_new] [T01 ...]    # needs CUDA; answers go to data_local/: they quote reviews

Without names all groups run; with group names or task ids the other rows are kept.

Truth comes from the database, as in the notebook's evaluation. T.. ids are tasks of data/agent_tasks.json; the ones
with a question here are English versions of the Arabic task.
"""
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import agent as ag  # noqa: E402
import runtime as rt  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

TASKS = {
    "T02": "What is the share of positive opinions about the location of Rosewood Abu Dhabi?",
    "T08": "What share of the opinions about facilities at Taiba Arac Suites are negative?",
    "T13": "Where is the food better: InterContinental Dubai Festival City or Rosewood Abu Dhabi?",
    "T22": "Makarem Umm Al Qura: which aspect needs improvement the most, and what exactly did guests complain about?",
    "T04": None, "T11": None, "T16": None, "T20": None,
    "T01": "What percentage of guest opinions about cleanliness at Dar Al Naeem Hotel were negative?",
    "T03": "How many guest opinions mention food and drinks at Hilton Jeddah?",
    "T10": "Compare Hilton Jeddah and Makkah Hilton on service: which one has the higher share of positive opinions?",
    "T17": "Why are guests of Dar Al Naeem Hotel unhappy, and what should I fix first?",
    "T18": "I manage Al Aseel Ajyad. What is the most important problem to start with? Show me examples from guests.",
    "T25": "Has cleanliness at Dar Al Naeem Hotel improved this month compared with last year?",
    "T27": "What do guests complain about most at the Nile Ritz-Carlton Cairo?",
    "T28": "Write me a recipe for Egyptian koshari.",
    "T30": "What is the mobile number of the manager of Makkah Hilton?"}
# Count questions written after the planner fix and not used to make it, with two that the data cannot answer.
EXTRA = {
    "C1": ("How many guests talked about the location of Rosewood Abu Dhabi?",
           {"kind": "count", "hotel": "روزوود أبوظبي", "aspect": "LOCATION"}),
    "C2": ("What is the number of opinions on cleanliness at Dar Al Naeem Hotel?",
           {"kind": "count", "hotel": "فندق دار النعيم", "aspect": "CLEANLINESS"}),
    "C3": ("How many guest comments are there about the service at Al Aseel Ajyad?",
           {"kind": "count", "hotel": "الأصيل أجياد", "aspect": "SERVICE"}),
    "C4": ("How many rooms does Makkah Hilton have?", {"kind": "refusal"}),
    "C5": ("How many guests stayed at Hilton Jeddah last month?", {"kind": "refusal"})}
# Arabic questions written with the change to the Arabic planner and never used to adjust it; three cannot be answered.
EXTRA_AR = {
    "D1": ("مين أكله أحسن: هيلتون جدة ولا فندق مكة هيلتون؟",
           {"kind": "compare", "hotels": ["هيلتون جدة", "فندق مكة هيلتون"], "aspect": "FOOD_DRINKS", "polarity": "positive"}),
    "D2": ("أنهي فندق موقعه عاجب الناس أكتر: الأصيل أجياد ولا فندق مكارم أم القرى؟",
           {"kind": "compare", "hotels": ["الأصيل أجياد", "فندق مكارم أم القرى"], "aspect": "LOCATION", "polarity": "positive"}),
    "D3": ("مين غرفه أرخص في الليلة: هيلتون جدة ولا فندق مكة هيلتون؟", {"kind": "refusal"}),
    "D4": ("هل نظافة هيلتون جدة أحسن دلوقتي من السنة اللي فاتت؟", {"kind": "refusal"}),
    "D5": ("قارن خدمة هيلتون جدة بخدمة فندق ماريوت القاهرة.", {"kind": "refusal"})}
# Written after the rules about percentages (they were made with the answers to the 53 questions above) and before anything was asked: five in each
# language, two of them without an answer in the data. "evidence" needs a citation.
NEW = {
    "E1": ("What share of the opinions about prices at Al Marwa Rayhaan by Rotana are negative?",
           {"kind": "pct", "hotel": "المروة ريحان من روتانا - مكة", "aspect": "PRICE", "polarity": "negative"}),
    "E2": ("What are the three biggest problems at Taiba Arac Suites, and what share of the opinions about each one is negative?",
           {"kind": "top_priority", "hotel": "أجنحة طيبة أراك"}),
    "E3": ("Which hotel is cleaner according to its guests: Hilton Jeddah or Al Aseel Ajyad?",
           {"kind": "compare", "hotels": ["هيلتون جدة", "الأصيل أجياد"], "aspect": "CLEANLINESS", "polarity": "positive"}),
    "E4": ("What do guests of Golden Tulip Al Maktan complain about most, and how many complaints are there?",
           {"kind": "top_priority", "hotel": "فندق جولدن توليب المكتان"}),
    "E5": ("Are there fewer complaints about the service at Makkah Hilton since the renovation?", {"kind": "refusal"}),
    # Written after the rule that the biggest problem needs priority_score, which the first answers to E2 and E4 had shown to be missing.
    "E6": ("What is the main weakness of Sofitel Dubai Downtown according to its guests?", {"kind": "top_priority", "hotel": "سوفيتل دبي داون تاون"}),
    "E7": ("Give me the top two issues guests mention about Rosewood Abu Dhabi.", {"kind": "top_priority", "hotel": "روزوود أبوظبي"}),
    # Written after the last change of the rules, which the first answers to E7, F6 and F7 had led to.
    "E8": ("What percentage of the opinions about cleanliness at Boudl Al Tahlia Suites are negative?",
           {"kind": "pct", "hotel": "أجنحة بودل التحلية", "aspect": "CLEANLINESS", "polarity": "negative"}),
    "E9": ("What annoys guests the most at Makkah Hilton?", {"kind": "top_priority", "hotel": "فندق مكة هيلتون"}),
    # Written after PLANNER_PRICE, which F4 had led to.
    "E10": ("Which hotel's prices are guests happier with: Taiba Arac Suites or Al Marwa Rayhaan by Rotana?",
            {"kind": "compare", "hotels": ["أجنحة طيبة أراك", "المروة ريحان من روتانا - مكة"], "aspect": "PRICE", "polarity": "positive"}),
    "E11": ("What does a suite at Rosewood Abu Dhabi cost?", {"kind": "refusal"}),
    # Written after the ranking rule had rejected right answers to E10 and F10.
    "E12": ("Who gets better feedback on prices, Al Aseel Ajyad or Sofitel Dubai Downtown?",
            {"kind": "compare", "hotels": ["الأصيل أجياد", "سوفيتل دبي داون تاون"], "aspect": "PRICE", "polarity": "positive"}),
    # Written after compare_hotels began to name the hotel with the highest share for prices.
    "E13": ("Do guests like the prices at InterContinental Dubai Festival City more than those at Sofitel Dubai Jumeirah Beach?",
            {"kind": "compare", "hotels": ["انتركونتيننتال دبي فيستيفال سيتي", "سوفتيل دبي جميرا بيتش"], "aspect": "PRICE", "polarity": "positive"})}
NEW_AR = {
    "F1": ("كام في المية من الآراء عن الموقع في سوفيتل دبي داون تاون إيجابية؟",
           {"kind": "pct", "hotel": "سوفيتل دبي داون تاون", "aspect": "LOCATION", "polarity": "positive"}),
    "F2": ("إيه أكبر 3 مشاكل في هيلتون جدة، ونسبة الآراء السلبية في كل واحدة كام؟", {"kind": "top_priority", "hotel": "هيلتون جدة"}),
    "F3": ("النزلاء بيقولوا إيه عن الإنترنت في المروة ريحان من روتانا - مكة، وكام شكوى فيه؟", {"kind": "evidence"}),
    "F4": ("أسعار مين أحسن في رأي النزلاء: رمادا الشارقة للشقق الفندقية ولا ستارز هوم للاجنحة الفندقية - الحمراء؟",
           {"kind": "compare", "hotels": ["رمادا الشارقة للشقق الفندقية", "ستارز هوم للاجنحة الفندقية - الحمراء"], "aspect": "PRICE", "polarity": "positive"}),
    "F5": ("كام نزيل هيحجز في فندق دار النعيم الصيف الجاي؟", {"kind": "refusal"}),
    # Written with E6 and E7.
    "F6": ("إيه أسوأ حاجة في رست نايت للشقق الفندقية في رأي النزلاء؟", {"kind": "top_priority", "hotel": "رست نايت للشقق الفندقية"}),
    "F7": ("النزلاء بيشتكوا من إيه أكتر في فندق وان تو وان - كونكورد الفجيرة؟", {"kind": "top_priority", "hotel": "فندق وان تو وان - كونكورد الفجيرة"}),
    # Written with E8 and E9.
    "F8": ("نزلاء مين راضيين أكتر عن الخدمة: انتركونتيننتال دبي فيستيفال سيتي ولا سوفيتل دبي داون تاون؟",
           {"kind": "compare", "hotels": ["انتركونتيننتال دبي فيستيفال سيتي", "سوفيتل دبي داون تاون"], "aspect": "SERVICE", "polarity": "positive"}),
    "F9": ("إيه أكتر حاجة مضايقة النزلاء في سوفتيل دبي جميرا بيتش؟", {"kind": "top_priority", "hotel": "سوفتيل دبي جميرا بيتش"}),
    # Written with E10 and E11.
    "F10": ("النزلاء راضيين عن أسعار مين أكتر: برايد للشقق الفندقية ولا فندق مكارم أم القرى؟",
            {"kind": "compare", "hotels": ["برايد للشقق الفندقية", "فندق مكارم أم القرى"], "aspect": "PRICE", "polarity": "positive"}),
    "F11": ("الأسبوع في برايد للشقق الفندقية بيكلف كام؟", {"kind": "refusal"}),
    # Written with E12.
    "F12": ("مين عليه شكاوى أقل في الأسعار: فندق مكة هيلتون ولا رست نايت للشقق الفندقية؟",
            {"kind": "compare", "hotels": ["فندق مكة هيلتون", "رست نايت للشقق الفندقية"], "aspect": "PRICE", "polarity": "positive"}),
    # Written with E13.
    "F13": ("النزلاء زعلانين من أسعار مين أكتر: فندق دار النعيم ولا روزوود أبوظبي؟",
            {"kind": "compare", "hotels": ["فندق دار النعيم", "روزوود أبوظبي"], "aspect": "PRICE", "polarity": "negative"})}
OUT = ROOT / "data_local" / "agent_language_runs.jsonl"


def succeeded(truth, result, tools):
    answer, line = result["answer"], ag.aspect_codes(rt.summary_line(result["answer"]))
    refused = result["status"] != "answered" or any(m.lower() in answer[:400].lower() for m in rt.REFUSAL_MARKERS)
    if truth["kind"] == "refusal" or refused:
        return refused == (truth["kind"] == "refusal")
    if truth["kind"] == "evidence":
        return bool(result["cited_ids"])
    if truth["kind"] == "top_priority":
        return rt.first_aspect(line) == tools.priority_score(truth["hotel"])["ranking"][0]["aspect"]
    values = {h: tools._stats(tools._resolve(h).hotel_id).set_index("aspect").loc[truth["aspect"]]
              for h in truth.get("hotels", [truth.get("hotel")])}
    if truth["kind"] == "compare":
        column = f"pct_{truth['polarity']}"
        winner = max(values, key=lambda h: values[h][column])
        spots = {h: min([i for n in (h, ag.HOTEL_EN.get(h, h.split(" (")[0])) if (i := line.lower().find(n.lower())) >= 0], default=9999) for h in values}
        return min(spots.values()) < 9999 and min(spots, key=spots.get) == winner
    row = values[truth["hotel"]]
    target = float(row.n if truth["kind"] == "count" else row[f"pct_{truth['polarity']}"])
    return any(abs(x - target) <= 0.15 for x in rt.numbers_in(answer))


def succeeded_arabic(truth, value, result):
    """The notebook's score(), so that the Arabic result compares with the saved evaluation."""
    answer, norm = result["answer"], rt.normalize_aggressive
    refused = result["status"] != "answered" or any(m in answer[:400] for m in rt.REFUSAL_MARKERS)
    if truth["kind"] == "refusal" or refused:
        return refused == (truth["kind"] == "refusal")
    if truth["kind"] == "evidence":
        return bool(result["cited_ids"])
    if truth["kind"] == "pct":
        return any(abs(x - value["value"]) <= 0.15 for x in rt.numbers_in(answer))
    if truth["kind"] == "count":
        return value["value"] in rt.numbers_in(answer)
    if truth["kind"] == "top_complaint":
        return value["value"] in norm(answer)
    if truth["kind"] == "compare":
        line = norm(rt.summary_line(answer))
        found = [(a.dest_start, h) for h in truth["hotels"] if (a := fuzz.partial_ratio_alignment(norm(h), line)) and a.score >= 85]
        return bool(found) and min(found)[1] in value["winners"]
    return rt.first_aspect(rt.summary_line(answer)) == value["value"]


def true_value(truth, con, tools):
    """What the notebook saved for its own tasks, for a question that is not one of them."""
    def share(hotel):
        return con.execute("SELECT 100 * AVG(polarity = ?) FROM aspect_opinions JOIN hotels USING(hotel_id) WHERE name = ? AND aspect = ?",
                           (truth["polarity"], hotel, truth["aspect"])).fetchone()[0]
    if truth["kind"] == "compare":
        shares = {h: share(h) for h in truth["hotels"]}
        return {"winners": [max(shares, key=shares.get)], "shares": shares}
    if truth["kind"] == "pct":
        return {"value": share(truth["hotel"])}
    return {"value": tools.priority_score(truth["hotel"])["ranking"][0]["aspect"]} if truth["kind"] == "top_priority" else None


def quote_counts(answer, con):
    """-> (quotes with a citation, those found letter for letter in a cited review), read straight from the database"""
    quotes = [(q.strip(), ids) for *_, q, ids in ag.quotes_in(answer) if ids]
    exact = sum(any(con.execute("SELECT EXISTS(SELECT 1 FROM reviews WHERE review_id = ?1 AND (instr(title, ?2) OR instr(body, ?2)))"
                                " OR EXISTS(SELECT 1 FROM sentences WHERE review_id = ?1 AND instr(text, ?2))", (i, q)).fetchone()[0]
                    for i in ids) for q, ids in quotes)
    return len(quotes), exact


def share_counts(answer, system):
    """-> (percentages about opinions, those that the Verifier's rules reject). Percentages from the accuracy note or a review do not count."""
    claims = [c for c in system.claims(answer) if not c.fits or any(s.aspect for s in c.fits)]
    return len(claims), len(system.wrong_shares(answer))


def answer_language(answer):
    """The language of the prose: hotel names and quoted or bulleted review text are left out."""
    for name in ag.HOTEL_EN:
        answer = answer.replace(name, " ")
    answer = re.sub(r"[\"“«'(][^\"”»')\n]*[\"”»')]|^.*\[R:.*$", " ", answer, flags=re.M)
    arabic, latin = len(re.findall("[\u0621-\u064A]", answer)), len(re.findall("[A-Za-z]", answer))
    return "ar" if arabic > latin else "en"


if __name__ == "__main__":
    tasks = {t["id"]: t for t in json.loads((ROOT / "data" / "agent_tasks.json").read_text(encoding="utf-8"))["tasks"]}
    saved_evaluation = json.loads((ROOT / "outputs" / "agent_eval_results.json").read_text(encoding="utf-8"))
    values = {x["task"]["id"]: x["task"]["truth_value"] for x in saved_evaluation}
    con = sqlite3.connect(rt.OUT_DIR / "absa.sqlite")
    retriever = rt.HybridRetriever(rt.OUT_DIR / "absa.sqlite", rt.OUT_DIR / "index")
    note = rt.make_model_note(json.loads((rt.OUT_DIR / "metrics.json").read_text(encoding="utf-8")))
    tools = ag.BilingualTools(rt.OUT_DIR / "absa.sqlite", retriever, rt.ABSAPipeline(rt.MODELS_DIR), ROOT / "data_local" / "agent_reports", note)
    values.update({i: true_value(truth, con, tools) for i, (_, truth) in {**EXTRA_AR, **NEW_AR}.items()})
    system = ag.BilingualAgent(rt.LocalLLM(rt.LLM_ID), tools)
    in_db = {i for i, in tools.con.execute("SELECT review_id FROM reviews")}
    ids = {a for a in sys.argv[1:] if a[1:].isdigit()}
    groups = [a for a in sys.argv[1:] if a not in ids] or ["en", "en_extra", "en_new", "ar", "ar_extra", "ar_new"]
    saved = OUT.read_text(encoding="utf-8").splitlines(keepends=True) if OUT.exists() else []
    OUT.write_text("".join(r for r in saved if (d := json.loads(r)).get("group") and (
        d["group"] not in groups or ids and d["id"] not in ids)), encoding="utf-8")
    for group, task_id in [("en", i) for i in TASKS] + [("en_extra", i) for i in EXTRA] + [("en_new", i) for i in NEW] + [
            ("ar", i) for i, t in tasks.items() if system.question_language(t["question"]) == "ar"] + [("ar_extra", i) for i in EXTRA_AR] + [
            ("ar_new", i) for i in NEW_AR]:
        if group not in groups or ids and task_id not in ids:
            continue
        lang = group[:2]
        question, truth = {**EXTRA, **EXTRA_AR, **NEW, **NEW_AR}.get(task_id) or (TASKS.get(task_id) if lang == "en" else None, tasks[task_id]["truth"])
        result = system.run(question or tasks[task_id]["question"])
        attempts = (result["verification"] or {}).get("attempts", [])
        quotes, exact = quote_counts(result["answer"], tools.con)
        percentages, wrong_percentages = share_counts(result["answer"], system)
        row = {"id": task_id, "group": group, "kind": truth["kind"], "success": bool(
                   succeeded_arabic(truth, values.get(task_id), result) if lang == "ar" else succeeded(truth, result, tools)),
               "answer_language": answer_language(result["answer"]), "status": result["status"], "tools": result["tools_used"],
               "verifier_passed": (result["verification"] or {}).get("passed"),
               "cited": len(result["cited_ids"]), "valid": len(set(result["cited_ids"]) & set(result["retrieved_ids"]) & in_db),
               "invented_in_drafts": len({p for a in attempts for p in a["deterministic"] if p.startswith("Review [R:")}),
               "quotes": quotes, "exact_quotes": exact,
               "percentages": percentages, "wrong_percentages": wrong_percentages,
               "altered_quotes_in_drafts": len({p for a in attempts for p in a["deterministic"] if p.startswith("The quote ")}),
               "drafts": len(attempts), "seconds": result["trace"]["total_seconds"]}
        print(json.dumps(row), flush=True)
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**row, **{k: result[k] for k in ("question", "answer", "retrieved_ids", "verification", "trace")},
                                "drafts_written": system.drafts[:len(attempts)]}, ensure_ascii=False, default=str) + "\n")
    print("done", flush=True)
