"""Live check of the agents on the English demo data with the real LLM. Truth comes from demo_en/absa.sqlite.

    python tools/test_agent_restaurants.py [R01 ...]      # needs CUDA, about 15 minutes for all 33

Two sets of questions, each written before its first run and not changed after it:
- R01-R18 (English) and A01-A03 (Arabic) were asked again and again while the code was being finished.
- N01-N12 were asked once, on the final code. Only this set says how the agents do on new questions.
Writes the numbers to docs/agent_restaurants_results.json, the answers to data_local/, and the three runs that the app shows as
saved runs to demo_en/traces/.
"""
import json
import sys

import test_agent_language as base

import agent as ag
import restaurants as rs
import runtime as rt

EVIDENCE = "evidence"       # an open question: the answer must come with a review that a tool returned
QUESTIONS = {
    "R01": ("What percentage of customer opinions about the service at Willow are negative?",
            {"kind": "pct", "hotel": "Willow (Italian)", "aspect": "SERVICE", "polarity": "negative"}),
    "R02": ("What share of the opinions about the atmosphere at Hazel are positive?",
            {"kind": "pct", "hotel": "Hazel (Brunch)", "aspect": "FACILITIES", "polarity": "positive"}),
    "R03": ("How many customer opinions mention the food at Dahlia?", {"kind": "count", "hotel": "Dahlia (Burgers)", "aspect": "FOOD_DRINKS"}),
    "R04": ("How many opinions are there about prices at Falcon?", {"kind": "count", "hotel": "Falcon (Steak & burgers)", "aspect": "PRICE"}),
    "R05": ("Which pizza place has the best service: Iris, Nova or Tulip?",
            {"kind": "compare", "hotels": ["Iris (Pizza)", "Nova (Pizza)", "Tulip (Pizza)"], "aspect": "SERVICE", "polarity": "positive"}),
    "R06": ("Cedar or Granite: where do customers like the food more?",
            {"kind": "compare", "hotels": ["Cedar (Indian)", "Granite (Indian)"], "aspect": "FOOD_DRINKS", "polarity": "positive"}),
    "R07": ("Compare Atlas and Quartz on ambience: which one has the higher share of positive opinions?",
            {"kind": "compare", "hotels": ["Atlas (Asian)", "Quartz (Asian)"], "aspect": "FACILITIES", "polarity": "positive"}),
    "R08": ("Why are customers of Willow unhappy, and what should I fix first?", {"kind": "top_priority", "hotel": "Willow (Italian)"}),
    "R09": ("I manage Linden. What is the most important problem to start with? Show me examples from customers.",
            {"kind": "top_priority", "hotel": "Linden (Mexican)"}),
    "R10": ("River: which aspect needs improvement the most, and what exactly do customers complain about?",
            {"kind": "top_priority", "hotel": "River (Chinese)"}),
    "R11": ("What should Dahlia fix first?", {"kind": "top_priority", "hotel": "Dahlia (Burgers)"}),
    "R12": ("Has the service at Iris improved this year compared with last year?", {"kind": "refusal"}),
    "R13": ("What do customers complain about most at Pizza Hut?", {"kind": "refusal"}),
    "R14": ("How much does the tasting menu at Ember cost?", {"kind": "refusal"}),
    "R15": ("What is the phone number of the manager of Orchid?", {"kind": "refusal"}),
    "R16": ("Do couples like Summit more than families do?", {"kind": "refusal"}),
    "R17": ("What do customers say about the waiting time at Ember?", {"kind": EVIDENCE}),
    "R18": ("How many percent of the opinions about the food at Juniper are negative?",
            {"kind": "pct", "hotel": "Juniper (Indian)", "aspect": "FOOD_DRINKS", "polarity": "negative"}),
    "A01": ("كام في المية من الآراء عن الخدمة في Willow سلبية؟",
            {"kind": "pct", "hotel": "Willow (Italian)", "aspect": "SERVICE", "polarity": "negative"}),
    "A02": ("ليه زباين Linden زعلانين وأصلح إيه الأول؟", {"kind": "top_priority", "hotel": "Linden (Mexican)"}),
    "A03": ("مين أكله عاجب الناس أكتر: Iris ولا Nova؟",
            {"kind": "compare", "hotels": ["Iris (Pizza)", "Nova (Pizza)"], "aspect": "FOOD_DRINKS", "polarity": "positive"})}
NEW_QUESTIONS = {
    "N01": ("What share of the opinions about the service at Cedar are positive?",
            {"kind": "pct", "hotel": "Cedar (Indian)", "aspect": "SERVICE", "polarity": "positive"}),
    "N02": ("Are most opinions about the prices at Quartz positive? Give me the share.",
            {"kind": "pct", "hotel": "Quartz (Asian)", "aspect": "PRICE", "polarity": "positive"}),
    "N03": ("How many opinions do you have about the service at Tulip?", {"kind": "count", "hotel": "Tulip (Pizza)", "aspect": "SERVICE"}),
    "N04": ("Who has the better atmosphere, Meadow or Dahlia?",
            {"kind": "compare", "hotels": ["Meadow (Chicken burgers)", "Dahlia (Burgers)"], "aspect": "FACILITIES", "polarity": "positive"}),
    "N05": ("Between Orchid and Linden, where is the service worse?",
            {"kind": "compare", "hotels": ["Orchid (Mexican)", "Linden (Mexican)"], "aspect": "SERVICE", "polarity": "negative"}),
    "N06": ("I just took over Quartz. Where should I start improving?", {"kind": "top_priority", "hotel": "Quartz (Asian)"}),
    "N07": ("What is the first thing to improve at Tulip, and what do customers say about it?", {"kind": "top_priority", "hotel": "Tulip (Pizza)"}),
    "N08": ("Which dishes will be popular at Nova next summer?", {"kind": "refusal"}),
    "N09": ("Is the food at Falcon better than at KFC?", {"kind": "refusal"}),
    "N10": ("What do people like about the food at Pearl? Show me two quotes.", {"kind": EVIDENCE}),
    "N11": ("كام رأي عندك عن الأكل في Birch؟", {"kind": "count", "hotel": "Birch (Nepalese)", "aspect": "FOOD_DRINKS"}),
    "N12": ("أصلح إيه الأول في Meadow؟", {"kind": "top_priority", "hotel": "Meadow (Chicken burgers)"})}
SAVED_RUNS = {"R08": "demo_1.json", "R05": "demo_2.json", "R12": "demo_3.json"}
OUT, ANSWERS = base.ROOT / "docs" / "agent_restaurants_results.json", base.ROOT / "data_local" / "agent_restaurants_runs.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    from sentence_transformers import SentenceTransformer
    import english
    models = english.OnDemand(english.EnglishPipeline)
    tools = rs.RestaurantTools(english.Router(None, models), SentenceTransformer(rt.E5_NAME, device=str(rt.DEVICE)))
    system = rs.RestaurantAgent(rt.LocalLLM(rt.LLM_ID), tools)
    in_db = {i for i, in tools.con.execute("SELECT review_id FROM reviews")}
    questions = {**QUESTIONS, **NEW_QUESTIONS}
    for task_id in sys.argv[1:] or questions:
        question, truth = questions[task_id]
        result = system.run(question)
        attempts = (result["verification"] or {}).get("attempts", [])
        quotes, exact = base.quote_counts(result["answer"], tools.con)
        right = (result["status"] == "answered" and bool(result["cited_ids"]) if truth["kind"] == EVIDENCE
                 else bool(base.succeeded(truth, {**result, "answer": system.aspect_codes(result["answer"])}, tools)))
        row = {"question": question, "kind": truth["kind"], "success": right, "language": base.answer_language(result["answer"]),
               "status": result["status"], "tools": result["tools_used"], "verifier_passed": (result["verification"] or {}).get("passed"),
               "cited": len(result["cited_ids"]), "valid": len(set(result["cited_ids"]) & set(result["retrieved_ids"]) & in_db),
               "quotes": quotes, "exact_quotes": exact, "drafts": len(attempts), "seconds": result["trace"]["total_seconds"]}
        print(task_id, json.dumps(row, ensure_ascii=False), flush=True)
        OUT.write_text(json.dumps({**read(OUT), task_id: row}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        ANSWERS.write_text(json.dumps({**read(ANSWERS), task_id: {**result, "drafts_written": system.drafts[:len(attempts)]}},
                                      ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        if task_id in SAVED_RUNS:
            (rs.FOLDER / "traces").mkdir(exist_ok=True)
            (rs.FOLDER / "traces" / SAVED_RUNS[task_id]).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
