"""Tests of the English demo (app/restaurants.py, demo_en/, tools/build_english_demo.py). No GPU and no language model."""
import csv
import io
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]
import agent as ag  # noqa: E402
import build_english_demo as build  # noqa: E402
import i18n  # noqa: E402
import restaurants as rs  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402
from language import has_arabic  # noqa: E402

WILLOW = "Willow (Italian)"
HOTEL_WORDS = re.compile(r"hotel|booking|traveller|ROOMS|CLEANLINESS|FACILITIES|Arabic models|[\u0621-\u064A]", re.I)


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts, self.schemas = list(replies), [], None

    def chat(self, messages, tools=None, max_new_tokens=700):
        self.prompts.append("\n".join(m["content"] for m in messages))
        self.schemas = tools or self.schemas
        return self.replies.pop(0)


class StubEncoder:
    """The query always points at sentence 0."""

    def encode(self, texts, **_):
        return np.load(rs.FOLDER / "e5_embeddings.npy")[[0] * len(texts)]


@pytest.fixture(scope="module")
def tools():
    return rs.RestaurantTools(None, StubEncoder())


@pytest.fixture(scope="module")
def reviews():
    return list(csv.DictReader(io.StringIO((rs.FOLDER / "reviews.csv").read_text(encoding="utf-8-sig"), newline="")))


# ---------------- the data ----------------
@pytest.mark.skipif(not (ROOT / "outputs" / "absa.sqlite").exists(), reason="the Arabic hotel reviews (HARD) are not in the public repository")
def test_the_database_has_the_shape_the_tools_expect(tools):
    schema = "SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
    hotels = sqlite3.connect(f"file:{ROOT / 'outputs' / 'absa.sqlite'}?mode=ro", uri=True)
    assert tools.con.execute(schema).fetchall() == hotels.execute(schema).fetchall()
    assert len(tools.hotels) == 20 and tools.hotels.n_reviews.min() >= 40
    assert tools.retriever.emb.shape[0] == tools.con.execute("SELECT COUNT(*) FROM sentences").fetchone()[0]
    found = {a for a, in tools.con.execute("SELECT DISTINCT aspect FROM aspect_opinions")}
    assert found == set(rs.ASPECTS) and not found & set(up.BUSINESSES["restaurant"].hidden)


def test_the_reviews_are_english_and_carry_nothing_personal(reviews, tools):
    assert set(reviews[0]) == {"restaurant", "date", "rating", "review"} and {r["restaurant"] for r in reviews} == set(tools.hotels.name)
    for text in (r["review"] for r in reviews):
        assert text == text.strip() and not has_arabic(text) and build.is_english(text)
        assert not re.search(r"\\|\{uid|https?://|www\.|\S+@\S+\.\w|(?<!\w)@\w{3,}|(?<!\d)\d{9,}(?!\d)", text), text[:80]


def test_real_names_are_hidden(reviews, tools):
    path = build.SOURCE / "names.json"
    if not path.exists():
        pytest.skip("the list of real names is not on this machine")
    names = json.loads(path.read_text(encoding="utf-8"))
    own = {r["alias"]: r["patterns"] for r in names["restaurants"].values()}
    assert set(own) == set(tools.hotels.name)
    rows = [(r["restaurant"], r["review"]) for r in reviews]
    rows += tools.con.execute("SELECT name, body FROM reviews JOIN hotels USING(hotel_id)").fetchall()
    rows += tools.con.execute("SELECT name, target_text FROM opinion_targets JOIN hotels USING(hotel_id)").fetchall()
    for restaurant, text in rows:
        assert not re.search("|".join(own[restaurant] + names["everywhere"]), text, re.I) and not re.search(names["people"], text)
    clear = re.compile("|".join(names["everywhere"]), re.I)
    for folder in ("app", "docs", "tests", "tools", "demo_en"):
        for file in (p for p in (ROOT / folder).rglob("*") if p.suffix in {".py", ".md", ".json", ".csv"}):
            assert not clear.search(file.read_text(encoding="utf-8-sig")), file


def test_the_sample_file_can_be_uploaded(reviews):
    data = (rs.FOLDER / "sample_upload.csv").read_bytes()
    rows, encoding = up.parse_file(data, "sample_upload.csv")
    frame = up.build_frame(rows)
    assert encoding == "utf-8" and up.guess_columns(frame, True) == {"text": "review", "entity": "restaurant", "rating": "rating", "date": "date"}
    prepared = up.prepare_reviews(frame, "review", "restaurant", "rating", "date", business="restaurant", english=True)
    assert 200 <= prepared.counts["analysed"] <= 300 and prepared.reviews.entity.nunique() == 5 and not prepared.warnings
    assert {r["review"] for r in reviews} >= set(prepared.reviews.text)


def test_the_tools_know_nothing_about_who_wrote_a_review(tools):
    assert "traveller_type" not in tools.call("aspect_summary", {"hotel": WILLOW})
    assert "error" in tools.call("aspect_summary", {"hotel": WILLOW, "traveller_type": "couple"})


def test_every_restaurant_is_found_by_its_first_word(tools):
    assert all(tools._resolve(name.split(" (")[0])["name"] == name for name in tools.hotels.name)
    for other in ("Hilton Jeddah", "Pizza Hut", "Pearl Harbor", "Rivera", "Olive Garden", "The Indian place"):
        assert "No hotel" in tools.call("aspect_summary", {"hotel": other})["error"]
    assert "ambiguous" in tools.call("aspect_summary", {"hotel": "Pizza"})["error"]


def test_no_name_looks_like_an_aspect(tools):
    """The Verifier would read "Ember (Seafood) should fix service" as food first."""
    assert all(rt.first_aspect(name) is None and ag.aspect_codes(name) == name for name in tools.hotels.name)


def test_the_example_review_comes_from_the_data(reviews, tools):
    text = rs.example_review()
    assert text in {r["review"] for r in reviews}
    found = tools.con.execute("SELECT aspect, polarity FROM aspect_opinions WHERE review_id = ?", (rs.EXAMPLE_REVIEW,)).fetchall()
    assert len({a for a, _ in found}) >= 3 and {p for _, p in found} == {"positive", "negative"}


@pytest.mark.parametrize("data", ["hotels", "restaurants"])
def test_the_page_has_texts_for_both_data_sets(data):
    assert {f"demo_{data}", f"business_{data}", f"question_{data}"} <= set(i18n.TEXT)


# ---------------- choosing and hiding ----------------
def test_hide_names():
    text = r"It\'s great! Joe\"s Diner and {uid:12} @joesdiner_lx: waiter  Ana was kind. Ana! Anaheim at 8 @ night"
    hidden = build.hide_names(text, [r"joe\W*s\s+diner"], ["other place"], r"\b(?:Ana|Rui)\b")
    assert hidden == "It's great! [restaurant] and [name]: waiter [name] was kind. [name]! Anaheim at 8 @ night"
    assert build.hide_names("We left Other  Place", [], [r"other\s+place"], r"\bAna\b") == "We left [restaurant]"
    assert build.hide_names("thanks ana !", [], ["other place"], r"\bAna\b") == "thanks [name]!"


@pytest.mark.parametrize("text, tidy", [
    ("The host was good , friendly and kind !", "The host was good, friendly and kind!"), ("Improve the service.Waiters are slow.", "Improve the service. Waiters are slow."),
    ("the staff is friendly.today i try", "the staff is friendly. today i try"), ("Lovely place!the food,too", "Lovely place! the food, too"),
    ("To.die.for! D.E.L.I.C.I.O.U.S. See example.com, 3.5 stars, 1,200 seats... at 2 p.m. :) :p", None), ("a.pleasant surprise...really", None)])
def test_tidy_spaces_changes_no_word(text, tidy):
    assert build.tidy_spaces(text) == (tidy or text)
    assert "".join(build.tidy_spaces(text).split()) == "".join(text.split())


def test_choose_takes_the_restaurants_with_the_most_reviews(monkeypatch):
    monkeypatch.setattr(build, "N_RESTAURANTS", 2)
    good, short = "the food here was really good", "good food"
    rows = pd.DataFrame([(good, i, "Casual Dining") for i in ["9"] * 3 + ["30"] * 2 + ["7"] * 2] + [(short, "30", "Bar")] * 5 +
                        [(good, "5", "Café, Bar")] * 9 + [("A comida não é boa para mais uma visita com crianças", "30", "Bar")] * 4,
                        columns=["text", "res_id", "res_et"])
    chosen = build.choose(rows)
    assert chosen.res_id.value_counts().to_dict() == {"9": 3, "7": 2} and set(chosen.text) == {good}


# ---------------- the translator ----------------
def test_visible_leaves_review_text_alone():
    text = '{"hotel": "A", "aspect": "HOTEL", "text": "<review>The hotel facilities, HOTEL</review>", "avg_all_hotels": 1} FACILITIES <review>cut hotel'
    assert rs.visible(text) == ('{"restaurant": "A", "aspect": "RESTAURANT", "text": "<review>The hotel facilities, HOTEL</review>", '
                                '"avg_all_restaurants": 1} AMBIENCE <review>cut hotel')


@pytest.mark.parametrize("name, arguments, expected", [
    ("find_restaurant", {"name": "Willow"}, ("find_hotel", {"name": "Willow"})),
    ("compare_restaurants", {"restaurants": ["Iris", "Nova"], "aspect": "AMBIENCE"}, ("compare_hotels", {"hotels": ["Iris", "Nova"], "aspect": "FACILITIES"})),
    ("search_reviews", {"query": "best restaurant AMBIENCE", "restaurant": "Iris", "aspect": "SERVICE", "k": 3},
     ("search_reviews", {"query": "best restaurant AMBIENCE", "hotel": "Iris", "aspect": "SERVICE", "k": 3})),
    ("top_complaints", {"restaurant": "Iris", "aspect": "RESTAURANT"}, ("top_complaints", {"hotel": "Iris", "aspect": "HOTEL"}))])
def test_tool_calls_reach_the_real_tools(name, arguments, expected):
    llm = rs.RestaurantLLM(FakeLLM(f'Now. <tool_call>\n{json.dumps({"name": name, "arguments": arguments})}\n</tool_call>'))
    content, calls = rt.parse_tool_calls(llm.chat([{"role": "user", "content": "x"}]))
    assert content == "Now." and (calls[0]["name"], calls[0]["arguments"]) == expected


@pytest.mark.parametrize("call", ['{"name": "x", }', '{"name": "aspect_summary", "arguments": "Willow"}', '{"arguments": {}}'])
def test_a_broken_tool_call_becomes_an_error_and_not_a_crash(tools, call):
    content, calls = rt.parse_tool_calls(rs.RestaurantLLM(FakeLLM(f"<tool_call>{call}</tool_call>")).chat([{"role": "user", "content": "x"}]))
    assert content == "" and ("parse_error" in calls[0] or "error" in tools.call(calls[0]["name"], calls[0]["arguments"]))


# ---------------- the agents ----------------
def service_share(tools):
    row = next(r for r in tools.aspect_summary(WILLOW)["aspects"] if r["aspect"] == "SERVICE")
    return row["pct_negative"], row["n"]


def test_english_run_never_mentions_hotels(tools):
    share, n = service_share(tools)
    llm = FakeLLM('{"status": "ok", "reason": "fix first", "steps": ["priority_score"]}',
                  '<tool_call>{"name": "priority_score", "arguments": {"restaurant": "Willow"}}</tool_call>'
                  '<tool_call>{"name": "top_complaints", "arguments": {"restaurant": "Willow", "aspect": "SERVICE"}}</tool_call>',
                  f"**Summary:** Willow should fix SERVICE first: {share}% negative (n={n}).", '{"supported": true, "problems": []}')
    result = rs.RestaurantAgent(llm, tools).run("Why are customers of Willow unhappy, and what should I fix first?")
    assert result["language"] == "en" and result["verification"]["passed"] and result["answer"].endswith(f"(n={n}).")
    assert result["tools_used"] == ["priority_score", "top_complaints"]
    for prompt in llm.prompts:
        assert not HOTEL_WORDS.search(re.sub(r"<review>.*?(?:</review>|$)", "", prompt, flags=re.M)), prompt
    assert WILLOW in llm.prompts[0] and "English Zomato reviews" in llm.prompts[0] and "NO menu prices" in llm.prompts[0]
    assert not HOTEL_WORDS.search(json.dumps(llm.schemas, ensure_ascii=False)) and "AMBIENCE" in json.dumps(llm.schemas)
    trace = rs.render_trace(result["trace"])
    assert "restaurant" in trace and not re.search("hotel", re.sub(r"<review>.*", "", trace), re.I)


def test_arabic_questions_get_arabic_answers(tools):
    share, n = service_share(tools)
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}',
                  '<tool_call>{"name": "priority_score", "arguments": {"restaurant": "Willow"}}</tool_call>',
                  f"**الخلاصة:** أول حاجة تتصلح في Willow هي الخدمة: {share}% سلبي (n={n}).", '{"supported": true}')
    result = rs.RestaurantAgent(llm, tools).run("ليه زباين Willow زعلانين وأصلح إيه الأول؟")
    assert result["language"] == "ar" and result["verification"]["passed"] and f"{share}%" in result["answer"]
    prompts = "".join(llm.prompts)
    assert "hotel" not in prompts.lower()
    for rule in ("copied character by character", "a quote stays in English in an Arabic answer", "If you called neither", "Do not call priority_score for any other",
                 "such as waiting time, call search_reviews with that topic"):
        assert rule in prompts
    assert tools.note_ar in prompts and rs.PRICE_NOTE not in prompts and re.findall(r"0\.\d+", tools.note_ar) == re.findall(r"0\.\d+", tools.model_note)


@pytest.mark.parametrize("summary, wrong", [
    ("Fix the service first.", False), ("Willow (Italian) should fix the staff first.", False), ("Fix the ambience first.", True),
    ("Fix the atmosphere first.", True), ("AMBIENCE comes first.", True), ("The restaurant should train its waiters.", False),
    ("Fix the food first.", True)])
def test_priority_rule_reads_restaurant_aspects(tools, summary, wrong):
    agent = rs.RestaurantAgent(FakeLLM(), tools)
    agent.lang, agent.tool_log = "en", [{"tool": "priority_score", "args": {}, "result": tools.priority_score(WILLOW)}]
    assert bool(agent.check_numbers_and_citations(f"**Summary:** {summary}", "")[0]) == wrong


def rejected(agent, text):
    """The numbers and percentages of a draft that the deterministic rules reject."""
    problems, numbers, _ = agent.check_numbers_and_citations(text, "")
    wrong = sorted({*numbers, *(value for *_, value, _ in agent.wrong_shares(text))})
    assert len(problems) >= len(wrong) and (wrong or not problems)
    return wrong


def asked(draft, tools, language="en"):
    """An agent that just got these numbers from its tools and now writes this draft."""
    agent = rs.RestaurantAgent(FakeLLM(draft), tools)
    agent.lang = language
    rows = [{"aspect": "SERVICE", "n": 69, "negative": 45, "positive": 23, "neutral": 1, "pct_negative": 65.2, "pct_positive": 33.3,
             "pct_neutral": 1.4, "avg_negative_rate_all_hotels": 23.1},
            {"aspect": "FOOD_DRINKS", "n": 231, "negative": 39, "positive": 186, "neutral": 6, "pct_negative": 16.9, "pct_positive": 80.5, "pct_neutral": 2.6},
            {"aspect": "PRICE", "n": 22, "negative": 10, "positive": 12, "neutral": 0, "pct_negative": 45.5, "pct_positive": 54.5, "pct_neutral": 0.0}]
    result = {"aspects": rows, "n": 5, "text": "<review>15% higher</review>", "note": tools.model_note}
    agent.tool_log = [{"tool": "aspect_summary", "args": {}, "result": result}]
    return agent


@pytest.mark.parametrize("text, wrong", [
    ("Service: 65.2% negative (n=69).", []), ("About 65% are negative.", []), ("SERVICE: 33.3% positive and 1% neutral (n=69).", []), ("69% negative (n=69).", [69]),
    ("F1 = 0.719, or 71.9%.", []), ("Prices were 15% higher (n=3).", []), ("٦٥٫٢٪ سلبي و٤٪ محايد", [4]), ("99.9% negative.", [99.9]), ("There are 4 reasons.", []),
    ("65.2% negative (n=45).", [65.2]), ("65.2% negative, 33.3% positive (n=23).", [33.3]), ("33.3% positive (n=69), 65.2% negative", []), ("45 of 69 are negative (65.2%).", []),
    # the right number for another aspect or polarity
    ("The service is 0% neutral (n=0).", [0]), ("PRICE: 0% neutral (n=22).", []), ("SERVICE: 65.2% positive (n=69).", [65.2]), ("The food is 65.2% negative.", [65.2]),
    ("65.2% of the opinions about the service are negative (n=69).", []), ("65.2% of opinions about the service (n=69) are positive.", [65.2]),
    ("65.2% of the opinions about the service are positive.", [65.2]),
    ("Service is 65.2% negative, the average of all restaurants is 23.1%.", []), ("Food is 23.1% negative.", [23.1]),
    ("Fix the service (65.2% negative) before the prices (45.5% negative).", []),
    ('65.2% negative: "cold food"', []), (f"SERVICE: 0% neutral. {rs.PRICE_NOTE}", [0]),
    # a share belongs to the opinions about an aspect, not to one word of the reviews and not to people
    ("Waiter: 65.2% negative.", [65.2]), ("The staff, mostly the waiter: 65.2% negative.", []), ("65.2% of customers have negative opinions about the service.", [65.2])])
def test_a_percentage_must_be_the_share_that_a_tool_gave(tools, text, wrong):
    assert rejected(asked("", tools), text) == wrong


@pytest.mark.parametrize("text, wrong", [("الخدمة: 65.2% سلبية (n=69).", []), ("65.2% من الآراء عن الخدمة سلبية.", []), ("الأكل 65.2% سلبي.", [65.2]),
                                         ("النادل: 65.2% سلبي.", [65.2]), ("نسبة الآراء الإيجابية عن الأكل 80.5%.", []), ("الأسعار: 0% محايد.", []), ("الخدمة: 0% محايد.", [0]), ("الخدمة: 65.2% موجب.", [65.2])])
def test_the_same_rule_in_arabic(tools, text, wrong):
    assert rejected(asked("", tools, "ar"), text) == wrong


@pytest.mark.parametrize("draft, shown", [
    ("16.9% negative (n=39) on FOOD_DRINKS.", "16.9% negative (39 of 231) on FOOD_DRINKS."), ("16.9% negative (n=231).", "16.9% negative (n=231)."),
    ("16.9% negative (n=40), 80.5% positive (n = 186)", "16.9% negative (n=40), 80.5% positive (186 of 231)"), ("5% neutral (n=39)", "5% neutral (n=39)"),
    ("About 17% are negative (n=39)", "About 17% are negative (39 of 231)"), ("Price: 0% neutral (n=0)", "Price: 0% neutral (0 of 22)"),
    ("الأكل ١٦٫٩٪ سلبي (n=٣٩).", "الأكل ١٦٫٩٪ سلبي (39 من 231)."),
    ("FOOD_DRINKS, where 16.9% of reviews (n=39) are negative.", "FOOD_DRINKS, where 16.9% of opinions (39 of 231) are negative."),
    ("16.9% of customers (n=231).", "16.9% of opinions (n=231)."), ("16.9% of customers are unhappy.", "16.9% of customers are unhappy."),
    ("16.9% of the customer reviews are negative.", "16.9% of the opinions are negative."), ("5% of reviews say so.", "5% of reviews say so."),
    ("16.9% من التقييمات سلبية.", "16.9% من الآراء سلبية.")])
def test_two_habits_of_the_language_model_are_corrected(tools, draft, shown):
    messages = [{"role": "user", "content": "x"}]
    assert asked(draft, tools, "ar" if has_arabic(draft) else "en").analyst(messages, rt.Trace("x", "full")) == shown == messages[-1]["content"]


def test_the_tools_give_every_share(tools):
    for row in tools.aspect_summary(WILLOW)["aspects"] + tools.compare_hotels([WILLOW, "Iris (Pizza)"], "SERVICE")["rows"]:
        assert sum(row[f"pct_{p}"] for p in ("positive", "negative", "neutral", "mixed")) == pytest.approx(100, abs=0.21)
        assert row["pct_neutral"] == round(100 * row["neutral"] / row["n"], 1)


def test_an_aspect_with_more_complaints_and_a_higher_share_comes_first(tools, monkeypatch):
    names = ["FOOD_DRINKS", "PRICE", "SERVICE", "LOCATION", "HOTEL"]
    stats = pd.DataFrame({"aspect": names, "n": [140, 40, 72, 9, 80], "negative": [42, 26, 44, 0, 70]})
    stats = stats.assign(pct_negative=(100 * stats.negative / stats.n).round(1), small_sample=stats.n < 20)
    shared = {r["aspect"]: r["priority"] for r in rt.priority_table(stats, 57, tools.prior_negative)["ranking"]}
    assert shared["FOOD_DRINKS"] > shared["SERVICE"]      # what the shared formula says
    monkeypatch.setattr(tools, "_stats", lambda *_: stats)
    monkeypatch.setattr(tools, "_n_reviews", lambda *_: 57)
    ranking = tools.priority_score("Willow")["ranking"]
    assert [(r["aspect"], r.get("rank")) for r in ranking] == [("SERVICE", 1), ("FOOD_DRINKS", 2), ("PRICE", 3), ("LOCATION", 4), ("HOTEL", "-")]
    assert ranking[0]["priority"] == ranking[1]["priority"] == shared["FOOD_DRINKS"] and ranking[2]["priority"] == shared["PRICE"]


def test_the_ranking_makes_sense_for_every_restaurant(tools):
    for name in tools.hotels.name:
        ranking = [r for r in tools.priority_score(name)["ranking"] if r["actionable"]]
        assert [r["rank"] for r in ranking] == list(range(1, len(ranking) + 1))
        for i, first in enumerate(ranking):
            for later in ranking[i + 1:]:
                assert first["priority"] >= later["priority"] and not rs.is_worse(later, first)


@pytest.mark.parametrize("draft, shown", [
    ('"The Waiter Was rude" [R:{id}]', '"the waiter was rude" [R:{id}]'), ('"The waiter was very rude" [R:{id}]', '"The waiter was very rude" [R:{id}]'),
    ("[R:{id}] «THE WAITER  was» and «the food»", "[R:{id}] «the waiter was» and «the food»"), ('"Service" is the problem', '"Service" is the problem')])
def test_a_quote_gets_the_capital_letters_of_the_review(tools, monkeypatch, draft, shown):
    monkeypatch.setattr(rs.RestaurantAgent, "review_texts", lambda self, ids: ["Good food but the waiter was rude, bad service"] if 7 in ids else [])
    agent = asked("", tools)
    assert agent.exact_quotes(draft.format(id=7)) == shown.format(id=7)


def test_an_empty_draft_is_never_the_answer(tools):
    call = '<tool_call>{"name": "aspect_summary", "arguments": {"restaurant": "Willow"}}</tool_call>'
    plan, good = '{"status": "ok", "reason": "x", "steps": []}', "**Summary:** Service is the main problem."
    llm = FakeLLM(plan, *[call] * 8, call, good, '{"supported": true}')      # it asks for a ninth tool, and then it answers
    result = rs.RestaurantAgent(llm, tools).run("What do customers of Willow say?")
    assert result["answer"] == good and result["verification"]["passed"] and "This is not an answer" in llm.prompts[-2]
    llm = FakeLLM(plan, f"{good}\nIt is 99.9% negative.\n", *[""] * 4)      # after the first draft it only writes empty ones
    result = rs.RestaurantAgent(llm, tools).run("What do customers of Willow say?")
    assert good in result["answer"] and "99.9" not in result["answer"] and "The Verifier removed 1" in result["answer"]


FIX_SERVICE = "**Summary:** Fix the service first."


@pytest.mark.parametrize("tool, draft, problems, kept", [
    ("priority_score", FIX_SERVICE, ["PRICE should be first, it has 85.3% negative"], []),
    ("priority_score", FIX_SERVICE, ["The priority of PRICE is higher", "The quote is about Iris"], ["The quote is about Iris"]),
    ("aspect_summary", FIX_SERVICE, ["PRICE should be first"], ["PRICE should be first"]), ("priority_score", FIX_SERVICE, [], []),
    ("priority_score", "**الخلاصة:** ابدأ بالخدمة.", ["المسودة تقول إن السبب هو الطعام، لكن نسبة الخدمة أعلى"], []),
    ("priority_score", "**Summary:** Many things are wrong.", ["It does not say what to fix first"], ["It does not say what to fix first"])])
def test_code_has_the_last_word_on_what_to_fix_first(tools, tool, draft, problems, kept):
    agent = asked(json.dumps({"supported": not problems, "problems": problems}), tools)
    agent.tool_log[0]["tool"] = tool
    found, status = agent.llm_check(draft, "What should I fix first?")
    assert found == kept and status.startswith("supported") == (not kept)


@pytest.mark.parametrize("reply, problems", [
    ('{"supported": false, "problems": ["The waiting time is not in the evidence", "The quote is abou', ["The waiting time is not in the evidence", "The quote is abou"]),
    ('{"supported": false, "problems": ["He said "slow" twice"]}', ['He said "slow" twice']), ('{"supported": false', ["The draft was rejected without a reason."]),
    ('{"supported": true, "problems": ["none', []), ("I cannot say", [])])
def test_a_rejection_that_was_cut_off_is_not_a_pass(tools, reply, problems):
    found, status = asked(reply, tools).llm_check("draft", "What do customers say about the waiting time at Willow?")
    assert found == problems and (status == "unsupported") == bool(problems)


def test_the_second_check_is_asked_for_a_short_answer(tools):
    agent = asked('{"supported": true}', tools)
    agent.llm_check("draft", "question")
    assert "Name at most two problems" in agent.llm.llm.prompts[-1] and "hotel" not in agent.llm.llm.prompts[-1].lower()


@pytest.mark.parametrize("line", ["It is 4% neutral.", "A guest waited an hour [R:999999].", "It is 99.9% negative.", '"The hotel was a total disaster for us" [R:445]'])
def test_invented_evidence_is_removed(tools, line):
    bad = f"**Summary:** Service is the main problem.\n{line}\n"
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', '<tool_call>{"name": "top_complaints", "arguments": '
                  '{"restaurant": "Dahlia", "aspect": "PRICE"}}</tool_call>', bad, bad, bad)
    result = rs.RestaurantAgent(llm, tools).run("What do customers of Dahlia say?")
    assert line not in result["answer"] and "Service is the main problem." in result["answer"] and "The Verifier removed 1" in result["answer"]


def test_saved_runs_pass_the_final_check(tools):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((rs.FOLDER / "traces").glob("demo_*.json"))]
    assert len(runs) >= 3
    known = {i for i, in tools.con.execute("SELECT review_id FROM reviews")}
    for run in runs:
        assert run["language"] == "en" and set(run["cited_ids"]) <= set(run["retrieved_ids"]) <= known
        assert ag.check_saved(run, tools, rs.RestaurantAgent) == run["answer"] and not has_arabic(run["answer"])
    assert any(run["cited_ids"] for run in runs)


def test_a_pasted_review_is_split_into_sentences(monkeypatch, tools):
    seen = []

    class Pipeline:
        def analyze(self, sentences):
            seen.extend(sentences)
            return [{"sentence": s, "opinions": []} for s in sentences]

    monkeypatch.setattr(tools, "pipeline", Pipeline())
    monkeypatch.setattr(rs.english, "available", lambda: True)
    assert len(tools.call("analyze_text", {"text": "The food was cold. The waiter was rude!"})["sentences"]) == 2
    assert seen == ["The food was cold.", "The waiter was rude!"]
    monkeypatch.setattr(rs.english, "available", lambda: False)
    assert "not installed" in tools.call("analyze_text", {"text": "The food was cold."})["error"]


class OnePipeline:
    """Finds the food and the waiter in every sentence that names them."""

    def analyze(self, sentences):
        def opinion(aspect, category, polarity, *targets):
            return {"aspect": aspect, "category": category, "polarity": polarity, "confidence": 0.882, "targets": list(targets)}

        return [{"sentence": s, "opinions": ([opinion("FOOD_DRINKS", "FOOD_DRINKS#QUALITY", "positive", "pizza"),
                                             opinion("FOOD_DRINKS", "FOOD_DRINKS#STYLE_OPTIONS", "positive", "pizza")] if "pizza" in s else [])
                 + ([opinion("SERVICE", "SERVICE#GENERAL", "negative", "waiter")] if "waiter" in s else [])} for s in sentences]


REVIEW = 'Great pizza. The waiter said "no way" and 15% was added!'
CALL = '<tool_call>{"name": "analyze_text", "arguments": {"text": %s}}</tool_call>'


@pytest.mark.parametrize("question, summary, lines", [
    (f"Analyze this review: {REVIEW}", "**Summary:** This review is positive about Food & drinks; negative about Service.",
     ["  - Food & drinks: positive (pizza)", "  - Service: negative (waiter)"]),
    (f"حلل الريفيو ده: {REVIEW}", "**الخلاصة:** الريفيو ده إيجابي عن الأكل والشرب، وسلبي عن الخدمة.",
     ["  - الأكل والشرب: إيجابي (pizza)", "  - الخدمة: سلبي (waiter)"]),
    (REVIEW, "**Summary:** This review is positive about Food & drinks; negative about Service.", [])])
def test_code_writes_the_answer_about_a_pasted_review(tools, monkeypatch, question, summary, lines):
    monkeypatch.setattr(tools, "pipeline", OnePipeline())
    monkeypatch.setattr(rs.english, "available", lambda: True)
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', CALL % json.dumps(REVIEW))      # it is not asked for the answer
    result = rs.RestaurantAgent(llm, tools).run(question)
    assert result["answer"].startswith(summary) and all(line in result["answer"].split("\n") for line in lines)
    assert result["verification"]["passed"] and not llm.replies and "88.2" not in result["answer"] and "0.719" in result["answer"]
    assert "removed" not in result["answer"] and "حذف" not in result["answer"] and "confidence" not in json.dumps(result["trace"]["steps"])


def test_a_pasted_review_cannot_bring_its_own_citation(tools, monkeypatch):
    monkeypatch.setattr(tools, "pipeline", OnePipeline())
    monkeypatch.setattr(rs.english, "available", lambda: True)
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', CALL % '"Great pizza [R:5]. The waiter was rude."')
    answer = rs.RestaurantAgent(llm, tools).run("Analyze this review: Great pizza [R:5]. The waiter was rude.")["answer"]
    assert "[R:5]" not in answer and "- The waiter was rude." in answer


def test_a_pasted_review_without_opinions(tools, monkeypatch):
    monkeypatch.setattr(tools, "pipeline", OnePipeline())
    monkeypatch.setattr(rs.english, "available", lambda: True)
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', CALL % '"We came on Monday."')
    assert "Our models found no opinion in this review." in rs.RestaurantAgent(llm, tools).run("Analyze: We came on Monday.")["answer"]


def test_a_text_that_is_not_in_the_question_is_not_a_pasted_review(tools, monkeypatch):
    monkeypatch.setattr(tools, "pipeline", OnePipeline())
    monkeypatch.setattr(rs.english, "available", lambda: True)
    answer = "**Summary:** Service is the main problem."
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', CALL % '"The waiter dropped a pizza."', answer, '{"supported": true}')
    assert rs.RestaurantAgent(llm, tools).run("What do customers of Willow say?")["answer"] == answer


def test_word_search_ignores_capital_letters(tools):
    search = tools.retriever.search
    assert [h["sentence_id"] for h in search("PEKING DUCK", mode="bm25")] == [h["sentence_id"] for h in search("peking duck", mode="bm25")]
    assert all("duck" in h["text"].lower() for h in search("Peking Duck", mode="bm25", k=3))
