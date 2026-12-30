"""Tests of the agents' language and of the Verifier's rules (app/agent.py) with a scripted LLM."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import agent as ag  # noqa: E402
import runtime as rt  # noqa: E402

DAR = "فندق دار النعيم"


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def chat(self, messages, tools=None, max_new_tokens=700):
        self.prompts.append(messages[0]["content"])
        return self.replies.pop(0)


@pytest.fixture(scope="module")
def tools():
    if not (ROOT / "outputs" / "absa.sqlite").exists():
        pytest.skip("the Arabic hotel reviews (HARD) are not in the public repository")
    return ag.BilingualTools(ROOT / "outputs" / "absa.sqlite", None, None, ROOT / "outputs" / "reports", "note")


def test_every_hotel_has_a_unique_english_name(tools):
    assert set(ag.HOTEL_EN) == set(tools.hotels.name) and len(set(ag.HOTEL_EN.values())) == 20
    assert all(tools._resolve(en)["name"] == ar for ar, en in ag.HOTEL_EN.items())


@pytest.mark.parametrize("name", ["Hilton Cairo", "Rosewood London", "Nile Ritz-Carlton Cairo", "Hilton"])
def test_other_hotels_are_not_matched(tools, name):
    assert "No hotel" in tools.call("aspect_summary", {"hotel": name})["error"]


def test_aspect_summary_accepts_an_aspect(tools):
    plain = tools.call("aspect_summary", {"hotel": DAR})
    assert tools.call("aspect_summary", {"hotel": DAR, "aspect": "CLEANLINESS"}) == plain and "aspects" in plain
    assert "error" in tools.call("aspect_summary", {"hotel": DAR, "aspect": "POOL"})
    assert "error" in tools.call("aspect_summary", {"hotel": DAR, "city": "Makkah"})


@pytest.mark.parametrize("question, lang", [
    (f"Why are guests of {DAR} unhappy?", "en"), (f"Compare {DAR} and هيلتون جدة", "en"), ("إيه أكتر شكوى في Hilton Jeddah؟", "ar"),
    ("ليه النزلاء زعلانين؟", "ar"), ("el nas za3lana leh fel fondo2 da", "ar")])
def test_question_language(tools, question, lang):
    assert ag.BilingualAgent(FakeLLM(), tools).question_language(question) == lang


def test_arabic_run_keeps_the_analyst_prompt(tools):
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', "**الخلاصة:** تمام.", '{"supported": true}')
    agent = ag.BilingualAgent(llm, tools)
    parent = rt.AgentSystem(None, tools)
    agent.run("إيه الأخبار؟")
    assert llm.prompts[0].replace(ag.PLANNER_DATA, "") == parent.planner_prompt and llm.prompts[1] == parent.analyst_prompt


def test_english_run(tools):
    llm = FakeLLM('{"status": "ok", "reason": "fix first", "steps": ["priority_score"]}',
                  '<tool_call>{"name": "priority_score", "arguments": {"hotel": "Dar Al Naeem"}}</tool_call>',
                  "**Summary:** Fix Service first: 70.5% negative (n=146).", '{"supported": true, "problems": []}')
    result = ag.BilingualAgent(llm, tools).run("What should Dar Al Naeem fix first?")
    assert result["language"] == "en" and result["verification"]["passed"] and "70.5" in result["answer"]
    assert "Dar Al Naeem Hotel" in llm.prompts[0] and "Cannot answer:" in llm.prompts[1] and "الخلاصة" not in llm.prompts[1]


def test_refusals_follow_the_question(tools):
    plan = '{"status": "unanswerable", "reason": "There are no dates in the data."}'
    result = ag.BilingualAgent(FakeLLM(plan), tools).run("Did the service improve this year?")
    assert result["answer"] == "**Summary:** Cannot answer: There are no dates in the data."
    result = ag.BilingualAgent(FakeLLM(plan, "لا توجد تواريخ في البيانات."), tools).run("هل الخدمة اتحسنت السنة دي؟")
    assert result["answer"] == "**الخلاصة:** لا يمكن الإجابة: لا توجد تواريخ في البيانات." and result["status"] == "unanswerable"


@pytest.mark.parametrize("summary, wrong", [
    ("**Summary:** Fix Service first.", False), ("**Summary:** Staff behaviour is the main problem.", False),
    ("**Summary:** Fix the rooms first.", True), ("**Summary:** Room amenities come first.", True)])
def test_priority_rule_reads_english_aspects(tools, summary, wrong):
    agent = ag.BilingualAgent(FakeLLM(), tools)
    agent.lang, agent.tool_log = "en", [{"tool": "priority_score", "args": {}, "result": tools.priority_score(DAR)}]
    problems = agent.check_numbers_and_citations(summary, "")[0]
    assert bool(problems) == wrong
    assert rt.first_aspect(ag.aspect_codes("Room amenities come first")) == "ROOMS_AMENITIES"


@pytest.mark.parametrize("text, plain", [
    ("Bad [R:1, R:2].", "Bad [R:1] [R:2]."), ("Bad [R: 1, 2].", "Bad [R:1] [R:2]."), ("Bad (R:12).", "Bad [R:12]."),
    ("Bad [Review 345].", "Bad [R:345]."), ("Bad [R:id].", "Bad ."), ("39.9% negative (n=143), 300 reviews",) * 2])
def test_citation_forms(text, plain):
    assert ag.plain_citations(text) == plain


@pytest.mark.parametrize("citation", ["[R:999]", "[R:111, R:999]", "[R:111, 999]", "(R:999)", "R:999", "[Review 999]", "[R:id]", "[R:٩٩٩]"])
def test_an_invented_citation_never_survives(citation):
    answer, removed = ag.remove_unverified(f"Service is slow [R:111].\nThe room was dirty {citation}.\n", {111})
    assert removed == 1 and answer == "Service is slow [R:111]."
    assert ag.remove_unverified("Fine [R:111, R:112] (n=143).", {111, 112}) == ("Fine [R:111, R:112] (n=143).", 0)


@pytest.mark.parametrize("question", ["How is the service there?", "إيه أخبار الخدمة هناك؟"])
def test_a_stubborn_llm_cannot_show_an_invented_citation(tools, question):
    bad = "**Summary:** الخدمة Service is fine.\nA guest said it was awful [R:123, R:456].\n"
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', bad, bad, bad)      # the first draft and both retries
    result = ag.BilingualAgent(llm, tools).run(question)
    assert "123" not in result["answer"] and result["cited_ids"] == [] and "fine" in result["answer"]


def test_removed_sentences_note_is_english(tools):
    bad = "**Summary:** Service is fine.\nIt is 99.9% negative.\n"
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', bad, bad, bad)
    answer = ag.BilingualAgent(llm, tools).run("How is the service there?")["answer"]
    assert "99.9" not in answer and "The Verifier removed 1 sentence(s)" in answer and not ag.has_arabic(answer)


# ---------------- verbatim quotes ----------------
RID, OTHER = 114466, 114319          # reviews of the demo database


@pytest.fixture
def checker(tools):
    agent = ag.BilingualAgent(FakeLLM(), tools)
    tools.seen_review_ids = {RID, OTHER}
    yield agent
    tools.seen_review_ids = set()


def words_of(agent, review_id, n=5):
    return " ".join(max(agent.review_texts([review_id]), key=len).split(" ")[:n])


@pytest.mark.parametrize("form", ['- "{q}" [R:{i}]', "[R:{i}] <review>{q}</review>", "- [R:{i}]: «{q}»", '"<review>{q}</review>" [R:{i}]',
                                  "“{q}” said a guest (R:{i})", '"{q}"\n[R:{i}]', "'{q}' [R:{i}]", '"{q}..." [R:{i}]', '"{q} [R:{i}]'])
def test_quotes_must_be_verbatim(checker, form):
    quote = words_of(checker, RID)
    assert checker.altered_quotes(form.format(q=quote, i=RID)) == []
    for changed in (quote[:-1] + "ز", quote.replace(" ", "  ", 1), "The staff ignored us", quote + " جدا والله"):
        text = form.format(q=changed, i=RID)
        assert len(checker.altered_quotes(text)) == 1, text
        assert ag.remove_unverified(f"Fine.\n{text}\n", {RID}, checker.altered_quotes)[0] == "Fine."


def test_a_quote_must_come_from_its_own_citation(checker):
    first, second = words_of(checker, RID), words_of(checker, OTHER, 2)
    assert checker.altered_quotes(f'"{first}" [R:{RID}], "{second}" [R:{OTHER}]') == []
    assert checker.altered_quotes(f'"{first}", "{second}" [R:{RID}, R:{OTHER}]') == []
    assert len(checker.altered_quotes(f'"{first}" [R:{OTHER}], "{second}" [R:{OTHER}]')) == 1


def test_labels_and_uncited_quotes(checker):
    assert checker.altered_quotes(f'The first aspect is "Service" at "{DAR}" [R:{RID}].') == []
    assert checker.altered_quotes('It is a "quick win".') == []
    assert len(checker.altered_quotes('A guest wrote "the room was very dirty".')) == 1


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_verifier_rejects_an_altered_quote_and_shows_the_original(checker, lang):
    checker.lang, checker.tool_log = lang, []
    problems = checker.check_numbers_and_citations(f'- "الخدمة ممتازة جدا" [R:{OTHER}]', "")[0]
    assert len(problems) == 1 and "not an exact copy" in problems[0] and "<review>" in problems[0]


def test_long_quote_is_removed_whole(checker):
    text = f'**Summary:** Fix service. "Bad. Very bad. Awful" [R:{RID}]. Rooms are small.'
    assert ag.remove_unverified(text, {RID}, checker.altered_quotes) == ("**Summary:** Fix service. Rooms are small.", 1)


@pytest.mark.parametrize("question", ["What do guests say?", "النزلاء بيقولوا إيه؟"])
def test_a_stubborn_llm_cannot_show_an_altered_quote(tools, question):
    search = '<tool_call>{"name": "top_complaints", "arguments": {"hotel": "%s", "aspect": "SERVICE"}}</tool_call>' % DAR
    rid = tools.call("top_complaints", {"hotel": DAR, "aspect": "SERVICE"})["complaints"][0]["example_review_id"]
    bad = f'**Summary:** Service is weak.\n- "كلام ماحدش قاله" [R:{rid}]\n'
    result = ag.BilingualAgent(FakeLLM('{"status": "ok", "reason": "x", "steps": []}', search, bad, bad, bad), tools).run(question)
    assert "ماحدش" not in result["answer"] and "Service is weak" in result["answer"] and not result["verification"]["passed"]


PRIORITY = '<tool_call>{"name": "priority_score", "arguments": {"hotel": "%s"}}</tool_call>' % DAR


def test_a_good_draft_is_not_lost_to_bad_rewrites(tools):
    good = '**Summary:** Fix the service first.\n"nobody said this" [R:123]\n'
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', PRIORITY, good, "**Summary:** Fix the rooms first.",
                  "**Summary:** Fix the location first.")
    result = ag.BilingualAgent(llm, tools).run("What should Dar Al Naeem fix first?")
    assert result["answer"].startswith("**Summary:** Fix the service first.") and "The Verifier removed 1" in result["answer"]
    assert "nobody" not in result["answer"] and not result["verification"]["passed"]


@pytest.mark.parametrize("question, note", [("What should Dar Al Naeem fix first?", ag.REJECTED_NOTE["en"]),
                                            ("أصلح إيه الأول في دار النعيم؟", ag.REJECTED_NOTE["ar"])])
def test_a_rejected_answer_carries_a_warning(tools, question, note):
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', PRIORITY, *["**Summary:** Fix the rooms first."] * 3)
    assert ag.BilingualAgent(llm, tools).run(question)["answer"].endswith(note)


@pytest.mark.parametrize("question, travellers", [
    ("ما نسبة الآراء السلبية عن المرافق في دار النعيم؟", "all"), ("What share of facilities opinions at Dar Al Naeem are negative?", "all"),
    ("المسافرين المنفردين رأيهم إيه في دار النعيم؟", "solo"), ("What do solo travellers think of Dar Al Naeem?", "solo")])
def test_a_traveller_filter_needs_a_traveller_in_the_question(tools, question, travellers):
    call = '<tool_call>{"name": "aspect_summary", "arguments": {"hotel": "%s", "traveller_type": "solo"}}</tool_call>' % DAR
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', call, "**Summary:** Done.", '{"supported": true}')
    agent = ag.BilingualAgent(llm, tools)
    agent.run(question)
    assert agent.tool_log[0]["result"]["traveller_type"] == travellers


# ---------------- percentages ----------------
@pytest.fixture
def counted(checker):
    """An agent that just asked for the numbers of one hotel: SERVICE 70.5% negative (103 of 146), FACILITIES 75.7% (78 of 103), ROOMS 86.2% (100 of
    116), ROOMS_AMENITIES 91.7% (44 of 48)."""
    result = checker.tools.aspect_summary(DAR)
    checker.tool_log = [{"tool": "aspect_summary", "args": {}, "result": result}]
    return checker


def rejected(agent, text, question=""):
    """The numbers and percentages of a draft that the deterministic rules reject."""
    agent.lang = "ar" if ag.has_arabic(text) else "en"
    problems, numbers, _ = agent.check_numbers_and_citations(text, question)
    wrong = sorted({*numbers, *(value for *_, value, _ in agent.wrong_shares(text))})
    assert len(problems) >= len(wrong) and (wrong or not problems), problems
    return wrong


@pytest.mark.parametrize("text, wrong", [
    ("الخدمة: 70.5% سلبي (n=146).", []), ("Service: 70.5% negative (n=146, a large sample).", []), ("About 71% of the opinions about service are negative.", []),
    ("نسبة الآراء السلبية عن الخدمة ٧٠٫٥٪", []), ("تعامل الموظفين: 70.5% سلبي", []), ("Service: 72% negative.", [72]),
    # neutral and mixed: the tools only give the counts
    ("الغرف: 2.6% محايد و0.9% مختلط (n=116).", []), ("Rooms: 3% neutral, 1% mixed.", []), ("الغرف: 14.3% محايد (n=1).", [14.3]), ("الغرف: 0.9% محايد", [0.9]),
    # the right number for another aspect or polarity, or with another sample size
    ("الغرف: 70.5% سلبي.", [70.5]), ("Location: 70.5% negative.", [70.5]), ("الخدمة: 70.5% إيجابي.", [70.5]), ("الخدمة: 70.5% سلبي (n=104).", [70.5]),
    ("الخدمة: 70.5% سلبي، n=104", [70.5]), ("الخدمة (70.5% سلبي) والغرف (86.2% سلبي)", []), ("مرافق الغرفة: 91.7% سلبي (n=48).", []), ("المرافق: 91.7% سلبي.", [91.7]),
    ("معدات غرف النوم: 91.7% سلبي", []), ("Equipment in the rooms: 91.7% negative", []), ("Both shares are below 7%.", [7]),
    # the share of an aspect is not the share of one word from the reviews
    ("- المواقف: 75.7% سلبي (n=103)", [75.7]), ("- **الواي فاي**: 75.7% سلبي", [75.7]), ("- Parking: 75.7% negative", [75.7]), ("| Wi-Fi | 75.7% |", [75.7]),
    ('- "المواقف": 75.7% سلبي [R:114466]', [75.7]), ('75.7% سلبي: "الأكل بارد"', []), ('75.7% سلبي "من الحرم" [R:114466]', []), ('75.7% سلبي عن "الحرم"', [75.7]), ("75.7% سلبي عن المواقف", [75.7]), ("المرافق، وأولها المواقف: 75.7% سلبي", []), ('"المرافق": 75.7% سلبي', []),
    ("المسبح قديم. 75.7% سلبي", []), ("يجب التعامل مع المشكلة: 75.7% سلبي", []), ("75.7% سلبي (n=103) بسبب المواقف", []), ("75.7% negative, mostly parking", []), (f"- {DAR}: 75.7% سلبي", []), ("الإقامة عموما: 79.8% سلبي", []),
    # nor of people
    ("75.7% من النزلاء غير راضين عن المرافق", [75.7]), ("70.5% of guests are unhappy with the service", [70.5]), ("70.5% of guests' opinions about service are negative", []),
    ("70.5% من آراء النزلاء عن الخدمة سلبية", [])])
def test_a_percentage_must_be_the_share_that_a_tool_gave(counted, text, wrong):
    assert rejected(counted, text) == wrong


@pytest.mark.parametrize("question, text, right", [
    ("", "الغرف: 1% محايد (n=1)", "The neutral share is 2.6% for ROOMS (n=116)."), ("كام في المية من الآراء عن الغرف محايد؟", "- 14.3% محايد", "2.6% for ROOMS (n=116)"),
    ("", "Service: 72% negative", "The negative share is 70.5% for SERVICE (n=146)."), ("", "- 72% negative", "Copy the right pct_ value"),
    ("", "Service: below 72%", "Copy the right pct_ value")])
def test_the_verifier_says_which_share_is_right(counted, question, text, right):
    problems = counted.check_numbers_and_citations(text, question)[0]
    assert any(right in p and p.endswith("Do not mention this correction.") for p in problems), problems


@pytest.fixture()
def compared(checker):
    """PRICE of Hilton Jeddah: 12.0% positive, 88.0% negative (n=92). Of Makkah Hilton: 7.2% and 92.8% (n=69)."""
    checker.tool_log = [{"tool": "compare_hotels", "args": {}, "result": checker.tools.compare_hotels(["هيلتون جدة", "فندق مكة هيلتون"], "PRICE")}]
    return checker


@pytest.mark.parametrize("text, wrong", [
    ("تقييمات سلبية أكثر لفندق مكة هيلتون (88% سلبي مقابل 12% إيجابي)", [88]), ("- فندق مكة هيلتون: 88.0% سلبي", [88]), ("- هيلتون جدة: 88.0% سلبي", []),
    ("- هيلتون جدة: 12.0% إيجابي (n=92)، 92.8% سلبي", [92.8]), ("- Makkah Hilton: 7.2% positive, 88% negative", [88]), ("| Hilton Jeddah | 7.2% |", [7.2]),
    ("**مكة هيلتون**\n- 7.2% إيجابي\n- 88% سلبي", [88]), ("**هيلتون جدة**\n- 88% سلبي\n\nالخلاصة العامة\n- 92.8% سلبي", []),
    # behind the percentage
    ("88% سلبي في هيلتون جدة مقابل 92.8% لفندق مكة هيلتون", []), ("92.8% سلبي في هيلتون جدة مقابل 88% لفندق مكة هيلتون", [88, 92.8]),
    ("88% negative at Makkah Hilton and 92.8% at Hilton Jeddah", [88, 92.8]), ("Hilton Jeddah has 88% negative, compared to 92.8% for Makkah Hilton", []),
    ("السعر في مكة أسوأ: 92.8% سلبي، وفي جدة 88%", []), ("السعر: 92.8% سلبي لهيلتون جدة", [92.8]),
    # not clear whose it is
    ("Hilton Jeddah is better than Makkah Hilton (12.0% vs 7.2%)", []), ("هيلتون جدة أحسن (12% مقابل 7.2%)", []), ("Hilton Jeddah: 12% positive, higher than at Makkah Hilton", []),
    ("Hilton has 88% negative.", []), ("Prices: 88% negative and 92.8% negative", [])])
def test_a_percentage_must_belong_to_the_hotel_that_it_is_given_to(compared, text, wrong):
    assert rejected(compared, f"السعر\n{text}" if ag.has_arabic(text) else f"Price\n{text}") == wrong


def test_the_verifier_says_which_share_the_hotel_has(compared):
    problem = compared.check_numbers_and_citations("السعر في مكة هيلتون: 88% سلبي", "")[0][0]
    assert problem.startswith("88% is the share of هيلتون جدة, not of فندق مكة هيلتون. For فندق مكة هيلتون: The negative share is 92.8% for PRICE (n=69).")
    compared.lang = "en"
    assert "88% is the share of Hilton Jeddah, not of Makkah Hilton." in compared.check_numbers_and_citations("Price at Makkah Hilton: 88% negative", "")[0][0]


@pytest.fixture()
def complained(counted):
    """It also asked what guests complain about: 78 opinions about FACILITIES, of which the lifts have 15 ("المصاعد") and parking 14, 13 and 10."""
    counted.tool_log.append({"tool": "top_complaints", "args": {}, "result": counted.tools.top_complaints(DAR, "FACILITIES")})
    return counted


@pytest.mark.parametrize("text, wrong", [
    ('- 78 من آراء الضيوف حول "المواقف" سلبية', True), ('- ٧٨ شكوى سلبية عن "المصاعد" أو "المواقف"', True), ("- 78 complaints about parking", True),
    ("- 103 negative opinions about the internet", True), ("78 نزيل اشتكوا من المصاعد", True), ("- المصاعد: 15 شكوى", False), ("13 complaints about parking", False),
    ("المرافق: 78 شكوى، منها 15 عن المصاعد", False), ("78 شكوى سلبية أبرزها المصاعد", False), ("78 complaints, mostly about parking", False),
    ("15 من 78 شكوى عن المصاعد", False), ("15 of the 78 complaints are about the lifts", False), ("78 شكوى سلبية", False), ("- المصاعد (15 من 78)", False)])
def test_the_number_for_an_aspect_is_not_the_number_for_a_word(complained, text, wrong):
    complained.lang = "ar" if ag.has_arabic(text) else "en"
    problems = complained.check_numbers_and_citations(text, "")[0]
    assert bool(problems) == wrong == bool(complained.unsupported(text)) and all("as a whole, not for" in p for p in problems), problems


@pytest.mark.parametrize("text, advice", [
    ("- المصاعد: 75.7% سلبي (n=103)", 'No tool gives a share for "المصاعد". Write its number of complaints (15), or delete the line.'),
    ("- المواقف: 14% سلبي", 'No tool gives a share for "المواقف". Write its number of complaints (13), or delete the line.'),
    ("- 78 شكوى عن المصاعد", '78 is the number for FACILITIES as a whole, not for "المصاعد". Write its number of complaints (15), or delete the line.'),
    ("- الانترنت: 75.7% سلبي", 'No tool gives a share for "الانترنت". Write the name of the aspect next to the percentage, or delete the line.')])
def test_the_verifier_says_what_is_known_about_a_word(complained, text, advice):
    complained.lang = "ar"
    assert advice in " ".join(complained.check_numbers_and_citations(text, "")[0])


def test_a_line_without_an_aspect_is_about_the_question(counted):
    counted.lang, counted.question = "ar", "إيه نسبة الآراء المختلطة عن الخدمة؟"
    assert counted.corrected("- 0% مختلط (n=0)") == "- 0% مختلط (0 من 146)"      # HOTEL and SERVICE have 0% mixed, with 84 and 146 opinions
    assert rejected(counted, "- 0% مختلط (n=84)", counted.question) == [0] and rejected(counted, "- 0% مختلط (n=146)", counted.question) == []
    counted.question = ""
    assert counted.corrected("- 0% مختلط (n=0)") == "- 0% مختلط (n=0)"


@pytest.mark.parametrize("question, text, wrong", [
    ("", "الخلاصة: الخدمة أهم مشكلة.\n- 70.5% سلبي (n=146)", []), ("", "الخلاصة: الخدمة أهم مشكلة.\n\n- 86.2% سلبي (n=116)", [86.2]),
    ("", "**Service**\n- 70.5% negative\n**Rooms**\n- 86.2% negative", []), ("", "**Service**\n- 86.2% negative\n**Rooms**\n- 86.2% negative", [86.2]),
    ("", "The worst is the cleanliness of the rooms.\n- 86.2% negative", [86.2]), ("", "أسوأ حاجة نظافة الغرف.\n- 86.2% سلبي", [86.2]),
    ("", "أسوأ حاجة النظافة والغرف.\n- 86.2% سلبي", []), ("", "- 86.2% سلبي", []), ("كام في المية من الآراء عن الخدمة سلبية؟", "- 86.2% سلبي", [86.2]),
    ("كام في المية من الآراء عن الخدمة سلبية؟", "- 70.5% سلبي\n**الغرف**\n- 86.2% سلبي", [])])
def test_a_line_without_an_aspect_goes_on_about_the_one_above(counted, question, text, wrong):
    assert rejected(counted, text, question) == wrong
    problems = counted.check_numbers_and_citations(text, question)[0]
    assert problems == ["86.2% is the share of ROOMS, but its line does not say so. Write the name of the aspect next to it, or delete the line. "
                        "Do not mention this correction."][:len(wrong)]


@pytest.mark.parametrize("text, aspects", [
    ("room cleanliness", "CLEANLINESS"), ("Cleanliness of the rooms", "CLEANLINESS"), ("نظافة الغرف", "CLEANLINESS"), ("cleanliness and rooms", "CLEANLINESS ROOMS"),
    ("النظافة والغرف", "CLEANLINESS ROOMS"), ("Food_drinks", "FOOD_DRINKS"), ("rooms_amenities", "ROOMS_AMENITIES")])
def test_names_of_aspects(checker, text, aspects):
    assert checker.aspects_in(text) == (set(aspects.split()), set())


def test_percentages_from_elsewhere(counted):
    note = "دقة موديلاتنا 71.9%"
    counted.tool_log[0]["result"] = {**counted.tool_log[0]["result"], "example": "<review>الأسعار زادت 15%</review>", "note": "F1 = 0.719"}
    assert rejected(counted, f"{note}، والأسعار زادت 15%.") == [] == rejected(counted, "النسبة مش 50% زي ما بتقول.", "هل 50% من الآراء سلبية؟")
    counted.tool_log = []
    assert rejected(counted, "الخدمة: 70.5% سلبي.") == [70.5]      # nothing was asked, so nothing is known


def test_only_the_wrong_percentage_is_removed(counted):
    text = "**الخلاصة:** الخدمة 70.5% سلبي.\n- الغرف: 70.5% سلبي\n- المواقف: 75.7% سلبي\n- المرافق: 75.7% سلبي\n"
    kept = "**الخلاصة:** الخدمة 70.5% سلبي.\n- المرافق: 75.7% سلبي"
    counted.lang = "ar"
    assert counted.strip_unsupported(text, [], []) == f"{kept}\n\n> {ag.REMOVED_NOTE['ar'].format(n=2)}"
    assert counted.strip_unsupported(kept, [], []) == kept


@pytest.mark.parametrize("draft, shown", [
    ("الخدمة: 70.5% سلبي (n=103)", "الخدمة: 70.5% سلبي (103 من 146)"), ("Service: 70.5% negative (n=103, large sample).", "Service: 70.5% negative (103 of 146, large sample)."),
    ("الخدمة: ٧٠٫٥٪ سلبي (ن=١٠٣)", "الخدمة: ٧٠٫٥٪ سلبي (103 من 146)"), ("الخدمة: 70.5% سلبي (n=146)", "الخدمة: 70.5% سلبي (n=146)"),
    ("الخدمة: 70.5% سلبي (n=50)", "الخدمة: 70.5% سلبي (n=50)"), ("70.5% من التقييمات عن الخدمة سلبية", "70.5% من الآراء عن الخدمة سلبية"),
    ("70.5% of reviews are negative (n=146)", "70.5% of opinions are negative (n=146)"), ("70.5% من آراء النزلاء في التقييمات",) * 2,
    ("70.5% of service-related reviews are negative", "70.5% of service-related opinions are negative"), ("70.5% of opinions in the reviews",) * 2,
    ("70.5% من جميع التقييمات سلبية", "70.5% من جميع الآراء سلبية"),
    ("70.5% of guest complaints (n=146) are negative", "70.5% of opinions (n=146) are negative"), ("70.5% of complaints are about parking",) * 2])
def test_habits_of_the_language_model_are_corrected(counted, draft, shown):
    counted.lang = "ar" if ag.has_arabic(draft) else "en"
    assert counted.corrected(draft) == shown


def test_other_ways_to_write_a_citation(checker):
    checker.tools.seen_review_ids = {114466}
    assert checker.corrected('[114466] "x" [114467] [2016]') == '[R:114466] "x" [114467] [2016]'
    assert checker.corrected("- 70% (n=5) [R:unavailable]\n- [R: غير متاح] x [R:7]") == "- 70% (n=5)\n- x [R:7]"


@pytest.mark.parametrize("text, shown", [
    ("a 70.5% (n=146)\nb\n- a\n  a 70.5% (n=146)\nb", "a 70.5% (n=146)\nb\n- a\nb"), ("Rooms: 86.2%, and so on\n\nRooms: 86.2%, a", "Rooms: 86.2%, and so on\n"),
    ("a 5\n\na 5\n  \na 5\n\n  - b", "a 5\n\n  - b"),
    ("The rooms are the worst here.\n\nThe rooms are the worst here.\n\nThe rooms are the wor", "The rooms are the worst here.\n\n"),
    ("**A:**\n- nothing\n\n**B:**\n- nothing\n", "**A:**\n- nothing\n\n**B:**\n- nothing\n"), ("- a\n- b\n-", "- a\n- b\n-"), ("", "")])
def test_a_repeated_line_is_dropped(text, shown):
    assert ag.without_repeats(text) == shown


@pytest.mark.parametrize("draft, shown", [
    ('"لا يوجد مطعم" [R:7]', '"لايوجد مطعم" [R:7]'), ('- <review>الأثاث قديم جداً</review> [R:7]', '- <review>الاثاث قديم جدا</review> [R:7]'),
    ('"Wi-Fi  is BAD" [R:7]', '"wi-fi is bad" [R:7]'), ('"الغرف 5 نجوم" [R:7]', '"الغرف ٥ نجوم" [R:7]'), ('"لا يوجد مسبح" [R:7]', '"لا يوجد مسبح" [R:7]'),
    ('"المرافق" أهم مشكلة', '"المرافق" أهم مشكلة')])
def test_a_quote_gets_the_exact_text_of_the_review(checker, monkeypatch, draft, shown):
    review = "الفندق بعيد. لايوجد مطعم، الاثاث قديم جدا، الغرف ٥ نجوم and wi-fi is bad"
    monkeypatch.setattr(ag.BilingualAgent, "review_texts", lambda self, ids: [review] if 7 in ids else [])
    assert checker.corrected(draft) == shown


SUMMARY = '<tool_call>{"name": "aspect_summary", "arguments": {"hotel": "%s"}}</tool_call>' % DAR


@pytest.mark.parametrize("question, right, wrong", [
    ("النزلاء بيقولوا إيه عن دار النعيم؟", "**الخلاصة:** الخدمة 70.5% سلبي (n=146).", "- المواقف: 75.7% سلبي (n=103)"),
    ("What do guests say about Dar Al Naeem?", "**Summary:** Service is 70.5% negative (n=146).", "- Parking: 75.7% negative (n=103)")])
def test_a_stubborn_llm_cannot_show_a_wrong_percentage(tools, question, right, wrong):
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', SUMMARY, *[f"{right}\n{wrong}\n"] * 3)
    result = ag.BilingualAgent(llm, tools).run(question)
    assert result["answer"].startswith(right) and "75.7" not in result["answer"] and not result["verification"]["passed"]


@pytest.mark.parametrize("question, guessed", [
    ("What are the three biggest problems at Dar Al Naeem?", True), ("What do guests of Dar Al Naeem complain about most?", True), ("What is the main weakness of Dar Al Naeem?", True),
    ("What is the worst thing about Dar Al Naeem?", True), ("إيه أسوأ حاجة في دار النعيم؟", True), ("Give me the top two issues at Dar Al Naeem.", True),
    ("إيه أكبر 3 مشاكل في دار النعيم؟", True), ("النزلاء بيشتكوا من إيه أكتر في دار النعيم؟", True), ("أبدأ بتحسين إيه في دار النعيم؟", True),
    ("What annoys guests the most at Dar Al Naeem?", True), ("إيه أكتر حاجة مضايقة النزلاء في دار النعيم؟", True),
    # about one aspect, about one thing, or not about the biggest problem
    ("What do guests complain about most in the rooms?", False), ("What do guests complain about most in the bathrooms?", False), ("إيه أكتر مشكلة في الواي فاي؟", False),
    ("What do most guests like?", False), ("إيه أكتر حاجة عاجبة النزلاء في دار النعيم؟", False), ("هل الأولاد بيشتكوا؟", False), ("What do guests say about Dar Al Naeem?", False)])
def test_the_biggest_problem_needs_the_ranking(counted, question, guessed):
    assert counted.unranked(question) == guessed
    counted.tool_log.append({"tool": "priority_score", "args": {}, "result": counted.tools.priority_score(DAR)})
    assert not counted.unranked(question)


@pytest.mark.parametrize("question, rejected_draft", [
    ("Are the prices at Dar Al Naeem better than elsewhere?", False), ("What should Dar Al Naeem fix first?", True), ("Is the location good, and what should I fix first?", True)])
def test_the_ranking_is_not_the_answer_to_a_question_about_one_aspect(counted, question, rejected_draft):
    counted.lang = "en"
    counted.tool_log.append({"tool": "priority_score", "args": {}, "result": counted.tools.priority_score(DAR)})
    problems = counted.check_numbers_and_citations("Summary: guests are happy with the prices.", question)[0]
    assert any(p.startswith("The summary names PRICE first") for p in problems) == rejected_draft


def test_a_comparison_of_prices_names_the_better_hotel(tools):
    prices = tools.compare_hotels(["هيلتون جدة", "فندق مكة هيلتون"], "PRICE")
    assert prices["guests_like_the_prices_more_at"] == "هيلتون جدة"      # 12.0% positive, the other 7.2%
    assert set(tools.compare_hotels(["هيلتون جدة", "فندق مكة هيلتون"], "SERVICE")) == set(prices) - {"guests_like_the_prices_more_at"}
    assert "guests_like_the_prices_more_at" not in tools.compare_hotels(["هيلتون جدة", "فندق مكة هيلتون"])      # all aspects


@pytest.mark.parametrize("summary, right", [
    ("**الخلاصة:** هيلتون جدة أحسن في رأي النزلاء من حيث الأسعار", True), ("Summary: Guests like the prices at Hilton Jeddah more than at Makkah Hilton.", True),
    ("Summary: Makkah Hilton is better than Hilton Jeddah.", False), ("Summary: Hilton Jeddah is worse on prices than Makkah Hilton.", False),
    ("**الخلاصة:** هيلتون جدة عليه شكاوى أكثر", False), ("Summary: Both hotels have the same prices.", False)])
def test_the_second_check_cannot_change_a_price_comparison(tools, summary, right):
    agent = ag.BilingualAgent(FakeLLM('{"supported": false, "problems": ["the other one is better"]}'), tools)
    agent.tool_log = [{"tool": "compare_hotels", "args": {}, "result": tools.compare_hotels(["هيلتون جدة", "فندق مكة هيلتون"], "PRICE")}]
    assert (agent.llm_check(summary, "Whose prices are better?")[0] == []) == right


def test_an_english_refusal_with_an_arabic_word_is_translated(tools):
    llm = FakeLLM('{"status": "unanswerable", "reason": "No prices in money (e.g., in ريال)"}', "لا توجد أسعار بالريال")
    assert ag.BilingualAgent(llm, tools).run("سعر الليلة كام ريال؟")["answer"].endswith("لا يمكن الإجابة: لا توجد أسعار بالريال")


def test_only_one_hotel_is_ranked(counted):
    counted.tool_log.append({"tool": "aspect_summary", "args": {}, "result": counted.tools.aspect_summary("هيلتون جدة")})
    assert not counted.unranked("Which hotel has the biggest problems?")


@pytest.mark.parametrize("question, guess, right", [
    ("What are the biggest problems at Dar Al Naeem?", "**Summary:** The rooms are the biggest problem.", "**Summary:** The service is the biggest problem."),
    ("إيه أكبر مشكلة في دار النعيم؟", "**الخلاصة:** أكبر مشكلة هي الغرف.", "**الخلاصة:** أكبر مشكلة هي الخدمة.")])
def test_a_guessed_ranking_is_sent_back(tools, question, guess, right):
    ranking = '<tool_call>{"name": "priority_score", "arguments": {"hotel": "%s"}}</tool_call>' % DAR
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', SUMMARY, guess, ranking, right, '{"supported": true}')
    result = ag.BilingualAgent(llm, tools).run(question)
    assert result["answer"] == right and result["verification"]["passed"] and "Call priority_score" in result["verification"]["attempts"][0]["deterministic"][0]


def test_an_empty_draft_is_never_the_answer(tools):
    good = "**الخلاصة:** الخدمة هي المشكلة."
    llm = FakeLLM('{"status": "ok", "reason": "x", "steps": []}', *[SUMMARY] * 9, good, '{"supported": true}')      # it asks for a ninth tool
    result = ag.BilingualAgent(llm, tools).run("النزلاء بيقولوا إيه عن دار النعيم؟")
    assert result["answer"] == good and result["verification"]["passed"]


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_an_invented_citation_comes_with_an_instruction(counted, lang):
    counted.lang, counted.drafts = lang, []
    first, second = (counted.check_numbers_and_citations("Fine [R:1234].", "")[0] for _ in range(2))
    assert len(second) == 2 and second[1].startswith("Delete these citations and their quotes, keep the rest")
    assert first == second[:1 if lang == "ar" else 2]      # the first time an Arabic draft may still look for real reviews


@pytest.mark.parametrize("reply, found, status", [
    ('{"supported": false, "problems": ["The quote is not about the rooms", "The ans', ["The quote is not about the rooms", "The ans"], "unsupported"),
    ('{"supported": true}', [], "supported"), ("I cannot say", [], "verifier output not parseable, treated as pass: I cannot say")])
def test_the_second_check(tools, reply, found, status):
    llm = FakeLLM(reply)
    agent = ag.BilingualAgent(llm, tools)
    assert agent.llm_check("draft", "question") == (found, status) and llm.prompts == [ag.VERIFIER_PROMPT]      # short, so it is rarely cut off


@pytest.mark.parametrize("problem, dropped", [
    ("Service complaints are not the top issue: ROOMS_AMENITIES has 97.3% negative reviews", True), ("Fix the rooms first", True),
    ("The main complaint about the service is not the reception", False), ("The biggest problem is described without evidence", False)])
def test_the_second_check_cannot_change_the_ranking(tools, problem, dropped):
    agent = ag.BilingualAgent(FakeLLM('{"supported": false, "problems": ["%s"]}' % problem), tools)
    agent.tool_log = [{"tool": "priority_score", "args": {}, "result": tools.priority_score(DAR)}]
    assert agent.llm_check("Summary: guests complain most about the service.", "What do guests complain about most?") == (
        ([], "supported: the ranking was checked by code") if dropped else ([problem], "unsupported"))


# ---------------- trace labels and the planner ----------------
def test_trace_labels_every_draft():
    def step(role, thought):
        return {"step": 1, "role": role, "thought": thought, "tool": None, "args": None, "result": None, "seconds": 0}
    steps = [step("Analyst", "writes the answer: **Summary:** bad\n- x..."), step("Verifier", "FAIL: ['x']"),
             step("Analyst", "writes the answer: **Summary:** good..."), step("Verifier", "PASS")]
    trace = {"question": "q", "mode": "full", "total_seconds": 1, "steps": steps}
    text = ag.render_trace(trace)
    assert text.count("Rejected by verifier") == 1 and text.count("Accepted by verifier") == 1 and "**Summary" not in text
    assert text.index("Rejected by verifier") < text.index("bad") < text.index("Accepted by verifier") < text.index("good")
    assert "not checked yet" in ag.render_trace({**trace, "steps": steps[:1]})
    assert "مرفوض من المراجِع (Rejected by verifier)" in ag.render_trace(trace, "ar")


def test_what_changes_in_the_prompts(tools):
    prompts = ag.BilingualAgent(FakeLLM(), tools).prompts
    assert all(ag.PLANNER_DATA in prompts[lang][0] for lang in ("en", "ar"))
    parent = rt.AgentSystem(None, tools)
    assert prompts["ar"] == (parent.planner_prompt.replace("Tools the", ag.PLANNER_DATA + "Tools the"), parent.analyst_prompt)
    for old, new in ag.PROMPT_EN:
        assert old in parent.analyst_prompt and new in prompts["en"][1], old


@pytest.mark.parametrize("question, about_prices", [
    ("Whose prices do guests like better: Hilton Jeddah or Makkah Hilton?", True), ("Is Dar Al Naeem too expensive?", True), ("Is it good value for money?", True),
    ("أسعار مين أحسن في رأي النزلاء؟", True), ("هل النزلاء شايفين هيلتون جدة غالي؟", True), ("الليلة بتكلف كام؟", True),
    ("What do guests say about the service?", False), ("إيه أسوأ حاجة في دار النعيم؟", False)])
def test_only_price_questions_get_the_note_about_prices(tools, question, about_prices):
    llm = FakeLLM('{"status": "unanswerable", "reason": "x"}', "x")      # the reason may be translated
    ag.BilingualAgent(llm, tools).run(question)
    assert (ag.PLANNER_PRICE in llm.prompts[0]) == about_prices and llm.prompts[0].count(ag.PLANNER_DATA) == 1


def test_saved_runs_pass_the_same_check(tools):
    run = json.loads((ROOT / "outputs" / "traces" / "demo_1.json").read_text(encoding="utf-8"))
    run["answer"] = f"**الخلاصة:** تمام.\n«كلام ماحدش قاله» [R:{RID}]\n"
    tools.seen_review_ids = {1}
    answer = ag.check_saved(run, tools)
    assert "ماحدش" not in answer and "تمام" in answer and tools.seen_review_ids == {1}
    run["answer"] = "**الخلاصة:** تمام.\nالخدمة: 99.9% سلبي\n"
    assert "99.9" not in ag.check_saved(run, tools)


def test_the_saved_runs_of_the_page_keep_their_percentages(tools):
    for path in sorted((ROOT / "outputs" / "traces").glob("demo_*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        assert ag.check_saved(run, tools).count("%") == run["answer"].count("%"), path.name
