"""The agents of runtime.py, answering in the language of the question.

Arabic questions keep the evaluated Analyst prompt; the Planner, in both languages, is also told which aspect data exists
(PLANNER_DATA), and an English refusal reason is translated. English questions get the same rules with English wording, and
hotels can be named in English. The Verifier's shared rules in runtime.py stay as they are; the names of the aspects are only
rewritten to the aspect codes those rules already understand.

Evidence: on top of the shared rules, the Verifier rejects drafts that cite a review no tool returned, quote words that are not
an exact part of the cited review, write a percentage that is not the share a tool gave for that aspect and polarity, or name the
biggest problem of a hotel without its ranking. remove_unverified() repeats the first three checks as the last step of every run,
in both languages and whatever the LLM wrote, so an invented citation, an altered quote or such a percentage cannot reach the
answer. app/restaurants.py uses the same agent.
"""
import collections
import copy
import functools
import re

import runtime as rt
from language import detect_language, has_arabic
from rapidfuzz import fuzz, process

# English names of the demo hotels (the data has Arabic names only).
HOTEL_EN = {
    "أجنحة بودل التحلية": "Boudl Al Tahlia Suites", "أجنحة طيبة أراك": "Taiba Arac Suites", "الأصيل أجياد": "Al Aseel Ajyad",
    "المروة ريحان من روتانا - مكة": "Al Marwa Rayhaan by Rotana Makkah",
    "انتركونتيننتال دبي فيستيفال سيتي": "InterContinental Dubai Festival City", "برايد للشقق الفندقية": "Pride Hotel Apartments",
    "جيه ايه برج شقق شاطئ الواحة": "JA Oasis Beach Tower Apartments", "دوسيت ريزيدنس مرسى دبي": "Dusit Residence Dubai Marina",
    "رست نايت للشقق الفندقية": "Rest Night Hotel Apartments", "رمادا الشارقة للشقق الفندقية": "Ramada Sharjah Hotel Apartments",
    "روزوود أبوظبي": "Rosewood Abu Dhabi", "ستارز هوم للاجنحة الفندقية - الحمراء": "Stars Home Suites Al Hamra",
    "سوفتيل دبي جميرا بيتش": "Sofitel Dubai Jumeirah Beach", "سوفيتل دبي داون تاون": "Sofitel Dubai Downtown",
    "فندق جولدن توليب المكتان": "Golden Tulip Al Maktan", "فندق دار النعيم": "Dar Al Naeem Hotel",
    "فندق مكارم أم القرى": "Makarem Umm Al Qura", "فندق مكة هيلتون": "Makkah Hilton",
    "فندق وان تو وان - كونكورد الفجيرة": "One to One Concorde Fujairah", "هيلتون جدة": "Hilton Jeddah"}

ASPECT_PHRASES = [      # longest first, so "room amenities" is not read as rooms
    (r"rooms?[ _](?:amenities|facilities|equipment)|(?:facilities|equipment|furniture) (?:in|of) (?:the )?rooms?|amenities", "ROOMS_AMENITIES"),
    (r"food(?:_| (?:and|&) )(?:drinks?|beverages?)|food|breakfast|dining", "FOOD_DRINKS"),
    (r"(?:rooms? )?(?:cleanliness|hygiene)(?: (?:of|in) (?:the )?rooms?)?", "CLEANLINESS"), (r"service|staff", "SERVICE"), (r"location", "LOCATION"),
    (r"prices?|pricing|value for money", "PRICE"), (r"facilities", "FACILITIES"), (r"rooms?", "ROOMS")]
ASPECT_RE = re.compile("|".join(rf"(?P<{code}>\b(?:{words})\b)" for words, code in ASPECT_PHRASES), re.I)
# The same for Arabic, as the LLM writes them. "مرافق الغرفة" is not FACILITIES, and rt.ASPECT_WORDS knows "الغرف" but not "غرف".
EQUIPMENT_AR = r"(?:تجهيزات|معدات|[أا]ثاث|مرافق|مزايا|مستلزمات|لوازم|كماليات|ملحقات|محتويات|[أا]جهز[ةه]|وسائل (?:ال)?راح[ةه])"
ASPECT_PHRASES_AR = [
    (rf"{EQUIPMENT_AR}(?:\s+و(?:ال)?\w+)?\s+(?:في\s+|داخل\s+)?(?:ال)?غرف\w*|تجهيزات", "ROOMS_AMENITIES"),
    (r"[أا]كل\w{0,2}\b|طعام|[إا]فطار|فطور|مشروبات|وجبات", "FOOD_DRINKS"), (r"نظاف\w+(?:\s+(?:ال)?غرف\w*)?", "CLEANLINESS"),
    (r"خدم(?:[ةه]|ت\w+)|موظف\w*|طاقم(?:\s+العمل)?|عاملين", "SERVICE"), (r"موقع\w{0,2}\b", "LOCATION"),
    (r"[أا]سعار\w*|سعر\w{0,2}\b|قيم[ةه]\s+مقابل\s+(?:ال)?(?:مال|سعر)", "PRICE"), (r"مرافق\w{0,2}\b", "FACILITIES"), (r"غرف\w{0,3}\b", "ROOMS"),
    (r"فندق\s+(?:عموم\w*|بشكل\s+عام|ككل)", "HOTEL")]
ASPECT_AR_RE = re.compile(r"(?<!\w)[وفبلك]?(?:ال|ل)?(?:" + "|".join(rf"(?P<{code}>{words})" for words, code in ASPECT_PHRASES_AR) + ")")
CODE_RE = re.compile(rf"\b(?:{'|'.join(rt.ASPECTS)})\b")

# Every way the LLM writes a citation: [R:1], [R:1, R:2], [R: 1, 2], (R:1), R:1, [Review 1], and placeholders like [R:id].
REFERENCE_RE = re.compile(r"[\[(]\s*(?:R|reviews?(?:[ _]?id)?s?)\b\s*[:#]?\s*(?:\d[^\])\n]*|(?:review_)?id\s*)[\])]"
                          r"|\bR\s*:\s*\d+|\breview(?:[ _]id)?s?\s*[:#]?\s*\d{3,}", re.I)

QUOTE_RE = re.compile(r"[\"“«]?<review>(.*?)</review>[\"”»]?|\"([^\"\n]+)\"|“([^”\n]+)”|«([^»\n]+)»|‘([^’\n]+)’"
                      r"|(?<!\w)'([^'\n]+)'(?!\w)|[\"“«]([^\"”»\n]+?)(?=\s*\[R:)", re.S)
SENTENCE_END_RE = re.compile(r"(?<=[.!؟?\n])(?!\d)")
# A question must contain one of these before a tool may count only one type of traveller.
TRAVELLER_RE = re.compile(r"solo|alone|single|individual|couple|famil|kids|child|travell?er|husband|wife|spouse|honeymoon"
                          r"|منفرد|لوحد|لوحده|وحد|فرد|مسافر|عائل|عايل|عيل|عوائل|أسر|اسر|أطفال|اطفال|أولاد|زوج|أزواج|ازواج|عرسان", re.I)
# "65.2% negative (n=69)", and what may stand between "%" and the polarity: "65.2% of the opinions about service are negative".
SHARE_RE = re.compile(r"(?P<share>\d+(?:[.,]\d+)?)\s*(?P<sign>[%٪])(?:[^%٪\n(]*\(?(?P<size>(?<!\w)[nن]\s*=\s*(?P<n>\d+)))?")
POLARITY_RE = re.compile(r"\s*(?:(?:of|من)\b[^.,;:،؛(%٪\n]*?(?:\(n\s*=\s*\d+\)[^.,;:،؛(%٪\n]*?)?\b|(?:are|is|were|was|opinions?|آراء)\s+)?"
                         r"(?:ال)?(?:(?P<positive>positive|[إا]يجابي|موجب)|(?P<negative>negative|سلبي|سالب|غير راض)|(?P<neutral>neutral|محايد)"
                         r"|(?P<mixed>mixed|مختلط))", re.I)
# "30% of reviews" or "30% of room-related reviews" is wrong: every share is a share of the opinions about an aspect.
REVIEWS_RE = re.compile(r"\s*(?:of|من)\s+(?:(?!(?:guests|customers|people|opinions|who|that|in|آراء|الآراء|في|عن)\b)[\w-]+\s+){0,3}?"
                        r"((?:(?:customer|guest)\s+)?reviews\b"
                        r"|(?:customers|guests|(?:(?:customer|guest)\s+)?complaints)\b(?=\s*(?:[(.,;:]|$|are (?:posi|nega)tive))"
                        r"|الريفيوهات|التقييمات|المراجعات)", re.I)
PEOPLE_RE = re.compile(r"\s*(?:of|من)\s+(?:(?:the|all|its|solo)\s+)*(?:(?:guests|customers|visitors|reviewers|travell?ers|people|diners)\b(?!['’])"
                       r"|(?:ال)?(?:ضيوف|نزلاء|زوار|زبائن|عملاء|مسافرين|مراجعين|ناس)\b)", re.I)
# "87 complaints about the internet", but not "13 of 87 complaints are about the internet".
COUNT_RE = re.compile(r"(?<![\w.,])(?<!of )(?<!of the )(?<!من )(?<!أصل )(\d+)\s+(?:(?:من|of)\s+)?(?:[^\W\d]+\s+){0,2}?"
                      r"(?:(?:ال)?(?:[آأا]راء|ر[أا]ي|شك(?:وى|اوى|اوي)|تعليق|تعليقات|تقييم|تقييمات|نزيل|نزلاء|ضيف|ضيوف|زبون|زباين|زبائن)"
                      r"|opinions?|complaints?|reviews?|comments?|guests?|customers?)\b", re.I)
# Things that guests complain about, for an answer that is not in the language of the reviews (BilingualTools.review_words has the rest).
TRANSLATED_WORDS = """wi-fi|wifi|internet|parking|bed|beds|mattress|furniture|bathroom|bathrooms|toilet|toilets|towels|elevator|elevators|lift|lifts
reception|lobby|pool|swimming pool|air conditioning|air conditioner|ac|carpet|carpets|kitchen|tv|television|fridge|bus|buses|shuttle|restaurant|buffet
sea view|noise|lighting|water|gym|linen|sheets|pillows|check-in|corridors|entrance|balcony
نادل|نادله|جرسون|ويتر|انتظار|ديكور|موسيقي|منيو|اطباق|قهوه|بيتزا|برجر|لحم|دجاج|سلطه|حلويات|مواقف|حمام|اطلاله"""
# These stand for the whole hotel or its rooms, or an answer needs them for something else ("مبني على", "التعامل مع المشكلة").
GENERAL_WORDS = "فندق فنادق مكان سكن إقامة شقة جناح خدمات إدارة مبنى اهتمام تعامل"
CAUSE_RE = re.compile(r"[،,;؛.:]|\s[-–—]\s|\b(?:because|due|such|especially|mainly|mostly|including|like|بسبب|ل[أا]ن\w*|مثل|زي|خاص[ةه]|خصوص\w*"
                      r"|منها|معظمها|[أا](?:هم|برز|كثر|غلب|شهر)ها)\b", re.I)
# Whose percentage is it? "58% in X" is X's, but not in "58%, higher than in Y"; and after "36% at X versus" the next one can be anybody's.
OWNER_BEFORE_RE = re.compile(r"(?:\b(?:for|at|in|of|about|with)|(?<!\w)(?:في|لدى|عند|عن|لـ?))\s+(?:the\s+)?$", re.I)
VERSUS_RE = re.compile(r"\b(?:vs|versus|against|compared|than|higher|lower|while|whereas|but|other)\b|مقابل|مقارن|[أا]على|[أا]قل|[أا]كثر|[أا]كبر"
                       r"|[أا]فضل|بينما|لكن|الآخر|الثاني", re.I)
HOTEL_WORD_RE = re.compile(r"(?<!\w)(?:ل{0,2}(?:فندق|مطعم)|hotel|restaurant)\s+$", re.I)
WEAK_NAME_WORDS = "rest night home stars one to by city beach tower residence oasis dubai دبي شاطئ برج الواحة سيتي بيتش وان تو طيبة"
VERIFIER_PROMPT = f"{rt.VERIFIER_PROMPT} Name at most two problems, each in one short sentence."      # a long list is cut off
CUT_VERDICT_RE = re.compile(r'"supported"\s*:\s*false\b(?:.*?"problems"\s*:\s*\[)?(.*)', re.S)
FIRST_RE = re.compile(r"\b(?:first|priorit\w+|rank\w*)\b|[أا]ول|ترتيب|[أا]هم|السبب", re.I)
# "What are the biggest problems?", "What do guests complain about most?", "What is the worst thing?"
MOST = (r"\b(?:biggest|largest|main|major|top|key|most|first|priorit\w+|start\w*)\b"
        r"|(?<!\w)(?:و?ال)?(?:[أا](?:كبر|هم|كتر|كثر|برز|ول[ىي]?|ولوي\w+|بد[أا])|ضعف)\b")
PROBLEM = (r"\b(?:problems?|issues?|complain\w*|fix\w*|improv\w*|weak\w+|annoy\w*|bother\w*|dislike\w*|unhappy|upset\w*)\b"
           r"|مشك\w+|مشاكل|شك(?:وى|اوى|اوي)|شتك\w*|صلح|صلاح|تحسين|ضعف|عيوب|زعلان|ضايق|زعج|مش عاجب")
RANKING_RE = re.compile(rf"(?:{MOST}).*(?:{PROBLEM})|(?:{PROBLEM}).*(?:{MOST})|\bworst\b|[أا]سو[أا]\b", re.I | re.S)
PLANNER_DATA = ("For EVERY hotel and EVERY aspect in the lists above, food and location included, the data has the number of guest "
                "opinions, the positive and negative shares, and the review sentences. Questions about how many opinions, "
                "what share, which hotel is better, or what guests say about an aspect are therefore \"ok\".\n")
# Only for questions about prices: the prompt says that there are no prices in money, and the Planner then refused opinions about prices as well.
PRICE_RE = re.compile(r"\bpric\w+|\bexpensive\b|\bcheap\w*|\bcosts?\b|\bvalue\b|\bafford\w*|سعر|[أا]سعار|غالي|[أا]غلى|رخيص|[أا]رخص|كلف", re.I)
BETTER_RE = re.compile(r"\b(?:better|happier|more|prefer\w*|best)\b|[أا]حسن|[أا]فضل|يفضل|[أا]كثر رضا|راضين [أا]كثر", re.I)
WORSE_RE = re.compile(r"\b(?:worse|worst|less|not|no|unhapp\w*|negative|complain\w*|expensive)\b|[أا]سو[أا]|[أا]قل|شكاو|شكوى|سلبي|زعلان|غير|ليس|مش|لا يمكن", re.I)
PLANNER_PRICE = ("PRICE is the aspect for what guests think of the prices. Whether they find a hotel expensive, and which of two hotels has the prices "
                 "that they like better, is \"ok\": compare_hotels compares the positive share of PRICE. Only amounts of money are "
                 "\"unanswerable\": what a room costs, or which one costs less.\n")

PROMPT_EN = [("Quote evidence without the <review> tags.",
              "Quote evidence without the <review> tags, copied character by character from the tool result: keep spelling "
              "mistakes, digits and punctuation, and do not shorten, join or translate. Use quotation marks only for such quotes."),
             ("7. You may call at most", "7. A tool error is never a reason to refuse: read it, correct the arguments and call "
                                         "the tool again. You may call at most"),
             ("aspect to get evidence.", "aspect to get evidence. Do not call priority_score for any other question."),
             ("only with review_ids returned by search_reviews or top_complaints.",
              "only with review_ids returned by search_reviews or top_complaints. If you called neither, write no citation and "
              "no quote, and do not mention that they are missing."),
             ("then evidence quotes with [R:id];", "then, only if search_reviews or top_complaints returned reviews, quotes from "
                                                   "them with their [R:id];"),
             ("**الخلاصة:**", "**Summary:**"), ("لا يمكن الإجابة:", "Cannot answer:"), ("عينة صغيرة", "small sample"),
             ("35.2% سلبي", "35.2% negative"),
             ("Answer in the language of the question (Arabic by default), in Markdown:",
              "Answer in English, in Markdown. Only quotes from reviews and hotel names may stay in Arabic:")]
ANSWER_EN = [("**الخلاصة:**", "**Summary:**"), ("لا يمكن الإجابة:", "Cannot answer:"),
             ("⚠️ المراجِع لم يستطع تأكيد:", "⚠️ The Verifier could not confirm:")]
REMOVED_NOTE = {"ar": "⚠️ حذف المراجِع {n} جملة لم يمكن التحقق من أرقامها أو مصادرها أو نص اقتباسها.",
                "en": "⚠️ The Verifier removed {n} sentence(s) whose numbers, sources or quotes could not be verified."}
REJECTED_NOTE = {"ar": "⚠️ المراجِع رفض الإجابة دي ومحدش أكدها: راجعها قبل ما تعتمد عليها.",
                 "en": "⚠️ The Verifier rejected this answer and nothing confirmed it: check it before you rely on it."}
DRAFT_LABELS = {"FAIL": ("❌ **Rejected by verifier**", "❌ **مرفوض من المراجِع (Rejected by verifier)**"),
                "PASS": ("✅ **Accepted by verifier**", "✅ **مقبول من المراجِع (Accepted by verifier)**"),
                None: ("⏳ **Draft, not checked yet**", "⏳ **مسودة لسه ما اتراجعتش (Draft, not checked yet)**")}


def replace_all(text, pairs):
    for old, new in pairs:
        text = text.replace(old, new)
    return text


def review_ids(reference):
    return [int(i) for i in re.findall(r"\d+", reference.translate(rt.ARABIC_DIGITS))]


def plain_citations(text):
    """[R:1, R:2] -> [R:1] [R:2], the only form the Verifier's citation rule reads. Placeholders are dropped."""
    return REFERENCE_RE.sub(lambda m: " ".join(f"[R:{i}]" for i in review_ids(m.group())), text)


def quotes_in(text):
    """-> [(start, end, quoted text, ids)]; start:end covers the quote and its citation, ids is empty without a citation.

    A quote belongs to the citations that follow it on its line, or to the one before it when the line starts with a
    citation. A citation alone on the next line also counts. Citations next to each other form one group.
    """
    quotes = [(m.start(), m.end(), next(g for g in m.groups() if g is not None)) for m in QUOTE_RE.finditer(text)]
    groups = []
    for m in REFERENCE_RE.finditer(text):
        if any(start < m.start() and m.end() < end for start, end, _ in quotes):
            continue
        if groups and re.fullmatch(r"[ \t,،;؛&و]*(?:and)?[ \t]*", text[groups[-1][1]:m.start()]):
            groups[-1] = (groups[-1][0], m.end(), groups[-1][2] + review_ids(m.group()))
        else:
            groups.append((m.start(), m.end(), review_ids(m.group())))
    found = []
    for start, end, quote in quotes:
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end) if "\n" in text[end:] else len(text)
        after = [g for g in groups if end <= g[0] and (g[1] <= line_end or not text[line_end:g[0]].strip(" \t\r\n-*>(")
                                                       and not text[end:line_end].strip())]
        before = [g for g in groups if line_start <= g[0] and g[1] <= start]
        cited_first = before and not text[line_start:before[0][0]].strip(" \t-*>•")
        group = before[-1] if before and (cited_first or not after) else after[0] if after else None
        if group:
            found.append((min(start, group[0]), max(end, group[1]), quote, group[2]))
        else:
            found.append((start, end, quote, []))
    return found


def own_words(line, is_label):
    """A line of an answer with blanks for the words that it quotes, except the quotes for which is_label(quote, cited) is true. cited: the
    citation stands next to the quote."""
    for start, end, quote, ids in quotes_in(line):
        i = line.index(quote, start)
        between = re.sub(r"</?review>", "", REFERENCE_RE.sub("", line[start:i] + line[i + len(quote):end]))
        if not is_label(quote, bool(ids) and not re.search(r"\w", between)):
            line = line[:i] + " " * len(quote) + line[i + len(quote):]
    return line


def is_verbatim(quote, texts):
    """True if the quote is an exact part of one of the texts. Only "..." that marks a cut at either end may differ."""
    quote = quote.strip()
    cut = re.sub(r"^(?:\.{3}|…)\s*|\s*(?:\.{3}|…)$", "", quote)
    return any(quote in t or (cut and cut in t) for t in texts)


def remove_unverified(answer, returned_ids, altered=lambda text: [], bad_numbers=()):
    """-> (answer without the sentences that cite a review no tool returned, quote words that are not in the cited review
    or carry an unsupported number; number of sentences removed). altered(text) lists the bad quotes as quotes_in does."""
    spans, bad_quotes = quotes_in(answer), altered(answer)
    cuts = [m.start() for m in SENTENCE_END_RE.finditer(answer)
            if not any(start < m.start() < end for start, end, *_ in spans)]
    kept, removed = [], 0
    for start, end in zip([0, *cuts], [*cuts, len(answer)]):
        piece = answer[start:end]
        references = [review_ids(m.group()) for m in REFERENCE_RE.finditer(piece)]
        if (any(not ids or set(ids) - set(returned_ids) for ids in references) or set(rt.numbers_in(piece)) & set(bad_numbers)
                or any(start < q[1] and q[0] < end for q in bad_quotes)):
            removed += 1
        else:
            kept.append(piece)
    return "".join(kept).strip() if removed else answer, removed


def render_trace(trace, lang="en"):
    """rt.render_trace, with every draft answer labelled by the Verifier's verdict so it cannot pass for the answer."""
    steps = []
    for i, step in enumerate(trace["steps"]):
        if step["role"] == "Analyst" and step["thought"].startswith("writes the answer"):
            verdict = next((s["thought"][:4] for s in trace["steps"][i + 1:] if s["role"] == "Verifier"), None)
            draft = " ".join(re.sub(r"[*#>`]|</?review>?", " ", step["thought"].partition(":")[2]).split())
            label = DRAFT_LABELS.get(verdict, DRAFT_LABELS[None])[lang == "ar"]
            step = {**step, "thought": f"{label}" + (f" — `{draft}`" if draft else "")}
        steps.append(step)
    return rt.render_trace({**trace, "steps": steps})


def aspect_codes(text):
    return ASPECT_AR_RE.sub(lambda m: m.lastgroup, ASPECT_RE.sub(lambda m: m.lastgroup, text))


def letters(text):
    """-> (the letters and digits of a text, where each of them stands), without what may differ between a quote and its review:
    spaces, punctuation, capital letters and the spelling variants of Arabic letters."""
    found = [(rt.normalize_aggressive(c).lower(), i) for i, c in enumerate(text.translate(rt.ARABIC_DIGITS)) if c.isalnum()]
    return "".join(c for c, _ in found if len(c) == 1), [i for c, i in found if len(c) == 1]


def plain_word(word):
    """A word without spelling variants and without what Arabic writes in front of it: "والمواقف" -> "مواقف"."""
    word = rt.normalize_aggressive(word).lower()
    return re.sub(r"^(?:[وفبك]?ال|و?لل|و(?=\w{4}))(?=\w{2})", "", word)


def plain_words(text):
    return " ".join(plain_word(w) for w in re.findall(r"\w+", text))


Share = collections.namedtuple("Share", "value n aspect polarity hotel", defaults=[None])      # what a tool said
# What an answer says. fits: the shares that it can be. meant: the aspects that a reader thinks of if the line itself names none.
# owners: the hotels that the text gives it to, if the share is only that of another one.
Claim = collections.namedtuple("Claim", "match line value n polarity fits meant owners")


def shares(result, hotel=None):
    """Every percentage in a tool result as a Share. One that a review or the model note mentions has only a value (0.719 is 71.9%)."""
    if isinstance(result, dict):
        found, hotel = [], result.get("hotel", hotel)
        for key, value in result.items():
            if key.startswith("pct_"):
                found.append(Share(value, result["n"], result["aspect"], key.removeprefix("pct_"), hotel))
            elif key == "avg_negative_rate_all_hotels":
                found.append(Share(value, None, result["aspect"], "negative"))
            elif key in ("neutral", "mixed") and result.get("n") and f"pct_{key}" not in result:      # the hotel tools give only the count
                found.append(Share(round(100 * value / result["n"], 1), result["n"], result["aspect"], key, hotel))
            else:
                found += shares(value, hotel)
        return found
    if isinstance(result, list):
        return [share for value in result for share in shares(value, hotel)]
    if not isinstance(result, str):
        return []
    text = result.translate(rt.ARABIC_DIGITS)
    values = [float(m["share"].replace(",", ".")) for m in SHARE_RE.finditer(text)] + [100 * float(x) for x in re.findall(r"\b0\.\d+", text)]
    return [Share(value, None, None, None) for value in values]


def totals(result):
    """-> {(aspect, number)} for every number of opinions about a whole aspect in a tool result."""
    if isinstance(result, dict):
        own = {(result["aspect"], result[key]) for key in ("n", "positive", "negative", "negative_opinions") if key in result and "aspect" in result}
        return own.union(*map(totals, result.values()))
    return set().union(*map(totals, result)) if isinstance(result, list) else set()


def without_repeats(text):
    """Sometimes the language model goes round in circles until its answer is cut off. A sentence or a line with a number that was already there is
    dropped (a short heading may come back), and so is a last line that is only the beginning of an earlier one."""
    lines, seen = [], set()
    for line in text.split("\n"):
        if line.strip() not in seen or not (re.search(r"\d", line) or len(line.split()) > 4):
            lines.append(line)
        seen.add(line.strip())
    if any(line.startswith(lines[-1]) and line != lines[-1] for line in lines[:-1] if lines[-1].strip(" -*")):
        lines.pop()
    return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", "\n".join(lines))


class AgentLLM:
    """The language model as the agents use it. It asks the second check for a short verdict, and it keeps the last reply, because the
    shared code shows only 100 characters of a verdict that it cannot read."""

    def __init__(self, llm):
        self.llm, self.reply = llm, ""

    def message(self, message):
        return {**message, "content": VERIFIER_PROMPT} if message["content"] == rt.VERIFIER_PROMPT else message

    def chat(self, messages, tools=None, max_new_tokens=700):
        self.reply = self.llm.chat([self.message(m) for m in messages], tools=tools, max_new_tokens=max_new_tokens)
        return self.reply


class BilingualTools(rt.AgentTools):
    """The same tools and results; a hotel name without Arabic letters is looked up in HOTEL_EN first."""

    def _arabic_name(self, name):
        if has_arabic(name):
            return name
        known = {en: ar for ar, en in HOTEL_EN.items() if ar in set(self.hotels.name)}
        found = process.extract(rt.hotel_key(name), {en: rt.hotel_key(en) for en in known}, scorer=fuzz.token_sort_ratio, limit=1)
        return known[found[0][2]] if found and found[0][1] >= 80 else name

    all_travellers = False      # set by the agent: the question names no traveller type, so no tool may filter by one

    def call(self, name, arguments):
        """The LLM often asks aspect_summary for one aspect. It returns every aspect anyway, so that is not an error."""
        if name == "aspect_summary" and isinstance(arguments, dict) and arguments.get("aspect") in rt.ASPECTS:
            arguments = {k: v for k, v in arguments.items() if k != "aspect"}
        if self.all_travellers and isinstance(arguments, dict):
            arguments = {k: v for k, v in arguments.items() if k != "traveller_type"}
        return super().call(name, arguments)

    @functools.cached_property
    def name_words(self):
        return {plain_word(w) for name in self.hotels.name for w in re.findall(r"\w+", f"{name} {HOTEL_EN.get(name, '')}")}

    @functools.cached_property
    def hotel_words(self):
        """{hotel: the words of its Arabic and of its English name}. "Iris (Pizza)" is called Iris."""
        return {name: [plain_words(n.split(" (")[0]).split() for n in (name, HOTEL_EN.get(name)) if n] for name in self.hotels.name}

    generic_words = {plain_word(w) for w in {*rt.GENERIC_HOTEL_WORDS, *"suites hotel hotels apartments للشقق الفندقية للاجنحة أجنحة شقق فندق al by من".split()}}
    weak_words = {plain_word(w) for w in WEAK_NAME_WORDS.split()}

    @functools.cached_property
    def review_words(self):
        """What the reviews talk about ("مواقف", "waiter"): the target words that our models found ten times or more. Two letters are mostly a
        broken word, unless they are as common as "نت"."""
        found = collections.Counter(plain_words(text) for text, in self.con.execute("SELECT target_text FROM opinion_targets"))
        words = {word for word, n in found.items() if n >= (10 if len(word) > 2 else 100)}
        return words.union(map(plain_words, re.split(r"[|\n]", TRANSLATED_WORDS))) - {*map(plain_word, GENERAL_WORDS.split())}

    def _resolve(self, hotel):
        return super()._resolve(self._arabic_name(hotel))

    def compare_hotels(self, hotels, aspect=None):
        """Guests dislike the prices of most hotels, and then the language model mixed up which one is better. So the result for prices names it."""
        result = super().compare_hotels(hotels, aspect)
        if result["aspect"] == "PRICE" and result["rows"]:
            best = max(row["pct_positive"] for row in result["rows"])
            result = {"guests_like_the_prices_more_at": " = ".join(r["hotel"] for r in result["rows"] if r["pct_positive"] == best), **result}
        return result

    def find_hotel(self, name):
        return super().find_hotel(self._arabic_name(name))


class BilingualAgent(rt.AgentSystem):
    llm_class = AgentLLM
    # Words that can mean several aspects.
    loose = [(re.compile(r"\bplace\b|\boverall\b|\bgeneral\b|المكان|عموم|بشكل عام", re.I), {"HOTEL", "FACILITIES", "LOCATION"}),
             (re.compile("خدمات"), {"SERVICE", "FACILITIES", "ROOMS_AMENITIES"})]

    def __init__(self, llm, tools, **kwargs):
        super().__init__(self.llm_class(llm), tools, **kwargs)
        self.lang, self.question, self.drafts = "ar", "", []
        tools_line = "Tools the Analyst can use:\n"
        planner = self.planner_prompt.replace(tools_line, PLANNER_DATA + tools_line)
        self.prompts = {"ar": (planner, self.analyst_prompt)}
        for ar, en in HOTEL_EN.items():
            planner = planner.replace(f"- {ar}\n", f"- {ar} (English: {en})\n")
        self.prompts["en"] = (planner, replace_all(self.analyst_prompt, PROMPT_EN))

    def question_language(self, question):
        """English or Arabic; Arabic in Latin letters gets an Arabic answer. Hotel names do not count."""
        for name in sorted(self.tools.hotels.name, key=len, reverse=True):
            question = question.replace(name, " ")
        return "en" if detect_language(question) == "english" else "ar"

    def review_texts(self, ids):
        """What a quote may copy: the title and body of these reviews, and their sentences as the tools return them."""
        marks, ids = ",".join("?" * len(ids)), [int(i) for i in ids]
        rows = self.tools.con.execute(f"SELECT title, body FROM reviews WHERE review_id IN ({marks})", ids).fetchall()
        sentences = self.tools.con.execute(f"SELECT text FROM sentences WHERE review_id IN ({marks})", ids).fetchall()
        return [text for row in sentences + rows for text in row if text]

    def altered_quotes(self, text):
        """The quotes in a text that are not verbatim. Quoted aspect and hotel names are labels, not quotes.

        A quote without a citation has no review to compare with: from three words on, it must be in a returned review.
        """
        names = {*self.tools.hotels.name, *HOTEL_EN.values(), *(w for words in rt.ASPECT_WORDS.values() for w in words)}
        note_numbers = [n for n in re.findall(r"\d+\.\d+", self.tools.model_note)]
        bad = []
        for quote in quotes_in(text):
            words, ids = quote[2].strip(), quote[3]
            if words in names or ASPECT_RE.fullmatch(words):
                continue
            if not ids:
                line = text[text.rfind("\n", 0, quote[0]) + 1:].split("\n")[0]
                if len(words.split()) < 3 or words in self.question or any(n in line for n in note_numbers):
                    continue
            if not is_verbatim(words, self.review_texts(ids or self.tools.seen_review_ids)):
                bad.append(quote)
        return bad

    def aspect_codes(self, text):
        return aspect_codes(text)

    def aspects_in(self, line):
        """-> (the aspects that a line of an answer names, those its loose words can mean). A quote names one only as a whole: "المرافق"."""
        line = self.aspect_codes(own_words(line, lambda quote, _: CODE_RE.fullmatch(self.aspect_codes(quote).strip())))
        return set(CODE_RE.findall(line)), set().union(*(aspects for words, aspects in self.loose if words.search(line)))

    def hotels_in(self, text):
        """-> [(start, end, hotels)] for every hotel that a text names, also in part: "مكة" when the tools were asked about Makkah Hilton and Hilton
        Jeddah, and both of them for "Hilton". A hotel that no tool was asked about must have its whole name."""
        names, used = self.tools.hotel_words, {s.hotel for s in shares([entry["result"] for entry in self.tool_log])}
        words = [(m.start(), m.end(), m[0], {plain_word(m[0]), plain_word(re.sub(r"^و?[لبفك](?=\w{3})", "", m[0]))}) for m in re.finditer(r"[^\W\d_]+", text)]
        found, i = [], 0
        while i < len(words):
            runs = {}
            for hotel, name in ((hotel, name) for hotel, both in names.items() for name in both):
                for j in range(len(name)):
                    n = next((k for k in range(len(name) - j) if i + k >= len(words) or name[j + k] not in words[i + k][3]), len(name) - j)
                    run = {w for w in name[j:j + n] if w not in self.tools.generic_words}
                    capital = has_arabic(words[i][2]) or words[i][2][0].isupper()
                    if run and capital and (n > 1 or len(name) == 1 or not run <= self.tools.weak_words) and (hotel in used or n == len(name)):
                        runs[hotel] = max(n, runs.get(hotel, 0))
            length = max(runs.values(), default=0)
            if length:
                found.append((words[i][0], words[i + length - 1][1], {hotel for hotel, n in runs.items() if n == length}))
            i += length or 1
        return found

    def owners(self, text):
        """-> {start of a percentage: the hotels that the text gives it to}, without those where that is not clear. "X: 58% positive, 40% negative"
        and "58% at X" are clear. "X is better than Y (58% vs 36%)" only says that they belong to X and Y."""
        result, heading = {}, set()
        for line_match in re.finditer(r"[^\n]+", text):
            line, base = line_match[0], line_match.start()
            places, found = self.hotels_in(line), list(SHARE_RE.finditer(line))
            if places and not found:      # a heading: "**X**"
                heading = places[0][2] if len(places) == 1 and len(re.findall(r"\w+", line[:places[0][0]] + line[places[0][1]:])) < 3 else set()
            elif places or not re.match(r"\s*(?:[-*•|]|\d)", line):
                heading = set()
            at, last = 0, heading
            for m, following in zip(found, [*(m.start() for m in found[1:]), len(line)]):
                before, between = [p for p in places if at <= p[0] and p[1] <= m.start()], line[at:m.start()]
                at = m.end("sign")
                behind = next((p for p in places if at <= p[0] < following), None)
                if behind:
                    gap = line[at:behind[0]]
                    noun = HOTEL_WORD_RE.search(gap)
                    first = (noun[0] if noun else line[behind[0]:behind[1]]).split()[0]      # "لفندق", "لهيلتون"
                    direct = (first.startswith("ل") and plain_word(first) not in self.tools.name_words | {"فندق", "مطعم"} or first.startswith("لل")
                              or OWNER_BEFORE_RE.search(gap[:noun.start()] if noun else gap))
                    if not direct or re.search(r"[.,;:،؛]", gap) or VERSUS_RE.search(gap):
                        behind = None
                if behind:
                    last, at = behind[2], behind[1]
                elif before:
                    sentence = max((e.end() for e in re.finditer(r"[.!؟?;؛]\s", line[:before[-1][0]])), default=0)
                    last = set().union(*(p[2] for p in before if p[0] >= sentence))
                elif VERSUS_RE.search(between):
                    last = set()
                if last:
                    result[base + m.start()] = last
        return result

    def claims(self, text, question=""):
        """A Claim for every percentage in a text. A share fits if it has this value, one of the aspects that the line names, and the polarity
        that the text writes behind the percentage. If the line names no aspect, those of the question and of the last line that names one come
        first."""
        known, asked = shares([question, *(entry["result"] for entry in self.tool_log)]), self.aspects_in(self.question)[0]
        text, found = text.translate(rt.ARABIC_DIGITS), []
        owners = self.owners(text) if len({s.hotel for s in known} - {None}) > 1 else {}
        for m in SHARE_RE.finditer(text):
            value, polarity = float(m["share"].replace(",", ".")), POLARITY_RE.match(text, m.end("sign"))
            *above, line = text[:m.start()].split("\n")
            line += text[m.start():].split("\n")[0]
            aspects, loose = self.aspects_in(line)
            named = aspects | loose if aspects else loose & {s.aspect for s in known}
            meant = set() if aspects or loose else asked.union(next(filter(None, (self.aspects_in(l)[0] for l in reversed(above))), ()))
            fits = [s for s in known if abs(s.value - value) <= (0.5 if m["share"].isdigit() else 0.051)
                    and (not named or s.aspect in {None, *named}) and (not polarity or s.polarity == polarity.lastgroup)]
            if not named:
                fits = [s for s in fits if s.aspect in (meant or asked)] or fits
            own = [s for s in fits if s.hotel in {None, *owners.get(m.start(), [s.hotel])}]
            if not line.startswith("> ⚠️"):      # the Verifier's own note
                found.append(Claim(m, line, value, None if m["n"] is None else int(m["n"]), polarity and polarity.lastgroup, own or fits, meant,
                                   owners[m.start()] if fits and not own else set()))
        return found

    def hotel_name(self, hotel):
        return HOTEL_EN.get(hotel, hotel) if self.lang == "en" else hotel

    def right_shares(self, claim):
        """What a wrong percentage should have been: the shares with its polarity of the aspects that its line names, or else of those it means."""
        aspects = self.aspects_in(claim.line)[0] or claim.meant or self.aspects_in(self.question)[0]
        known = [s for s in shares([entry["result"] for entry in self.tool_log]) if not claim.owners or s.hotel in claim.owners]
        right = sorted({f"{s.value:g}% for {s.aspect} (n={s.n})" for s in known if s.n and s.aspect in aspects and s.polarity == claim.polarity})
        return f"The {claim.polarity} share is {' or '.join(right)}." if 0 < len(right) < 4 else "Copy the right pct_ value, or leave it out."

    def review_word(self, line, start, end):
        """The word from the reviews, or None, that a line gives the percentage at start:end to: in the same part of the sentence, and not as the
        cause of the bad opinions."""
        line = own_words(line, lambda quote, cited: len(quote.split()) < 3 and not cited)
        return self.known_word(re.findall(r"\w+", re.split(r"[،,;؛]|[.!؟?]\s", line[:start])[-1]) + [""]
                               + re.findall(r"\w+", CAUSE_RE.split(line[end:])[0]))

    def known_word(self, words):
        """The first pair of neighbours or single word that the reviews talk about, or None. The name of a hotel does not count."""
        words = [w if plain_word(w) not in self.tools.name_words else "" for w in words]
        known = self.tools.review_words | {target for target, _ in self.complaints()}
        return next((w for w in [f"{a} {b}" for a, b in zip(words, words[1:]) if a and b] + words if w and plain_words(w) in known), None)

    def complaints(self):
        """-> [(target word, number of complaints)] from every top_complaints result."""
        return [(plain_words(c["target"]), c["count"]) for entry in self.tool_log for c in entry["result"].get("complaints", [])]

    def right_count(self, word, otherwise):
        """What to write about a word from the reviews: the number of its complaints, if a tool gave one."""
        known = [n for target, n in self.complaints() if target == plain_words(word)]
        return f"Write its number of complaints ({max(known)}), or delete the line." if known else f"{otherwise}, or delete the line."

    def wrong_shares(self, text):
        """-> [(start, end, value, problem)] for every percentage that is not what a tool said about this aspect and polarity, that has a wrong
        sample size, that stands under another aspect without a name, or that is given to something else than the opinions about an aspect: to
        guests, or to a word from the reviews, as in "المواقف: 94.7%"."""
        wrong = []
        for claim in self.claims(text, self.question) if self.tool_log else []:
            m, share, sizes = claim.match, f"{claim.value:g}%", sorted({s.n for s in claim.fits if s.n})
            line_start, of_an_aspect = text.rfind("\n", 0, m.start()) + 1, all(s.aspect for s in claim.fits)
            word = None if any(self.aspects_in(claim.line)) else self.review_word(claim.line, m.start() - line_start, m.end("sign") - line_start)
            aspects = " or ".join(sorted({s.aspect for s in claim.fits})) if of_an_aspect else ""
            if word and of_an_aspect:
                problem = ((f"{share} is the share of {aspects} as a whole. " if aspects else "") + f'No tool gives a share for "{word}". '
                           + self.right_count(word, "Write the name of the aspect next to the percentage"))
            elif not claim.fits:
                problem = f"{share} is not the share that a tool gave for this aspect and polarity. {self.right_shares(claim)}"
            elif claim.owners:
                of, its = (" or ".join(sorted(self.hotel_name(h) for h in hotels)) for hotels in ({s.hotel for s in claim.fits}, claim.owners))
                problem = f"{share} is the share of {of}, not of {its}. For {its}: {self.right_shares(claim)}"
            elif aspects and claim.meant and not claim.meant & {s.aspect for s in claim.fits}:
                problem = f"{share} is the share of {aspects}, but its line does not say so. Write the name of the aspect next to it, or delete the line."
            elif claim.n is not None and sizes and claim.n not in sizes:
                problem = f"(n={claim.n}) is not the sample size of {share}: write (n={' or '.join(map(str, sizes))})."
            elif of_an_aspect and PEOPLE_RE.match(text, m.end("sign")):
                problem = (f"{share} is a share of opinions, not of people: one guest can give several opinions. Write that {share} of the opinions "
                           "about this aspect are positive or negative.")
            else:
                continue
            wrong.append((m.start(), m.end(), claim.value, problem))
        return wrong

    def wrong_counts(self, text):
        """The same as wrong_shares for "87 complaints about the internet", when 87 is the number for the facilities as a whole."""
        wrong, whole = [], totals([entry["result"] for entry in self.tool_log])
        for m in COUNT_RE.finditer(text):
            number, start = int(m[1]), text.rfind("\n", 0, m.start()) + 1
            line, aspects = text[start:].split("\n")[0], " or ".join(sorted({aspect for aspect, n in whole if n == number}))
            if (aspects and number not in {n for _, n in self.complaints()} and not line.startswith("> ⚠️") and not any(self.aspects_in(line))
                    and (word := self.review_word(line, m.start() - start, m.end() - start))):
                wrong.append((m.start(), m.end(), number, f'{number} is the number for {aspects} as a whole, not for "{word}". '
                                                          + self.right_count(word, "Write the name of the aspect next to it")))
        return wrong

    def unranked(self, question):
        """True if a question asks for the biggest problem of one hotel, but nobody asked priority_score: then the language model guesses."""
        results = [entry["result"] for entry in self.tool_log]
        one_hotel, ranked = len({r["hotel"] for r in results if "hotel" in r}) == 1, any("ranking" in r for r in results)
        return bool(one_hotel and not ranked and RANKING_RE.search(question) and not self.aspects_in(question)[0]
                    and not self.known_word(re.findall(r"\w+", question)))

    def unsupported(self, text):
        """What remove_unverified has to cut out."""
        return self.altered_quotes(text) + self.wrong_shares(text) + self.wrong_counts(text)

    def check_numbers_and_citations(self, draft, question):
        self.question = question
        self.drafts.append(draft)
        text = plain_citations(draft)
        problems, numbers, ids = super().check_numbers_and_citations(self.aspect_codes(text), question)
        # The shared rule only knows which numbers the tools wrote: 2.6% neutral (3 of 116) and 71% for 70.5% are right as well, and for a wrong
        # percentage wrong_shares says more.
        right, wrong = {claim.value for claim in self.claims(draft, question) if claim.fits}, self.wrong_shares(draft)
        numbers = [x for x in numbers if x not in right]
        problems = [p for p in problems if not any(p.startswith(f"The number {x:g} ") for x in right.union(value for *_, value, _ in wrong))]
        # The ranking says what to fix first. The answer to a question about one aspect, such as whose prices are better, names that aspect.
        asked = self.aspects_in(question)[0]
        problems = [p for p in problems if not any(p.startswith(f"The summary names {aspect} first") for aspect in asked)]
        if ids and (self.lang == "en" or len(self.drafts) > 1):      # in Arabic the first rejection mostly makes it look for real reviews
            problems.append("Delete these citations and their quotes, keep the rest of the answer, and do not mention "
                            + ("reviews, tools or this correction." if self.lang == "en" else "this correction."))
        for *_, quote, cited in self.altered_quotes(draft):
            known = [i for i in cited if i in self.tools.seen_review_ids]
            if cited and not known:
                continue            # already rejected as an invented citation
            problem = f'The quote "{quote.strip()[:200]}" is not an exact copy of ' + (
                "the cited review " + " ".join(f"[R:{i}]" for i in known) if known else "any returned review") + "."
            if known:
                source = process.extractOne(quote, self.review_texts(known), scorer=fuzz.partial_ratio)[0]
                problem += f" The review says: {rt.wrap_review(source[:400])}"
            problems.append(problem + " Copy the words exactly, or remove the quote with its citation. Do not mention this correction.")
        if not draft.strip():
            problems.append("The draft is empty. Write the complete answer.")
        if self.unranked(question):
            problems.append("The question asks for the biggest problem, but no tool ranked the aspects. Call priority_score for this hotel, and name "
                            "its rank-1 aspect first. Do not mention this correction.")
        problems += [f"{problem} Do not mention this correction." for *_, problem in wrong + self.wrong_counts(draft)]
        return problems, numbers, ids

    def llm_check(self, draft, question):
        """Two rules more than the shared check. It counts a rejection as a pass when its text was cut off; here it stays a rejection. And what to
        fix first is the ranking of priority_score, which code has already compared with the summary: when the language model objects because an
        aspect with fewer complaints has a higher negative share, that objection is dropped."""
        problems, status = super().llm_check(draft, question)
        if status.startswith("verifier output not parseable") and (cut := CUT_VERDICT_RE.search(self.llm.reply)):
            problems = re.split(r'"\s*,\s*"', cut[1].strip(' ,"]}\n') or "The draft was rejected without a reason.")
            status = "unsupported"
        first = rt.first_aspect(rt.summary_line(self.aspect_codes(draft)))
        if first and any(entry["tool"] == "priority_score" for entry in self.tool_log):
            kept = [p for p in problems if not (FIRST_RE.search(p) or RANKING_RE.search(p) and self.aspects_in(p)[0] - {first})]
            status = status if kept == problems else "unsupported" if kept else "supported: the ranking was checked by code"
            problems = kept
        if problems and self.names_better_prices(rt.summary_line(draft)):
            problems, status = [], "supported: the comparison was checked by code"
        return problems, status

    def names_better_prices(self, summary):
        """True if a summary plainly prefers the hotel that compare_hotels names for its prices: "X is better", with X before the others."""
        winner, hotels = next(((e["result"]["guests_like_the_prices_more_at"], {r["hotel"] for r in e["result"]["rows"]}) for e in reversed(self.tool_log)
                               if "guests_like_the_prices_more_at" in e["result"]), ("", set()))
        places = {h: min((i for name in (h, HOTEL_EN.get(h, h)) if (i := summary.find(name)) >= 0), default=len(summary)) for h in hotels}
        return (winner in places and places[winner] < min((places[h] for h in hotels - {winner}), default=0)
                and bool(BETTER_RE.search(summary)) and not WORSE_RE.search(summary))

    def strip_unsupported(self, draft, bad_numbers, bad_ids):
        answer, removed = remove_unverified(draft, self.tools.seen_review_ids, self.unsupported, bad_numbers)
        return answer + (f"\n\n> {REMOVED_NOTE[self.lang].format(n=removed)}" if removed else "")

    def exact_quotes(self, draft):
        """A quote with the same letters as its review, but other spaces, capital letters or spelling variants ("لا يوجد" for "لايوجد"), gets
        the exact text of the review."""
        for start, end, quote, ids in reversed(quotes_in(draft)):
            texts, (wanted, _) = self.review_texts(ids or self.tools.seen_review_ids), letters(quote)
            if wanted and (ids or len(quote.split()) > 2) and not is_verbatim(quote, texts):
                for text in texts:
                    plain, places = letters(text)
                    if (i := plain.find(wanted)) >= 0:
                        source = text[places[i]:places[i + len(wanted) - 1] + 1]
                        draft = draft[:start] + draft[start:end].replace(quote, source, 1) + draft[end:]
                        break
        return draft

    def corrected(self, draft):
        """Habits of the language model that code can correct with what the tools returned: repeated lines; [7] for the returned review [R:7], or
        [R:unavailable] for none; quotes that are almost exact; "16.9% negative (n=39)" with the number of complaints as n -> "16.9% negative (39
        of 231)"; "16.9% of reviews" -> "16.9% of opinions". The rest is left for the Verifier."""
        draft = re.sub(r"[ \t]*\[R\s*:[^\d\]\n]*\]", "", without_repeats(plain_citations(draft) if self.lang == "en" else draft))
        draft = self.exact_quotes(re.sub(r"\[(\d+)\]", lambda m: f"[R:{m[1]}]" if int(m[1]) in self.tools.seen_review_ids else m[0], draft))
        for claim in reversed(self.claims(draft)):
            m, n, sizes = claim.match, claim.n, {s.n for s in claim.fits if s.n}
            digits = None if m["share"].isdigit() else 1
            totals = [size for size in sizes if claim.value == round(100 * n / size, digits)] if n is not None and n not in sizes else []
            if len(totals) == 1:
                draft = f"{draft[:m.start('size')]}{n} {'of' if self.lang == 'en' else 'من'} {totals[0]}{draft[m.end('size'):]}"
            if sizes and (reviews := REVIEWS_RE.match(draft, m.end("sign"))):
                draft = f"{draft[:reviews.start(1)]}{'opinions' if self.lang == 'en' else 'الآراء'}{draft[reviews.end(1):]}"
        return draft

    def analyst(self, messages, trace):
        draft = super().analyst(messages, trace)
        if not draft.strip():      # it asked for one more tool when no calls were left
            messages.append({"role": "user", "content": "This is not an answer. Do not call a tool: write the complete answer now, with the evidence "
                                                        "you already have."})
            draft = super().analyst(messages, trace)
        draft = messages[-1]["content"] = self.corrected(draft)
        return draft

    def best_rejected(self, question, attempts):
        """When every draft was rejected: the first one that passes the deterministic rules once its bad sentences are
        removed. Rewriting often damages a draft whose only fault was one quote. If there is none, the last one with a warning."""
        candidates = []
        for i, (draft, attempt) in enumerate(zip(list(self.drafts), attempts)):
            _, numbers, _ = self.check_numbers_and_citations(draft, question)
            text = remove_unverified(draft, self.tools.seen_review_ids, self.unsupported, numbers)[0]
            if text and not self.check_numbers_and_citations(text, question)[0]:
                no_summary = not re.search("الخلاصة|summary", text, re.I)
                candidates.append((no_summary, bool(attempt["llm"]), i, self.strip_unsupported(draft, numbers, [])))
        if candidates:
            return min(candidates)[3]
        _, numbers, _ = self.check_numbers_and_citations(draft, question)
        return f"{self.strip_unsupported(draft, numbers, [])}\n\n> {REJECTED_NOTE[self.lang]}"

    def run(self, question, mode="full", on_step=None):
        self.question, self.drafts = question, []
        self.lang = self.question_language(question)
        self.planner_prompt, self.analyst_prompt = self.prompts[self.lang]
        if PRICE_RE.search(question):
            self.planner_prompt = self.planner_prompt.replace(PLANNER_DATA, PLANNER_DATA + PLANNER_PRICE)
        self.tools.all_travellers = not TRAVELLER_RE.search(question)
        result = super().run(question, mode, on_step)
        attempts = (result["verification"] or {}).get("attempts", [])
        if attempts and attempts[-1]["deterministic"]:
            result["answer"] = self.best_rejected(question, attempts)
        if self.lang == "en":
            result["answer"] = replace_all(result["answer"], ANSWER_EN)
        elif result["status"] != "answered":
            head, _, reason = result["answer"].partition("لا يمكن الإجابة:")
            if len(re.findall("[A-Za-z]", reason)) > len(re.findall("[\u0621-\u064A]", reason)):      # it may contain a word such as "ريال"
                arabic = self.llm.chat([{"role": "user", "content": "Translate this sentence to Arabic. Reply with the "
                                         f"translation only.\n\n{reason.strip()}"}], max_new_tokens=150)
                if has_arabic(arabic):
                    result["answer"] = f"{head}لا يمكن الإجابة: {arabic.strip()}"
        result["answer"] = self.strip_unsupported(result["answer"], [], [])
        cited = {i for m in REFERENCE_RE.finditer(result["answer"]) for i in review_ids(m.group())}
        return {**result, "language": self.lang, "cited_ids": sorted(cited)}


def check_saved(run, tools, agent_class=BilingualAgent):
    """The answer of a saved run after the same final check; the saved file itself is not changed."""
    tools = copy.copy(tools)
    tools.seen_review_ids = set(run["retrieved_ids"])
    checker = agent_class(None, tools)
    checker.question, checker.lang = run["question"], checker.question_language(run["question"])
    checker.tool_log = [{"tool": s["tool"], "args": s["args"], "result": s["result"]} for s in run["trace"]["steps"] if s["tool"]]
    return checker.strip_unsupported(run["answer"], [], [])
