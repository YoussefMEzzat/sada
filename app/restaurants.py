"""The English demo: the same dashboard and agents over English reviews of 20 restaurants (demo_en/, tools/build_english_demo.py).

runtime.py says "hotel" in its prompts, tool names and arguments. Nothing changes there, nor in the tools and the Verifier's rules
(agent.py): they keep working with hotel words. Only what the language model reads and what the page shows is translated to restaurant words.
"""
import collections
import json
import re
import sqlite3

import numpy as np
import pandas as pd

import agent as ag
import english
import runtime as rt
import upload as up
from i18n import POLARITY, tr
from language import sentences_to_analyse
from rapidfuzz import fuzz

FOLDER = rt.ROOT / "demo_en"
EXAMPLE_REVIEW = 445      # its number in the database: a complaint, praise and three aspects in a few words
# What our English models can find in a restaurant review, as the language model and the page call it.
VISIBLE = {"HOTEL": "RESTAURANT", "FACILITIES": "AMBIENCE", "Hotel": "Restaurant", "hotel": "restaurant"}
CODES = {"RESTAURANT": "HOTEL", "AMBIENCE": "FACILITIES"}
ASPECTS = ["HOTEL", "FACILITIES", "SERVICE", "LOCATION", "FOOD_DRINKS", "PRICE"]
WORDS_RE = re.compile(r"<review>.*?(?:</review>|$)|FACILITIES|HOTEL|Hotel|hotel", re.M)     # review text is never touched
AMBIENCE_RE = re.compile(r"\bambi[ea]nce\b|\batmosphere\b|الأجواء", re.I)
OVERALL_RE = re.compile(r"\brestaurant\b|\bplace\b|\boverall\b|\bgeneral\b|المطعم|المكان|عموم", re.I)
OVERALL = {"HOTEL", "FACILITIES", "LOCATION"}      # what "the place" can mean
PRICE_NOTE, PRICE_NOTE_AR = "Complaints about prices are the least reliable.", "الشكاوى من الأسعار هي الأقل دقة."      # docs/ENGLISH_DEMO.md
ALL_ASPECTS = ", ".join(rt.ASPECTS)
FACTS = [("2016 Booking.com reviews", "English Zomato reviews"), ("Booking.com reviews (2016, no dates)", "English Zomato reviews (no dates)"),
         ("fine-tuned Arabic models", "fine-tuned English models"), (ALL_ASPECTS, ", ".join(ASPECTS)),
         ("NO room prices in money", "NO menu prices in money, NO information about who wrote a review (family, couple, solo)"),
         ("(Arabic or partial)", "(full or partial)"), ("المكيف", "waiter"),
         ("(n = number of opinions)", "(n = number of all opinions about the aspect, the field n, never the number of negative ones)"),
         ("and do not shorten, join or translate.", "and do not shorten, join or translate: the reviews are in English, so a quote stays in English "
                                                    "in an Arabic answer too."),
         (" Only quotes from reviews and hotel names may stay in Arabic:", ""),
         ("Do not call priority_score for any other question.", "Do not call priority_score for any other question. If the question is about a topic "
          "that is not in the list of aspects, such as waiting time, call search_reviews with that topic."),
         ("Use the traveller_type filter only when the question names a traveller type (family, couple, solo). ", "")]
RULES_AR = ag.PROMPT_EN[:5]      # the clearer rules of the English prompt about quotes, citations and tools, for Arabic questions too


def available():
    return (FOLDER / "absa.sqlite").exists() and (FOLDER / "e5_embeddings.npy").exists()


def example_review():
    con = sqlite3.connect(f"file:{FOLDER / 'absa.sqlite'}?mode=ro", uri=True)
    text = con.execute("SELECT body FROM reviews WHERE review_id = ?", (EXAMPLE_REVIEW,)).fetchone()[0]
    con.close()
    return text


def visible(text):
    """Hotel words -> restaurant words, everywhere except in the text of a review."""
    return WORDS_RE.sub(lambda m: VISIBLE.get(m.group(), m.group()), text)


def tool_schemas():
    schemas = json.loads(visible(ag.replace_all(json.dumps(rt.TOOL_SCHEMAS, ensure_ascii=False), FACTS)))
    for schema in schemas:
        properties = schema["function"]["parameters"]["properties"]
        properties.pop("traveller_type", None)
        if "aspect" in properties:
            properties["aspect"]["enum"] = [visible(a) for a in ASPECTS]
    return schemas


def hotel_call(match):
    """A tool call as the language model wrote it -> the names that rt.AgentTools knows. Free text such as a query stays."""
    try:
        call = json.loads(match.group(1))
        arguments = {k.replace("restaurant", "hotel"): CODES.get(v, v) if k == "aspect" and isinstance(v, str) else v
                     for k, v in (call.get("arguments") or {}).items()}
    except (json.JSONDecodeError, AttributeError):
        return match.group()        # the agent reports the broken call to the language model
    call = {"name": str(call.get("name")).replace("restaurant", "hotel"), "arguments": arguments}
    return f"<tool_call>{json.dumps(call, ensure_ascii=False)}</tool_call>"


class RestaurantLLM(ag.AgentLLM):
    """The language model with a translator at its door. The manager's own question is passed on as it is."""

    def __init__(self, llm):
        super().__init__(llm)
        self.question, self.schemas = None, tool_schemas()
        self.note = "", ""      # the accuracy note of the tools and what the language model reads instead
        self.ready = lambda: None      # -> the answer, if code has already written it

    def message(self, message):
        if message["role"] == "user" and self.question and message["content"].startswith(self.question):
            return message
        message = super().message(message)
        content = message["content"]
        message = {**message, "content": visible(content.replace(*self.note) if self.note[0] else content)}
        if message.get("tool_calls"):
            message["tool_calls"] = json.loads(visible(json.dumps(message["tool_calls"], ensure_ascii=False)))
        return message

    def chat(self, messages, tools=None, max_new_tokens=700):
        if tools and (answer := self.ready()):
            return answer
        return rt.TOOL_CALL_RE.sub(hotel_call, super().chat(messages, self.schemas if tools else None, max_new_tokens))


class EnglishRetriever(rt.HybridRetriever):
    """The same search with the encoder that the app already loaded. The word search ignores capital letters."""

    def __init__(self, encoder):
        con = sqlite3.connect(f"file:{FOLDER / 'absa.sqlite'}?mode=ro", uri=True)
        self.sents = pd.read_sql("SELECT sentence_id, review_id, hotel_id, text FROM sentences ORDER BY rowid", con)
        self.labels = pd.read_sql("SELECT sentence_id, aspect, polarity FROM aspect_opinions", con)
        con.close()
        self.encoder, self.emb = encoder, np.load(FOLDER / "e5_embeddings.npy")
        assert len(self.emb) == len(self.sents), "demo_en/e5_embeddings.npy does not match demo_en/absa.sqlite"
        self.bm25 = rt.BM25Okapi([rt.bm25_tokens(t.lower()) for t in self.sents.text])

    def search(self, query, **filters):
        return super().search(query.lower(), **filters)


class RestaurantTools(ag.BilingualTools):
    def __init__(self, pipeline, encoder):
        scores = {"e2e": {"9": {"f1": round(english.RESULTS["end_to_end"]["9"]["f1"], 3)}},
                  "final": {"taskB": {"accuracy": round(english.RESULTS["B"]["accuracy"], 3)}}}
        super().__init__(FOLDER / "absa.sqlite", EnglishRetriever(encoder), pipeline, rt.OUT_DIR / "reports",
                         f"{rt.make_model_note(scores)} {PRICE_NOTE}")
        self.note_ar = (f"التصنيف من توقعات موديلاتنا، مش تصنيف بشري. القياس على اختبار SemEval: F1 = {scores['e2e']['9']['f1']} (الجانب + الاتجاه)، "
                        f"ودقة الاتجاه لوحده = {scores['final']['taskB']['accuracy']}. {PRICE_NOTE_AR}")

    def _stats(self, hotel_id, traveller_type=None):
        """With the two other shares: the language model likes to write them and invented the missing ones."""
        stats = super()._stats(hotel_id, traveller_type)
        for polarity in ("mixed", "neutral"):
            stats.insert(stats.columns.get_loc("pct_negative") + 1, f"pct_{polarity}", (100 * stats[polarity] / stats.n).round(1))
        return stats

    def aspect_summary(self, hotel, traveller_type=None):
        if traveller_type:
            raise rt.ToolError("The reviews do not say who wrote them.")
        return {k: v for k, v in super().aspect_summary(hotel).items() if k != "traveller_type"}

    def priority_score(self, hotel):
        """The shared formula can put an aspect first although another one has more complaints and a higher share of them: food (42 of 140) scored
        0.02 more than service (44 of 72) at one restaurant. Here such an aspect gets at least the same score and comes first."""
        result = super().priority_score(hotel)
        ranked = [r for r in result["ranking"] if r["actionable"]]
        ranked = [{**r, "priority": max([r["priority"], *(other["priority"] for other in ranked if is_worse(r, other))])} for r in ranked]
        ranked.sort(key=lambda r: (-r["priority"], -r["pct_negative"], -r["negative"]))
        ranked = [{**r, "rank": i} for i, r in enumerate(ranked, 1)]
        return {**result, "formula": result["formula"] + ", and never less than for an aspect with fewer complaints and a lower share of them",
                "ranking": ranked + [{**r, "rank": "-"} for r in result["ranking"] if not r["actionable"]]}     # else the language model invents a rank

    def analyze_text(self, text):
        """The parent splits Arabic text only and would send an English review as one long sentence. The confidence of the models is left out,
        because the language model wrote it as a share of opinions."""
        if not english.available():
            raise rt.ToolError("The English models are not installed on this machine.")
        if len(text) > 3000:
            raise rt.ToolError("Text too long (max 3000 characters).")
        keys = ["aspect", "category", "polarity", "targets"]
        return {"sentences": [{"sentence": r["sentence"], "opinions": [{k: o[k] for k in keys} for o in r["opinions"]]}
                              for r in self.pipeline.analyze(sentences_to_analyse(text, True) or [text])]}


def is_worse(a, b):
    """Has aspect a more complaints or a higher share of them than aspect b, and not less of the other?"""
    a, b = (a["negative"], a["pct_negative"]), (b["negative"], b["pct_negative"])
    return a != b and a[0] >= b[0] and a[1] >= b[1]


class RestaurantAgent(ag.BilingualAgent):
    llm_class = RestaurantLLM
    loose = [(OVERALL_RE, OVERALL)]

    def __init__(self, llm, tools, **kwargs):
        super().__init__(llm, tools, **kwargs)
        rules = {"ar": [*RULES_AR, *FACTS], "en": FACTS}
        self.prompts = {lang: tuple(ag.replace_all(p, rules[lang]) for p in prompts) for lang, prompts in self.prompts.items()}
        self.llm.ready, self.pasted = self.pasted_review, ""

    def aspect_codes(self, text):
        return super().aspect_codes(AMBIENCE_RE.sub("FACILITIES", text).replace("RESTAURANT", "HOTEL"))

    def aspects_in(self, line):
        return super().aspects_in(line.replace(PRICE_NOTE, "").replace(PRICE_NOTE_AR, ""))

    def pasted_review(self):
        """The answer about a review that the manager pasted into the question. Our models have analysed it, so code writes the answer: the language
        model made shares out of the confidence of the models, or went on to other restaurants. The words around the review give the language."""
        used = [e for e in self.tool_log if e["tool"] == "analyze_text" and "sentences" in e["result"]
                and fuzz.partial_ratio(str(e["args"]["text"]), self.question) > 90]
        if not used:
            return None
        around = ag.replace_all(self.question, [(e["args"]["text"], " ") for e in used])
        if re.search(r"[^\W\d_]", around):
            self.lang = self.question_language(around)
        english_answer, lines, summary = self.lang == "en", [], collections.defaultdict(list)
        for sentence in (s for e in used for s in e["result"]["sentences"]):
            found = collections.defaultdict(list)      # one aspect can have several categories
            for o in sentence["opinions"]:
                found[tr(up.BUSINESSES["restaurant"].label(o["aspect"]), self.lang), o["polarity"]] += o["targets"]
            lines.append(f"- {sentence['sentence']}")
            for (aspect, polarity), targets in found.items():
                words = ", ".join(dict.fromkeys(targets))
                lines.append(f"  - {aspect}: {tr(POLARITY[polarity], self.lang).lower()}{f' ({words})' if words else ''}")
                summary[polarity] += [aspect] * (aspect not in summary[polarity])
        parts = [f"{tr(POLARITY[p], self.lang).lower()} {'about' if english_answer else 'عن'} {(', ' if english_answer else '، ').join(summary[p])}"
                 for p in POLARITY if summary[p]]
        if english_answer:
            text = f"This review is {'; '.join(parts)}." if parts else "Our models found no opinion in this review."
        else:
            text = f"الريفيو ده {'، و'.join(parts)}." if parts else "موديلاتنا مالقتش أي رأي في الريفيو ده."
        head, note = ("**Summary:**", self.tools.model_note) if english_answer else ("**الخلاصة:**", self.tools.note_ar)
        self.pasted = "\n".join([f"{head} {text}", "", *lines, "", note])
        return self.pasted

    def corrected(self, draft):
        if self.pasted:
            self.pasted = draft
            return draft
        return super().corrected(draft)

    def check_numbers_and_citations(self, draft, question):
        if self.pasted and draft == self.pasted:      # written by code from the output of our models
            return [], [], []
        return super().check_numbers_and_citations(draft, question)

    def llm_check(self, draft, question):
        if self.pasted and draft == self.pasted:
            return [], "supported: written by code from the output of our models"
        return super().llm_check(draft, question)

    def run(self, question, mode="full", on_step=None):
        self.llm.question, self.pasted = question, ""
        self.llm.note = (self.tools.model_note, self.tools.note_ar) if self.question_language(question) == "ar" else ("", "")
        return super().run(question, mode, on_step)


def render_trace(trace, lang="en"):
    question, _, steps = ag.render_trace(trace, lang).partition("\n")
    return f"{question}\n{visible(steps)}"
