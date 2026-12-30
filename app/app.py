"""Sada - customer review intelligence (Gradio). English interface with an EN / Arabic switch (app/i18n.py).

Tabs: (1) analyse a review with our three fine-tuned models, (2) dashboard of the demo data, (3) ask the agents,
(4) upload your own reviews (CSV / XLSX) and get a dashboard + CSV.
All model / retrieval / agent code comes from app/runtime.py, which is exported from the notebook.

Run:   python app/app.py            (local)
       python app/app.py --share    (Kaggle / Colab: public gradio link)
       python app/app.py --no-llm   (tabs 1, 2 and 4, plus the saved agent runs)
"""
import argparse
import atexit
import base64
import html
import json
import os
import queue
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import agent  # noqa: E402
import cafe  # noqa: E402
import english  # noqa: E402
import i18n  # noqa: E402
import restaurants  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402
from i18n import ASPECT, POLARITY, Bi, bi, both, t, tr  # noqa: E402
from language import has_arabic, sentences_to_analyse, sentences_without_arabic  # noqa: E402

ONLINE = bool(os.environ.get("SADA_ONLINE"))      # the public demo (tools/modal_demo.py): a small machine without a GPU
parser = argparse.ArgumentParser()
parser.add_argument("--share", action="store_true", help="create a public gradio link (Kaggle/Colab)")
parser.add_argument("--no-llm", action="store_true", default=ONLINE,
                    help="do not load the LLM: the agent tab shows saved runs only (default in the online demo)")
parser.add_argument("--port", type=int, default=7860)
parser.add_argument("--max-upload-rows", type=int, default=50 if ONLINE else 0,
                    help="most reviews analysed per uploaded file; 0 = no limit (default: 50 in the online demo)")
args, _ = parser.parse_known_args()

DB_PATH = rt.OUT_DIR / "absa.sqlite"
METRICS = json.loads((rt.OUT_DIR / "metrics.json").read_text(encoding="utf-8"))
print("Loading our fine-tuned models ...")
PIPE = rt.ABSAPipeline(rt.MODELS_DIR)
ENGLISH, CAFE = english.available(), cafe.available()
ENGLISH_MODELS, CAFE_MODELS = english.OnDemand(english.EnglishPipeline), english.OnDemand(lambda: cafe.CafePipeline(PIPE))
ROUTER = english.Router(lambda: PIPE, ENGLISH_MODELS)      # the hotel data and its agents keep using the Arabic PIPE
CAFE_ROUTER = english.Router(CAFE_MODELS, ENGLISH_MODELS)
MODEL_NOTE = rt.make_model_note(METRICS)
HOTELS = DB_PATH.exists()      # the Arabic hotel reviews (HARD) are not in the public repository
if HOTELS:
    RETRIEVER = rt.HybridRetriever(DB_PATH, rt.OUT_DIR / "index")
    ENCODER = RETRIEVER.encoder
else:
    from sentence_transformers import SentenceTransformer
    ENCODER = SentenceTransformer(rt.E5_NAME, device=str(rt.DEVICE))
LLM, AGENTS = None, {}
AGENT_LOCK = threading.Lock()   # one agent run at a time on a small GPU
POL_COLOR = {"positive": "#2e7d32", "negative": "#c62828", "neutral": "#616161", "mixed": "#ef6c00"}


def get_agent(data):
    global LLM
    if LLM is None:
        LLM = rt.LocalLLM(rt.LLM_ID)
    if data not in AGENTS:
        AGENTS[data] = DEMOS[data].agent_class(LLM, DEMOS[data].tools)
    return AGENTS[data]


def router(business):
    return CAFE_ROUTER if business == "cafe" else ROUTER


# ---------------- tab 1: analyse a review ----------------
def highlight(sentence, opinions):
    """Wrap every extracted target span in a coloured <mark>."""
    spans = sorted({(a, b, o["polarity"]) for o in opinions for a, b in o["spans"]})
    out, pos = [], 0
    for a, b, pol in spans:
        if a < pos:
            continue
        out.append(html.escape(sentence[pos:a]))
        out.append(f'<mark style="background:{POL_COLOR[pol]}33;border-bottom:3px solid {POL_COLOR[pol]}">'
                   f'{html.escape(sentence[a:b])}</mark>')
        pos = b
    out.append(html.escape(sentence[pos:]))
    return "".join(out)


def analyze(text, business, lang):
    """-> state (a message, or the model output), html, table"""
    if not text or not text.strip():
        state = bi("write_review")
    else:
        use_english = ENGLISH and up.BUSINESSES[business].english
        sentences = sentences_to_analyse(text, use_english)
        foreign = [l for _, l in sentences_without_arabic(text) if not (use_english and l == "english")]
        # Text the models were not trained for would get a confident but meaningless answer.
        if foreign and not sentences:
            state = bi("not_arabic" if not ENGLISH else "english_other_business" if "english" in foreign else "franco_only")
        else:
            results = router(business).analyze(sentences or [text])
            hidden = up.BUSINESSES[business].hidden
            results = [{**r, "opinions": [o for o in r["opinions"] if o["aspect"] not in hidden]} for r in results]
            state = {"results": results, "skipped": len(foreign), "business": business}
    return state, *render_review(state, lang)


def render_review(state, lang):
    if state is None:
        return "", pd.DataFrame()
    if isinstance(state, str):
        return f"<p>{html.escape(tr(state, lang))}</p>", pd.DataFrame()
    blocks, rows, label = [], [], up.BUSINESSES[state["business"]].label
    for r in state["results"]:
        blocks.append(f'<p dir="auto" style="font-size:1.15em;line-height:2">{highlight(r["sentence"], r["opinions"])}</p>')
        for o in r["opinions"]:
            rows.append({t("sentence", lang): r["sentence"][:60], t("aspect", lang): tr(label(o["aspect"]), lang),
                         t("category", lang): o["category"], t("polarity", lang): tr(POLARITY[o["polarity"]], lang),
                         t("confidence", lang): o["confidence"],
                         t("words", lang): t("comma", lang).join(o["targets"]) or t("implicit", lang)})
    legend = " ".join(f'<span style="color:{c}">■ {tr(POLARITY[p], lang)}</span>'
                      for p, c in POL_COLOR.items() if p != "mixed")
    note = f'<p>{t("some_skipped", lang, n=state["skipped"])}</p>' if state["skipped"] else ""
    return f'{"".join(blocks)}<p>{legend}</p>{note}', pd.DataFrame(rows)


# ---------------- tab 2: dashboard of the demo data ----------------
def aspect_chart(name, summary, lang, label=ASPECT.get):
    df = pd.DataFrame(summary["aspects"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{tr(label(a), lang)} (n={n})" for a, n in zip(df.aspect, df.n)]
    ax.barh(labels, df.pct_positive, color="#2e7d32", label=t("pct_positive", lang))
    ax.barh(labels, -df.pct_negative, color="#c62828", label=t("pct_negative", lang))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-100, 100)
    ax.set_title(t("chart_title", lang, name=name, n=summary["n_reviews"]))
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.close(fig)    # Gradio keeps the figure; pyplot must not collect one per click
    return fig


def priority_frame(ranking, lang, label=ASPECT.get):
    return pd.DataFrame([{t("priority", lang): r.get("rank", "-"), t("aspect", lang): tr(label(r["aspect"]), lang),
                          "n": r["n"], t("pct_negative", lang): r["pct_negative"],
                          t("priority_score", lang): r["priority"],
                          t("small_sample", lang): t("yes", lang) if r["small_sample"] else ""} for r in ranking])


def fix_first(aspect_label, quotes, lang):
    return f"**{t('fix_first', lang, aspect=aspect_label)}**\n\n{t('examples', lang)}\n\n" + "\n".join(quotes)


E2E, TASK_B = METRICS["e2e"]["9"], METRICS["final"]["taskB"]
ACCURACY = bi("accuracy", f1=f"{E2E['f1']:.3f}", acc=f"{TASK_B['accuracy']:.3f}")


ACCURACY_ENGLISH = bi("accuracy_english", f1=f"{english.RESULTS['end_to_end']['9']['f1']:.3f}",
                      acc=f"{english.RESULTS['B']['accuracy']:.3f}",
                      neutral=f"{english.RESULTS['B']['per_class_f1']['neutral']:.2f}")
CAFE_SCORES = cafe.RESULTS["café models"]
ACCURACY_CAFE = bi("accuracy_cafe", n=f"{cafe.RESULTS['reviews']:,}", right=f"{CAFE_SCORES['aspect_and_polarity_right']:.1%}",
                   before=f"{cafe.RESULTS['hotel models']['aspect_and_polarity_right']:.1%}",
                   complaints=next(f"{v:.1%}" for k, v in CAFE_SCORES["aspect_and_polarity_right_by_label"].items() if k.startswith("negative")))


@dataclass(frozen=True)
class Demo:
    """One set of demo reviews, for the dashboard and for the agents."""
    language: str              # of the reviews
    tools: rt.AgentTools
    label: Callable            # aspect -> its name for this kind of business
    accuracy: Bi
    agent_class: type
    render_trace: Callable
    runs: dict                 # saved agent runs
    source: Bi = Bi("", "")

    @property
    def names(self):
        return self.tools.hotels.sort_values("avg_rating").name.tolist()


def saved_runs(folder):
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("demo_*.json"))}


DEMOS = {}
if HOTELS:
    TOOLS = agent.BilingualTools(DB_PATH, RETRIEVER, PIPE, rt.OUT_DIR / "reports", MODEL_NOTE)
    DEMOS["hotels"] = Demo("ar", TOOLS, ASPECT.get, ACCURACY, agent.BilingualAgent, agent.render_trace, saved_runs(rt.OUT_DIR / "traces"))
if restaurants.available():
    RESTAURANT_TOOLS = restaurants.RestaurantTools(ROUTER, ENCODER)
    DEMOS = {"restaurants": Demo("en", RESTAURANT_TOOLS, up.BUSINESSES["restaurant"].label, ACCURACY_ENGLISH, restaurants.RestaurantAgent,
                                 restaurants.render_trace, saved_runs(restaurants.FOLDER / "traces"),
                                 bi("demo_source", n=len(RESTAURANT_TOOLS.hotels))), **DEMOS}
DEFAULT_DATA = {"en": next(iter(DEMOS)), "ar": "hotels" if HOTELS else next(iter(DEMOS))}      # page language -> the data it starts with
PROBLEM = {"ar": "مشكلة {}", "en": "problem with {}"}          # search words in the language of the reviews


def data_choices(lang):
    return [(t(f"demo_{data}", lang, n=len(d.names)), data) for data, d in DEMOS.items()]


def dashboard_controls(data, lang, keep=False):
    """-> updates of the business list and of the source line. keep: the chosen business stays"""
    names = DEMOS[data].names
    picked = {} if keep else {"choices": names, "value": names[0]}
    return gr.update(label=t(f"business_{data}", lang, n=len(names)), **picked), tr(DEMOS[data].source, lang)


def dashboard(data, hotel, lang):
    """-> shown data and hotel (state), chart, priority table, complaints table, notes"""
    tools, label = DEMOS[data].tools, DEMOS[data].label
    summary = tools.aspect_summary(hotel)
    prio = tools.priority_score(hotel)["ranking"]
    top_aspect = prio[0]["aspect"]
    complaints = tools.top_complaints(hotel, top_aspect)
    comp_df = pd.DataFrame([{t("complaint", lang): c["target"], t("count", lang): c["count"],
                             t("review_id", lang): c["example_review_id"]} for c in complaints["complaints"]])
    problem = PROBLEM[DEMOS[data].language].format(tr(label(top_aspect), DEMOS[data].language))
    examples = tools.search_reviews(problem, hotel=hotel, aspect=top_aspect, polarity="negative", k=5)["results"]
    quotes = [f"- [R:{e['review_id']}] {html.escape(up.plain(e['text']))}" for e in examples]
    note = f"{fix_first(label(top_aspect), quotes, lang)}\n\n{tr(DEMOS[data].accuracy, lang)}"
    return (data, hotel), aspect_chart(hotel, summary, lang, label), priority_frame(prio, lang, label), comp_df, note


# ---------------- tab 3: ask the agents ----------------
def show_quotes(answer):
    """Gradio Markdown drops unknown HTML tags with their text, so show <review>x</review> as «x»."""
    return answer.replace("<review>", "«").replace("</review>", "»")


EXAMPLE_QUESTIONS = {t(f"question_{data}", lang) for data in DEMOS for lang in DEFAULT_DATA}


def agent_controls(data, lang, question, keep=False):
    """-> question, updates of the saved runs and of the source line. A question that the visitor wrote stays."""
    if question in EXAMPLE_QUESTIONS and not keep:
        question = t(f"question_{data}", lang)
    choices = [(t("saved_name", lang, i=i, question=run["question"]), name) for i, (name, run) in enumerate(DEMOS[data].runs.items(), 1)]
    runs = gr.update(label=t("saved_pick", lang), choices=choices, **({} if keep else {"value": None}))
    return question, runs, tr(DEMOS[data].source, lang)


def ask(question, data, lang):
    """-> state, answer, trace"""
    def message(text):
        return text, tr(text, lang), ""

    if not question or not question.strip():
        yield message(bi("write_question"))
        return
    if args.no_llm:
        yield message(bi("no_llm"))
        return
    updates = queue.Queue()

    def worker():
        with AGENT_LOCK:
            try:
                for models in (CAFE_MODELS, ENGLISH_MODELS):     # the agent's model needs their GPU memory
                    models.free()
                res = get_agent(data).run(question, mode="full", on_step=updates.put)
                updates.put(("done", res))
            except Exception as e:   # shown to the user, never swallowed
                updates.put(("error", repr(e)))

    threading.Thread(target=worker, daemon=True).start()
    working = bi("agents_working")
    yield message(working)
    while True:
        item = updates.get()
        if isinstance(item, tuple) and item[0] == "done":
            yield None, show_quotes(item[1]["answer"]), DEMOS[data].render_trace(item[1]["trace"], lang)
            return
        if isinstance(item, tuple) and item[0] == "error":
            yield message(bi("agent_error", error=item[1]))
            return
        yield working, tr(working, lang), DEMOS[data].render_trace(item, lang)


def show_saved(name, data, lang):
    chosen, run = DEMOS[data], DEMOS[data].runs[name]
    text = show_quotes(agent.check_saved(run, chosen.tools, chosen.agent_class))
    answer = both(lambda l: f"{t('saved_banner', l)}\n\n{text}")
    return answer, tr(answer, lang), chosen.render_trace(run["trace"], lang)


# ---------------- tab 4: upload your own reviews ----------------
SESSIONS = up.SessionStore()
up.remove_stale_folders()
atexit.register(SESSIONS.end_all)
NO_COLUMN = "\0none"      # value behind the "none" choice; cannot be a real column name


def user_error(key):
    return up.UploadError(str(i18n.TEXT[key]), i18n.TEXT[key].en)


def upload_failed(message):
    return both(lambda lang: f"❌ {html.escape(tr(message, lang))}")


def file_status(session, note=""):
    column = up.guess_columns(session.frame, ENGLISH)["text"]
    if column is None:
        return bi("no_text_column")
    read = bi("file_read", n=len(session.frame), note=note)
    filled = [v for v in session.frame[column] if v.strip()]
    if 2 * sum(has_arabic(v) for v in filled) >= len(filled):
        return read
    return both(lambda lang: tr(read, lang) + t("english_file", lang))


def column_choices(session, lang):
    """Choices of the four pickers. Columns without a name were called "عمود 2" by build_frame."""
    columns = [(re.sub(r"^عمود (\d+)", lambda m: t("column_n", lang, n=m[1]), c), c) for c in session.frame.columns]
    return [columns] + [[(t("none", lang), NO_COLUMN), *columns]] * 3


def column_updates(session, has_header):
    """Parse the header again and refill the four column pickers with the best guess."""
    session.frame = up.build_frame(session.rows, has_header)
    guess = up.guess_columns(session.frame, ENGLISH)
    values = [guess["text"], *(guess[r] or NO_COLUMN for r in ("entity", "rating", "date"))]
    return [gr.update(choices=c, value=v) for c, v in zip(column_choices(session, session.lang), values)]


def upload_file(path, has_header, lang, request: gr.Request):
    """-> status, column box, 4 column pickers, results box, old summary. The file is deleted from disk as soon as it is read."""
    hidden = gr.update(visible=False)
    if not path:
        SESSIONS.end(request.session_hash)
        return "", hidden, *[gr.update()] * 4, hidden, ""
    session = SESSIONS.start(request.session_hash)
    session.lang = lang
    try:
        try:
            data = Path(path).read_bytes()
        except OSError:
            raise user_error("file_missing") from None
        finally:
            Path(path).unlink(missing_ok=True)
            if not any(Path(path).parent.iterdir()):    # the folder Gradio made for this file
                Path(path).parent.rmdir()
        session.rows, encoding = up.parse_file(data, path)
        updates = column_updates(session, has_header)
    except up.UploadError as e:
        # Keep the rows (if they were read), so that changing the header checkbox can fix the problem.
        session.status = upload_failed(e.text)
        return tr(session.status, lang), gr.update(visible=session.rows is not None), *[gr.update()] * 4, hidden, ""
    session.status = file_status(session, bi("cp1256") if encoding == "cp1256" else "")
    return tr(session.status, lang), gr.update(visible=True), *updates, hidden, ""


def change_header(has_header, lang, request: gr.Request):
    session = None
    try:
        session = SESSIONS.get(request.session_hash)
        if session.rows is None:
            raise user_error("upload_first")
        session.lang, updates = lang, column_updates(session, has_header)
        status = file_status(session)
    except up.UploadError as e:
        status, updates = upload_failed(e.text), [gr.update()] * 4
    if session:
        session.status = status
    return tr(status, lang), *updates


def accuracy_note(analysis, lang):
    business, counts, notes = analysis.prepared.business, analysis.counts, []
    if counts["english_sentences"]:
        notes.append(tr(ACCURACY_ENGLISH, lang) + ("" if business.english_measured else t("english_unmeasured", lang, business=business.name)))
    if counts["english_sentences"] < counts["sentences"]:
        if business is up.BUSINESSES["cafe"]:
            notes.append(tr(ACCURACY_CAFE, lang))
        else:
            notes.append(tr(ACCURACY, lang) + ("" if business.measured else t("unmeasured", lang, business=business.name))
                         + (t("clinic", lang) if business is up.BUSINESSES["clinic"] else ""))
    return "\n\n".join(notes)


def upload_summary(analysis, lang):
    c, n, business = analysis.prepared.counts, analysis.counts, analysis.prepared.business
    languages, comma = analysis.prepared.skipped_languages, t("comma", lang)
    lines = [t("summary", lang, analysed=c["analysed"], total=c["total"], seconds=f"{analysis.seconds:.1f}",
               sentences=n["sentences"], opinions=n["opinions"])]
    if n["english_sentences"]:
        lines.append(t("languages_analyzed", lang, arabic=n["sentences"] - n["english_sentences"],
                       english=n["english_sentences"]))
    skipped = [f"{c[k]} {t(k, lang, n=args.max_upload_rows)}" for k in ("empty", "no_arabic", "duplicate", "over_limit")
               if c[k]]
    if skipped:
        lines.append(t("rows_skipped", lang) + comma.join(skipped) + ".")
    if n["placeholders_skipped"]:
        lines.append(t("placeholders", lang, n=n["placeholders_skipped"]))
    if any(languages.values()):
        lines.append(t("languages_skipped", lang)
                     + comma.join(f"{count} {t(key, lang)}" for key, count in languages.items() if count) + ".")
    if n["hidden_opinions"]:
        lines.append(t("hidden", lang, n=n["hidden_opinions"], business=business.name,
                       aspects=comma.join(tr(ASPECT[a], lang) for a in business.hidden)))
    return "\n\n".join(lines + [f"⚠️ {html.escape(tr(w, lang))}" for w in analysis.prepared.warnings])


def upload_dashboard(analysis, entity, lang):
    """-> chart, priority table, complaints table, notes"""
    d, business = up.dashboard_data(analysis, entity), analysis.prepared.business
    headers = [t(k, lang) for k in ("aspect", "complaint", "count", "example", "row")]
    complaints = pd.DataFrame([[tr(business.label(c["aspect"]), lang), c["target"], c["count"], c["example"],
                                c["example_review_id"]] for c in d["complaints"]], columns=headers)
    if d["top_aspect"]:
        quotes = [f"- [{t('row_ref', lang, n=q['row'])}] {html.escape(q['text'])}" for q in d["quotes"]]
        notes = fix_first(business.label(d["top_aspect"]), quotes, lang)
    else:
        notes = t("no_negative", lang)
    return (aspect_chart(up.entity_label(entity, lang), d["summary"], lang, business.label),
            priority_frame(d["ranking"], lang, business.label), complaints, f"{notes}\n\n{accuracy_note(analysis, lang)}")


def entity_choices(analysis, lang):
    return [(up.entity_label(name, lang), name) for name in up.entity_names(analysis)]


def download_link(analysis, lang):
    """The CSV travels inside the page, so the server never writes it to disk."""
    data = base64.b64encode(up.export_csv(analysis, lang)).decode("ascii")
    return ('<a download="sada_opinions.csv" class="sada-download" '
            f'href="data:text/csv;charset=utf-8;base64,{data}">{t("download", lang)}</a>')


def progress_bar(fraction, text):
    return (f'<p>⏳ {html.escape(text)}</p><div style="height:12px;border-radius:6px;background:#8884">'
            f'<div style="height:12px;border-radius:6px;background:#1565c0;width:{100 * fraction:.0f}%"></div></div>')


def run_upload(business, text_col, entity_col, rating_col, date_col, lang, request: gr.Request):
    """-> progress, status, results box, entity picker, chart, priority table, complaints table, notes, download link"""
    hidden, keep = gr.update(visible=False), [gr.update()] * 6
    updates, session = queue.Queue(), None
    try:
        session = SESSIONS.get(request.session_hash)
        session.lang, session.message = lang, Bi("", "")
        if session.frame is None:
            raise user_error("upload_first")
        chosen = [None if c == NO_COLUMN else c for c in (entity_col, rating_col, date_col)]
        prepared = up.prepare_reviews(session.frame, text_col, *chosen, limit=args.max_upload_rows or None,
                                      business=business, english=ENGLISH)

        def worker():
            try:
                updates.put(session.run(prepared, router(business), ENCODER, MODEL_NOTE,
                                        lambda *step: updates.put(step)))
            except Exception as e:   # re-raised below, in the thread that talks to the page
                updates.put(e)

        threading.Thread(target=worker, daemon=True).start()
        while isinstance(item := updates.get(), tuple):
            fraction, text = item
            yield progress_bar(fraction, tr(text, session.lang)), "", hidden, *keep
        if isinstance(item, Exception):
            raise item
        lang = session.lang     # the user may have switched the language while the models were running
        choices = entity_choices(item, lang)
        first = choices[0][1]
        yield ("", upload_summary(item, lang), gr.update(visible=True),
               gr.update(choices=choices, value=first, visible=len(choices) > 1),
               *upload_dashboard(item, first, lang), download_link(item, lang))
        return
    except up.UploadError as e:
        message = e.text
    except Exception as e:   # the type only: an exception message could contain review text
        print(f"Upload analysis failed: {type(e).__name__}")
        message = bi("unexpected", error=type(e).__name__)
    message = upload_failed(message)
    if session:
        lang, session.message = session.lang, message
    yield "", tr(message, lang), hidden, *keep


def show_entity(entity, lang, request: gr.Request):
    try:
        session = SESSIONS.get(request.session_hash)
        if session.analysis is None:
            raise user_error("analyze_first")
        return upload_dashboard(session.analysis, entity, lang)
    except up.UploadError as e:
        return gr.update(), gr.update(), gr.update(), tr(upload_failed(e.text), lang)


def end_upload_session(request: gr.Request):
    SESSIONS.end(request.session_hash)


# ---------------- language switch ----------------
ARABIC_EXAMPLE = "الأوضة كانت نضيفة بس التكييف مكانش شغال خالص والريسبشن مردوش علينا", "hotel"
# page language -> a review to start with and its business type
EXAMPLES = {"ar": ARABIC_EXAMPLE, "en": (restaurants.example_review(), "restaurant") if ENGLISH and "restaurants" in DEMOS else ARABIC_EXAMPLE}


def switch_language(lang, text, review_state, data, shown, agent_data, question, shown_answer, agent_state, entity, request: gr.Request):
    """Redraw everything in the other language. Results are redrawn from what we already have; no model runs again.
    A tab that the visitor has not used yet starts again with the example and the demo data of that language."""
    same = gr.update()
    chrome = [update(lang) for _, update in LOCALIZED]
    unused = review_state is None and text in [example for example, _ in EXAMPLES.values()]
    review = [*(EXAMPLES[lang] if unused else (same, same)), *render_review(review_state, lang)]
    if not shown:
        data = DEFAULT_DATA[lang]
    demo_dashboard = [data, *dashboard_controls(data, lang, keep=bool(shown)), *(dashboard(*shown, lang)[1:] if shown else [same] * 4)]
    unused = question in EXAMPLE_QUESTIONS and not shown_answer
    if unused:
        agent_data = DEFAULT_DATA[lang]
    agent_tab = [agent_data, *agent_controls(agent_data, lang, question, keep=not unused), tr(agent_state, lang) if agent_state else same]
    try:
        session = SESSIONS.get(request.session_hash)
    except up.UploadError:      # nothing uploaded yet
        session = None
    upload = [same] * 12
    if session:
        session.lang, analysis = lang, session.analysis
        columns = [gr.update(choices=c) for c in column_choices(session, lang)] if session.frame is not None else [same] * 4
        results = [tr(session.message, lang), *[same] * 6]
        if analysis:
            results = [upload_summary(analysis, lang), gr.update(choices=entity_choices(analysis, lang)),
                       *upload_dashboard(analysis, entity, lang), download_link(analysis, lang)]
        upload = [tr(session.status, lang), *columns, *results]
    outputs = [c for c, _ in LOCALIZED] + REDRAWN
    merged = {}
    for component, value in zip(outputs, [*chrome, *review, *demo_dashboard, *agent_tab, *upload], strict=True):
        update = value if isinstance(value, dict) else gr.update(value=value)
        merged[component] = {**merged.get(component, {}), **update}     # a table has a label and a value
    return merged


LOCALIZED = []      # (component, lang -> gr.update) for every label, button, tab and fixed text


def localized(component, update=None, **keys):
    """Register a component whose properties are texts, e.g. localized(gr.Button(), value="run")."""
    update = update or (lambda lang: gr.update(**{prop: t(key, lang) for prop, key in keys.items()}))
    LOCALIZED.append((component, update))
    for prop, value in update(i18n.DEFAULT_LANGUAGE).items():
        if prop != "__type__":
            setattr(component, prop, value)
    return component


def upload_intro(lang):
    limit = t("upload_limit", lang, n=args.max_upload_rows) if args.max_upload_rows else ""
    sample = f" {t('sample_file', lang)}" if ONLINE else ""
    return f"{t('upload_intro', lang)}{limit}{sample}\n\n{t('privacy', lang)}"


def business_choices(lang):
    def note(b):
        return "" if b.measured else t("experimental_arabic" if ENGLISH and b.english_measured else "experimental", lang)
    return [(tr(b.name, lang) + note(b), key) for key, b in up.BUSINESSES.items() if key != "cafe" or CAFE]


def business_radio(value="hotel"):
    return localized(gr.Radio(value=value), lambda lang: gr.update(label=t("business_type", lang),
                                                                   choices=business_choices(lang)))


def data_radio():
    return localized(gr.Radio(value=START_DATA, visible=len(DEMOS) > 1), lambda lang: gr.update(label=t("demo_data", lang),
                                                                                                choices=data_choices(lang)))


def header(lang):
    status = t("status_english_on" if ENGLISH else "status_english_off", lang) + ("" if CAFE else t("cafe_off", lang))
    return f"{t('header', lang)}\n\n{status}"


# The page is right-to-left only while Arabic is on. Text of either language keeps its own direction (plaintext).
CSS = """
.sada-text p, .sada-text li, .sada-text h1, .sada-text h3, textarea, .body-cell span {unicode-bidi: plaintext}
.sada-ar .gradio-container, .sada-ar .gradio-container .block {direction: rtl}    /* Gradio sets dir="ltr" on blocks */
.sada-ar .gradio-container .block:has(.file-preview) {direction: ltr}             /* file name and size */
.sada-ar .gradio-container :is(.prose, .sada-text h1, .body-cell, .body-cell span) {text-align: right}
.sada-ar .gradio-container label > input + span {margin-left: 0; margin-right: 8px}
.sada-ar .gradio-container .icon-wrap {right: auto; left: 12px}                   /* dropdown arrow */
#sada-lang {min-width: 190px !important; flex-grow: 0 !important}
.sada-download {display: inline-block; padding: 10px 18px; border-radius: 8px; background: #1565c0;
                color: white !important; text-decoration: none; font-weight: 600}
"""
DIRECTION_JS = """(lang) => {
    document.body.classList.toggle("sada-ar", lang === "ar");
    document.documentElement.lang = lang;
}"""
START_LANGUAGE = i18n.DEFAULT_LANGUAGE
START_DATA = DEFAULT_DATA[START_LANGUAGE]
with gr.Blocks(title=i18n.APP_TITLE, css=CSS) as demo:
    with gr.Row():
        localized(gr.Markdown(elem_classes="sada-text"), lambda lang: gr.update(value=header(lang)))
        language = gr.Radio(i18n.LANGUAGES, value=START_LANGUAGE, show_label=False, container=False,
                            elem_id="sada-lang", scale=0)
    review_state, hotel_state, agent_state = gr.State(), gr.State(), gr.State()
    with localized(gr.Tab(), label="tab_review"):
        inp = localized(gr.Textbox(lines=4, value=EXAMPLES[START_LANGUAGE][0]), label="review")
        review_business = business_radio(EXAMPLES[START_LANGUAGE][1])
        btn = localized(gr.Button(variant="primary"), value="analyze")
        out_html = gr.HTML(elem_classes="sada-text")
        out_table = localized(gr.Dataframe(), label="aspects")
        btn.click(analyze, [inp, review_business, language], [review_state, out_html, out_table])
    with localized(gr.Tab(), label="tab_dashboard"):
        demo_data = data_radio()
        names, source = dashboard_controls(START_DATA, START_LANGUAGE)
        hotel = gr.Dropdown(names["choices"], value=names["value"], label=names["label"])
        btn2 = localized(gr.Button(variant="primary"), value="show")
        plot = localized(gr.Plot(), label="aspects")
        prio_table = localized(gr.Dataframe(), label="priorities")
        comp_table = localized(gr.Dataframe(), label="complaints_first")
        notes = gr.Markdown(elem_classes="sada-text")
        demo_source = gr.Markdown(source, elem_classes="sada-text")
        demo_data.input(dashboard_controls, [demo_data, language], [hotel, demo_source])
        btn2.click(dashboard, [demo_data, hotel, language], [hotel_state, plot, prio_table, comp_table, notes])
    with localized(gr.Tab(), label="tab_agent"):
        agent_data = data_radio()
        q = localized(gr.Textbox(value=t(f"question_{START_DATA}", START_LANGUAGE)), label="question")
        btn3 = localized(gr.Button(variant="primary"), value="ask")
        answer = gr.Markdown(elem_classes="sada-text")
        with localized(gr.Accordion(open=True), label="trace"):
            trace_md = gr.Markdown(elem_classes="sada-text")
        btn3.click(ask, [q, agent_data, language], [agent_state, answer, trace_md])
        localized(gr.Markdown(elem_classes="sada-text"), value="saved_title")
        _, runs, source = agent_controls(START_DATA, START_LANGUAGE, "")
        saved = gr.Dropdown(runs["choices"], value=None, label=runs["label"])
        saved.input(show_saved, [saved, agent_data, language], [agent_state, answer, trace_md])
        agent_source = gr.Markdown(source, elem_classes="sada-text")
        agent_data.input(agent_controls, [agent_data, language, q], [q, saved, agent_source])
    with localized(gr.Tab(), label="tab_upload"):
        localized(gr.Markdown(elem_classes="sada-text"), lambda lang: gr.update(value=upload_intro(lang)))
        up_file = localized(gr.File(file_types=[".csv", ".xlsx"]), label="file")
        up_header = localized(gr.Checkbox(value=True), label="header_row")
        up_status = gr.Markdown(elem_classes="sada-text")
        with gr.Group(visible=False) as up_columns:
            up_business = business_radio()
            up_text = localized(gr.Dropdown([]), label="text_col")
            with gr.Row():
                up_entity = localized(gr.Dropdown([]), label="entity_col")
                up_rating = localized(gr.Dropdown([]), label="rating_col")
                up_date = localized(gr.Dropdown([]), label="date_col")
            up_run = localized(gr.Button(variant="primary"), value="run")
        up_progress = gr.HTML(elem_classes="sada-text")
        up_summary = gr.Markdown(elem_classes="sada-text")
        with gr.Column(visible=False) as up_results:
            up_pick = localized(gr.Dropdown([]), label="entity")
            up_plot = localized(gr.Plot(), label="aspects")
            up_prio = localized(gr.Dataframe(), label="priorities")
            up_comp = localized(gr.Dataframe(wrap=True, column_widths=["13%", "15%", "11%", "51%", "10%"]),
                                label="complaints_top3")
            up_notes = gr.Markdown(elem_classes="sada-text")
            up_download = gr.HTML()
        pickers = [up_text, up_entity, up_rating, up_date]
        charts = [up_plot, up_prio, up_comp, up_notes]
        up_file.change(upload_file, [up_file, up_header, language],
                       [up_status, up_columns, *pickers, up_results, up_summary])
        up_header.input(change_header, [up_header, language], [up_status, *pickers])
        up_run.click(run_upload, [up_business, *pickers, language],
                     [up_progress, up_summary, up_results, up_pick, *charts, up_download],
                     show_progress="hidden")
        up_pick.input(show_entity, [up_pick, language], charts)
    language.input(None, language, None, js=DIRECTION_JS)
    # What switch_language returns after the fixed texts, in this order.
    REDRAWN = [inp, review_business, out_html, out_table, demo_data, hotel, demo_source, plot, prio_table, comp_table, notes,
               agent_data, q, saved, agent_source, answer, up_status, *pickers, up_summary, up_pick, *charts, up_download]
    language.input(switch_language, [language, inp, review_state, demo_data, hotel_state, agent_data, q, answer, agent_state, up_pick],
                   {c for c, _ in LOCALIZED} | {*REDRAWN}, show_progress="hidden")
    demo.unload(end_upload_session)


def web_app():
    """The page as an ASGI app, for the online demo."""
    from fastapi import FastAPI
    threading.Thread(target=ENGLISH_MODELS, daemon=True).start()      # ready before the first visitor clicks
    return gr.mount_gradio_app(FastAPI(), demo.queue(), path="/", css=CSS, max_file_size=f"{up.MAX_FILE_MB}mb")


if __name__ == "__main__":
    on_notebook_host = any(k in os.environ for k in ["KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG"])
    demo.queue().launch(share=args.share or on_notebook_host, server_port=args.port,
                        max_file_size=f"{up.MAX_FILE_MB}mb")
