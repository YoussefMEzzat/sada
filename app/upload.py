"""Analyse a business's own reviews (CSV / XLSX) with the existing models and tools.

Everything here is UI-free so it can be tested without Gradio. The flow is:
    parse_file -> build_frame -> guess_columns -> prepare_reviews -> analyse_reviews -> dashboard_data / export_rows

Privacy: review text lives in memory and in one temporary SQLite file per session. The file has the same schema as
outputs/absa.sqlite (so rt.AgentTools works on it unchanged) and is deleted by UploadSession.close().
Nothing in this module prints or logs review text.
"""
import csv
import io
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

import runtime as rt
from i18n import ASPECT, POLARITY, Bi, tr
from language import LATIN_LETTER_RE, has_arabic, sentences_to_analyse, sentences_without_arabic

MAX_FILE_MB = 20
CHUNK_SENTENCES = 32          # progress / ETA step
MIN_WORDS_FOR_DUPLICATE = 4   # two guests may both write "ممتاز"; a repeated long text is a copy
DEFAULT_ENTITY = Bi("كل الريفيوهات", "All reviews")
UNKNOWN_ENTITY = Bi("غير محدد", "Not specified")
TEMP_PREFIX = "sada_upload_"
ARABIC_RE = re.compile(r"[\u0621-\u064A]")
EXPORT_COLUMNS = ["row_number", "entity", "rating", "date", "sentence", "aspect", "aspect_ar", "polarity",
                  "polarity_ar", "confidence", "target_words", "categories", "language"]


@dataclass(frozen=True)
class Business:
    """How the nine aspects are shown for one kind of business. Only cafés have Arabic models of their own (app/cafe.py)."""
    name: str
    labels: dict = field(default_factory=dict)   # aspect -> label that replaces the hotel one
    hidden: tuple = ()                           # aspects that make no sense here; their opinions are counted, not shown
    measured: bool = False                       # is there an official Arabic test score for this kind of business?
    english: bool = False                        # are English sentences analysed? Those models learned from restaurants
    english_measured: bool = False               # ... and is there an official English test score (docs/WEEK2_RESULTS.md)?

    def label(self, aspect):
        return self.labels.get(aspect, ASPECT[aspect])


BUSINESSES = {
    "hotel": Business(Bi("فندق", "Hotel"), measured=True),
    "restaurant": Business(Bi("مطعم", "Restaurant"), {"HOTEL": Bi("المطعم عموما", "Restaurant overall"),
                                                      "FACILITIES": Bi("الأجواء والمرافق", "Ambience & facilities")},
                           ("ROOMS", "ROOMS_AMENITIES"), english=True, english_measured=True),
    "cafe": Business(Bi("كافيه", "Café"), {"HOTEL": Bi("الكافيه عموما", "Café overall"),
                                           "FACILITIES": Bi("الأجواء والجلسات", "Ambience & seating")},
                     ("ROOMS", "ROOMS_AMENITIES"), english=True),
    # Clinics do have rooms (waiting, examination) and equipment, so only food is hidden.
    "clinic": Business(Bi("عيادة", "Clinic"), {"HOTEL": Bi("العيادة عموما", "Clinic overall"),
                                               "ROOMS_AMENITIES": Bi("الأجهزة والتجهيزات", "Equipment")},
                       ("FOOD_DRINKS",)),
}

# Same statements as SCHEMA in the notebook (tests/test_upload.py compares it with outputs/absa.sqlite).
SCHEMA = """
CREATE TABLE hotels(hotel_id INTEGER PRIMARY KEY, name TEXT UNIQUE, n_reviews INTEGER, avg_rating REAL);
CREATE TABLE reviews(review_id INTEGER PRIMARY KEY, hotel_id INTEGER, rating INTEGER, traveller_type TEXT,
                     traveller_type_en TEXT, room_type TEXT, nights TEXT, title TEXT, body TEXT);
CREATE TABLE sentences(sentence_id TEXT PRIMARY KEY, review_id INTEGER, hotel_id INTEGER, position INTEGER, text TEXT);
CREATE TABLE category_opinions(sentence_id TEXT, review_id INTEGER, hotel_id INTEGER, category TEXT, aspect TEXT,
                               polarity TEXT, confidence REAL, p_aspect REAL, p_polarity REAL, targets TEXT);
CREATE TABLE aspect_opinions(opinion_id INTEGER PRIMARY KEY, review_id INTEGER, sentence_id TEXT, hotel_id INTEGER,
                             aspect TEXT, categories TEXT, polarity TEXT, confidence REAL, target_text TEXT);
CREATE TABLE opinion_targets(opinion_id INTEGER, hotel_id INTEGER, aspect TEXT, target_text TEXT, polarity TEXT);
CREATE INDEX ix_ao ON aspect_opinions(hotel_id, aspect, polarity);
CREATE INDEX ix_s ON sentences(review_id);
"""


class UploadError(Exception):
    """A problem the user can fix. str(error) is Arabic; error.text has both languages. Never contains review text."""

    def __init__(self, ar, en):
        super().__init__(ar)
        self.text = Bi(ar, en)


# ---------------- reading the file ----------------
def decode_csv(data):
    """bytes -> (text, encoding name). Excel on Arabic Windows still saves CSV as cp1256."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            raise UploadError("ترميز الملف تالف. احفظه من Excel بصيغة \"CSV UTF-8\" أو XLSX وارفعه تاني.",
                             'The file encoding is damaged. Save it from Excel as "CSV UTF-8" or XLSX and upload it again.') from None
    try:
        return data.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        pass
    # A UTF-8 file with damaged bytes would turn into valid-looking nonsense in cp1256, so refuse it instead.
    loose = data.decode("utf-8", errors="replace")
    if len(ARABIC_RE.findall(loose)) > 10 * loose.count("\ufffd"):
        raise UploadError("الملف UTF-8 بس فيه حروف تالفة. احفظه من جديد بصيغة \"CSV UTF-8\" أو XLSX وارفعه تاني.",
                             'The file has damaged characters. Save it again as "CSV UTF-8" or XLSX and upload it.')
    try:
        return data.decode("cp1256"), "cp1256"
    except UnicodeDecodeError:
        raise UploadError("مش قادر أقرا ترميز الملف. احفظه بصيغة \"CSV UTF-8\" أو XLSX وارفعه تاني.",
                             'The file encoding was not recognised. Save it as "CSV UTF-8" or XLSX and upload it again.') from None


def _csv_rows(text):
    if "\x00" in text:
        raise UploadError("ده مش ملف CSV سليم. احفظه بصيغة \"CSV UTF-8\" أو XLSX وارفعه تاني.",
                             'This is not a valid CSV file. Save it as "CSV UTF-8" or XLSX and upload it again.')
    csv.field_size_limit(MAX_FILE_MB * 1024 * 1024)
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max(",;\t|", key=first_line.count)
    if first_line.count(delimiter) == 0:
        delimiter = "\x1f"    # one column: commas inside the reviews are text, not separators
    try:
        return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    except csv.Error:
        raise UploadError("تنسيق ملف الـ CSV فيه مشكلة. جرّب تحفظه XLSX وترفعه تاني.",
                             "The CSV format has a problem. Try saving it as XLSX and uploading it again.") from None


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _xlsx_rows(data):
    """Rows of the first sheet that has any content."""
    try:
        import openpyxl
    except ImportError:
        raise UploadError("قراءة XLSX محتاجة مكتبة openpyxl. ثبّتها أو ارفع الملف بصيغة CSV.",
                             "Reading XLSX needs the openpyxl package. Install it, or upload a CSV file.") from None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 20 * MAX_FILE_MB * 1024 * 1024:
                raise UploadError("ملف الـ XLSX كبير جداً بعد فك الضغط. قسّمه وارفعه على أجزاء.",
                             "The XLSX file is too large once unpacked. Split it into parts.")
        book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        for sheet in book.worksheets:
            rows = [[_cell(v) for v in row] for row in sheet.iter_rows(values_only=True)]
            if any(c.strip() for row in rows for c in row):
                return rows
    except UploadError:
        raise
    except Exception:   # openpyxl raises many different types for damaged or protected files
        raise UploadError("مش قادر أفتح ملف الـ XLSX. اتأكد إنه مش تالف ومش محمي بباسورد.",
                             "The XLSX file could not be opened. Check that it is not damaged or password-protected.") from None
    return []


def parse_file(data, filename):
    """Raw bytes -> (rows of strings, encoding). rows[i] is line i+1 of the sheet, so row numbers match Excel."""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        raise UploadError("الملف لازم يكون CSV أو XLSX. لو عندك XLS قديم، احفظه من Excel بصيغة XLSX.",
                             "The file must be CSV or XLSX. Save an old XLS file from Excel as XLSX.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise UploadError(f"الملف أكبر من {MAX_FILE_MB} ميجا. قسّمه وارفعه على أجزاء.",
                             f"The file is larger than {MAX_FILE_MB} MB. Split it into parts.")
    if suffix == ".csv":
        text, encoding = decode_csv(data)
        rows = _csv_rows(text)
    else:
        rows, encoding = _xlsx_rows(data), "xlsx"
    while rows and not any(c.strip() for c in rows[-1]):
        rows.pop()
    if not rows:
        raise UploadError("الملف فاضي.",
                             "The file is empty.")
    return rows, encoding


def build_frame(rows, has_header=True):
    """Rows -> DataFrame of strings indexed by sheet row number (the header is row 1)."""
    width = max(len(r) for r in rows)
    if has_header:
        header, body, first = rows[0], rows[1:], 2
        used = max((i + 1 for i, c in enumerate(header) if c.strip()), default=0)
        for number, row in enumerate(body, first):
            if any(c.strip() for c in row[len(header):]):
                raise UploadError(f"الصف رقم {number} فيه خانات أكتر من عناوين الأعمدة. غالباً فيه فاصلة جوه الريفيو من "
                                  "غير علامات تنصيص. احفظ الملف XLSX وارفعه تاني.",
                                  f"Row {number} has more cells than there are column names. A review probably contains a comma "
                                  "without quotation marks. Save the file as XLSX and upload it again.")
        if not used:
            raise UploadError("أول سطر فاضي. حط عناوين الأعمدة في أول سطر أو شيل علامة \"أول سطر عناوين\".",
                             'The first row is empty. Put the column names there, or untick "The first row contains column names".')
        width = len(header)
    else:
        header, body, first = [], rows, 1
    if not body:
        raise UploadError("الملف فيه عناوين أعمدة بس، من غير أي ريفيوهات.",
                             "The file has column names but no reviews.")
    names = []
    for i in range(width):
        base = header[i].strip() if i < len(header) else ""
        base = name = base or f"عمود {i + 1}"
        k = 2
        while name in names:
            name, k = f"{base} ({k})", k + 1
        names.append(name)
    body = [(r + [""] * width)[:width] for r in body]
    return pd.DataFrame(body, columns=names, index=range(first, first + len(body)), dtype=object)


# ---------------- choosing the columns ----------------
COLUMN_HINTS = {
    "text": ["review", "comment", "text", "feedback", "opinion", "body", "ريفيو", "مراجع", "تعليق", "راي", "نص"],
    "entity": ["hotel", "restaurant", "cafe", "café", "branch", "entity", "business", "place", "فندق", "مطعم", "كافيه", "مقهي", "فرع",
               "منشا", "مكان"],
    "rating": ["rating", "stars", "score", "rate", "تقييم", "نجوم", "درجه"],
    "date": ["date", "time", "تاريخ", "يوم"],
}
RATING_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:/\s*\d+|stars?|نجوم|نجمه|نجمة|★+)?", re.I)


def parse_rating(value):
    """'4', '٤', '4,5', '4/5', '5 نجوم' -> number; anything else -> None. The scale is kept as given."""
    m = RATING_RE.fullmatch(str(value).translate(rt.ARABIC_DIGITS).strip())
    return float(m.group(1).replace(",", ".")) if m else None


def _name_matches(column, role):
    key = rt.normalize_aggressive(column).lower()
    return any(h in key for h in COLUMN_HINTS[role])


def _english_text_column(sample):
    """The column that looks most like English sentences: at least three words per cell; a fitting name counts double."""
    def score(c):
        cells = [v for v in sample[c] if v.strip()]
        words = np.mean([len(v.split()) if LATIN_LETTER_RE.search(v) else 0 for v in cells]) if cells else 0
        return words * (2 if _name_matches(c, "text") else 1) if words >= 3 else 0
    best = max(sample.columns, key=score)
    return best if score(best) else None


def guess_columns(df, english=False):
    """Best guess {text, entity, rating, date}; the user can change every one. Missing roles are None."""
    sample = df.head(200)
    guess = dict.fromkeys(COLUMN_HINTS)
    scores = {c: sample[c].map(lambda v: len(ARABIC_RE.findall(v))).mean() * (3 if _name_matches(c, "text") else 1)
              for c in df.columns}
    best = max(scores, key=scores.get)
    guess["text"] = best if scores[best] > 0 else None
    if english and not (guess["text"] and _name_matches(best, "text")):
        # English reviews can sit next to Arabic branch names, so a column named like a review column wins over those.
        other = _english_text_column(sample)
        if other and (guess["text"] is None or _name_matches(other, "text")):
            guess["text"] = other
    for role in ("rating", "date", "entity"):
        for c in df.columns:
            if c in guess.values() or not _name_matches(c, role):
                continue
            filled = [v for v in sample[c] if v.strip()]
            if not filled:
                continue
            if role == "rating" and np.mean([parse_rating(v) is not None for v in filled]) < 0.8:
                continue
            guess[role] = c
            break
    return guess


# ---------------- validation ----------------
@dataclass
class Prepared:
    reviews: pd.DataFrame             # row_number, text, entity, rating, date
    counts: dict                      # what was kept and what was skipped, for the user
    warnings: list = field(default_factory=list)
    business: Business = BUSINESSES["hotel"]
    skipped_languages: dict = field(default_factory=dict)   # language -> sentences we cannot analyse yet
    english: bool = False                                   # are English sentences analysed too?


def prepare_reviews(df, text_col, entity_col=None, rating_col=None, date_col=None, limit=None,
                    business="hotel", english=False):
    """Keep the rows we can analyse and count every row we skip. english: are the English models installed?"""
    if business not in BUSINESSES:
        raise UploadError("اختار نوع البيزنس.",
                             "Choose a business type.")
    if not text_col or text_col not in df.columns:
        raise UploadError("اختار العمود اللي فيه نص الريفيو.",
                             "Choose the column with the review text.")
    optional = [c for c in (entity_col, rating_col, date_col) if c]
    if any(c not in df.columns for c in optional):
        raise UploadError("واحد من الأعمدة المختارة مش موجود في الملف. ارفع الملف تاني.",
                             "One of the chosen columns is not in the file. Upload the file again.")
    if len({text_col, *optional}) != 1 + len(optional):
        raise UploadError("مينفعش تختار نفس العمود لأكتر من حاجة.",
                             "The same column cannot be used twice.")
    blank = pd.Series("", index=df.index, dtype=object)
    text = df[text_col].map(str.strip)
    entity = df[entity_col].map(lambda v: re.sub(r"\s+", " ", v).strip() or UNKNOWN_ENTITY) if entity_col else \
        pd.Series(DEFAULT_ENTITY, index=df.index, dtype=object)
    raw_rating = df[rating_col].map(str.strip) if rating_col else blank
    dates = df[date_col].map(str.strip) if date_col else blank

    counts = {"total": len(df), "empty": 0, "no_arabic": 0, "duplicate": 0, "over_limit": 0, "analysed": 0}
    kept, seen, garbled = [], set(), 0
    languages = {"english": 0, "franco": 0}
    use_english = english and BUSINESSES[business].english

    def count_skipped(review):
        for _, language in sentences_without_arabic(review):
            languages[language] += not (use_english and language == "english")

    for row in df.index:
        t = text[row]
        if not t:
            counts["empty"] += 1
            continue
        if not sentences_to_analyse(t, use_english):
            counts["no_arabic"] += 1
            count_skipped(t)
            garbled += t.count("?") + t.count("\ufffd") > len(t) / 3
            continue
        words = rt.clean_light(t)
        key = (words, entity[row], raw_rating[row], dates[row])
        if key in seen:
            counts["duplicate"] += 1
            continue
        if len(words.split()) >= MIN_WORDS_FOR_DUPLICATE:
            seen.add(key)
        if limit and len(kept) >= limit:
            counts["over_limit"] += 1
            continue
        count_skipped(t)
        kept.append({"row_number": int(row), "text": t, "entity": entity[row],
                     "rating": parse_rating(raw_rating[row]), "date": dates[row]})
    if not kept:
        if counts["empty"] == len(df):
            raise UploadError(f"عمود \"{text_col}\" فاضي في كل الصفوف. اختار عمود تاني.",
                             f'Column "{text_col}" is empty in every row. Choose another column.')
        if garbled:
            raise UploadError("النص العربي في الملف ضايع (ظاهر علامات استفهام). ارجع للملف الأصلي واحفظه بصيغة "
                              "\"CSV UTF-8\" أو XLSX.",
                              'The Arabic text in the file is lost (it shows question marks). Go back to the original file and '
                              'save it as "CSV UTF-8" or XLSX.')
        if use_english:
            raise UploadError(f"مفيش نص عربي أو إنجليزي نقدر نحلله في عمود \"{text_col}\". العربي بحروف إنجليزي لسه مش "
                              "مدعوم. لو ده مش عمود الريفيوهات، اختار عمود تاني.",
                              f'Column "{text_col}" has no Arabic or English text to analyze. Arabic in Latin letters is not '
                              'supported yet. If these are not your reviews, choose another column.')
        if english and languages["english"]:
            raise UploadError(f"الريفيوهات في عمود \"{text_col}\" إنجليزي، والإنجليزي شغال للمطاعم والكافيهات بس. "
                              "لو ده مطعم أو كافيه، اختاره من نوع البيزنس.",
                              f'The reviews in column "{text_col}" are in English, which is supported for restaurants and cafés only. '
                              'If this is one of them, choose it as the business type.')
        if any(languages.values()):
            raise UploadError(f"مفيش نص عربي في عمود \"{text_col}\". لو ده عمود الريفيوهات، فالإنجليزي والعربي بحروف "
                              "إنجليزي لسه مش مدعومين. لو لأ، اختار عمود تاني.",
                              f'Column "{text_col}" has no Arabic text. If these are your reviews: English, and Arabic in Latin '
                              'letters, are not supported yet. If not, choose another column.')
        raise UploadError(f"مفيش نص عربي في عمود \"{text_col}\". اختار العمود اللي فيه الريفيوهات العربي.",
                             f'Column "{text_col}" has no Arabic text. Choose the column with the Arabic reviews.')
    counts["analysed"] = len(kept)
    reviews = pd.DataFrame(kept)
    warnings = []
    if rating_col:
        bad = sum(bool(raw_rating[r]) and parse_rating(raw_rating[r]) is None for r in reviews.row_number)
        if bad:
            warnings.append(Bi(f"{bad} ريفيو تقييمهم مش رقم مفهوم، فسبت التقييم فاضي.",
                               f"Ratings that are not a readable number, left empty: {bad}."))
    n_entities = reviews.entity.nunique()
    if entity_col and len(reviews) >= 10 and n_entities > len(reviews) / 2:
        warnings.append(Bi(
            f"عمود \"{entity_col}\" فيه {n_entities} اسم مختلف. اتأكد إنه اسم الفرع أو المكان، مش اسم العميل.",
            f'Column "{entity_col}" has {n_entities} different names. Check that it is the branch, not the customer.'))
    return Prepared(reviews, counts, warnings, BUSINESSES[business], languages, use_english)


# ---------------- analysis into a temporary database ----------------
class UploadedRetriever(rt.HybridRetriever):
    """The same BM25 + E5 search over the uploaded sentences. It shares the encoder that the app already loaded and
    keeps the embeddings in memory (the parent class would load a second encoder and save the index to disk)."""

    def __init__(self, db_path, encoder, on_chunk=None):
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.sents = pd.read_sql("SELECT sentence_id, review_id, hotel_id, text FROM sentences ORDER BY rowid", con)
        self.labels = pd.read_sql("SELECT sentence_id, aspect, polarity FROM aspect_opinions", con)
        con.close()
        self.encoder = encoder
        passages, parts = ["passage: " + t for t in self.sents.text], []
        for i in range(0, len(passages), CHUNK_SENTENCES):
            parts.append(encoder.encode(passages[i:i + CHUNK_SENTENCES], normalize_embeddings=True,
                                        show_progress_bar=False).astype(np.float32))
            if on_chunk:
                on_chunk(min(i + CHUNK_SENTENCES, len(passages)), len(passages))
        self.emb = np.concatenate(parts)
        self.bm25 = rt.BM25Okapi([rt.bm25_tokens(t) for t in self.sents.text])


def opinion_rows(sent_rows, analysed):
    """Model output -> rows of the three opinion tables. Same grouping as build_database in the notebook."""
    cat_rows, asp_rows, tgt_rows = [], [], []
    for srow, res in zip(sent_rows, analysed):
        ids = {k: srow[k] for k in ("sentence_id", "review_id", "hotel_id")}
        by_aspect = {}
        # Count "Service" and "service" as one complaint in English sentences.
        fold = str if has_arabic(srow["text"]) else str.lower
        for o in res["opinions"]:
            cat_rows.append({**ids, "category": o["category"], "aspect": o["aspect"], "polarity": o["polarity"],
                             "confidence": o["confidence"], "p_aspect": o["p_aspect"],
                             "p_polarity": o["p_polarity"], "targets": " | ".join(o["targets"])})
            by_aspect.setdefault(o["aspect"], []).append(o)
        for aspect, ops in by_aspect.items():
            oid = len(asp_rows) + 1
            targets = list(dict.fromkeys(t for o in ops for t in o["targets"]))
            asp_rows.append({"opinion_id": oid, **ids, "aspect": aspect,
                             "categories": ",".join(o["category"] for o in ops),
                             "polarity": rt.collapse_polarities([o["polarity"] for o in ops]),
                             "confidence": round(float(np.mean([o["confidence"] for o in ops])), 3),
                             "target_text": " | ".join(targets)})
            tgt_rows += [{"opinion_id": oid, "hotel_id": srow["hotel_id"], "aspect": aspect, "target_text": fold(t),
                          "polarity": o["polarity"]} for o in ops for t in o["targets"]]
    return cat_rows, asp_rows, tgt_rows


def write_database(db_path, reviews, sent_rows, analysed):
    """Create the temporary SQLite. review_id is the row number in the user's sheet, so quotes can be traced back."""
    hotels = reviews.groupby("entity").agg(n_reviews=("text", "size"), avg_rating=("rating", "mean")).reset_index()
    hotels = hotels.rename(columns={"entity": "name"})
    hotels.insert(0, "hotel_id", np.arange(1, len(hotels) + 1))
    review_rows = pd.DataFrame({"review_id": reviews.row_number, "hotel_id": reviews.hotel_id,
                                "rating": reviews.rating, "traveller_type_en": "unknown", "body": reviews.text})
    cat_rows, asp_rows, tgt_rows = opinion_rows(sent_rows, analysed)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA)
        for table, rows in [("hotels", hotels), ("reviews", review_rows), ("sentences", sent_rows),
                            ("category_opinions", cat_rows), ("aspect_opinions", asp_rows),
                            ("opinion_targets", tgt_rows)]:
            frame = pd.DataFrame(rows)
            if len(frame):
                frame.to_sql(table, con, if_exists="append", index=False)
        con.commit()
    finally:
        con.close()


class Eta:
    """Remaining time from the measured speed of the work done so far (no hard-coded speeds)."""

    def __init__(self):
        self.start = time.perf_counter()

    def text(self, done, total):
        if not done:
            return Bi("بحسب الوقت المتبقي ...", "Estimating the remaining time ...")
        left = (time.perf_counter() - self.start) / done * (total - done)
        if left < 90:
            return Bi(f"فاضل حوالي {left:.0f} ثانية", f"About {left:.0f} seconds left")
        return Bi(f"فاضل حوالي {left / 60:.1f} دقيقة", f"About {left / 60:.1f} minutes left")


@dataclass
class Analysis:
    tools: rt.AgentTools
    prepared: Prepared
    counts: dict
    seconds: float


def analyse_reviews(prepared, pipeline, encoder, model_note, folder, on_progress=lambda fraction, text: None):
    """Run Tasks A/B/C on the prepared reviews and return the existing AgentTools bound to a temporary database."""
    started = time.perf_counter()
    reviews = prepared.reviews.copy()
    ids = {name: i for i, name in enumerate(sorted(reviews.entity.unique()), 1)}
    reviews["hotel_id"] = reviews.entity.map(ids)
    all_rows = [{"sentence_id": f"{r.row_number}_{k}", "review_id": int(r.row_number), "hotel_id": int(r.hotel_id),
                 "position": k, "text": s}
                for r in reviews.itertuples() for k, s in enumerate(sentences_to_analyse(r.text, prepared.english))]
    sent_rows = [row for row in all_rows if not rt.is_no_complaint(row["text"])]
    if not sent_rows:
        raise UploadError("كل الريفيوهات من نوع \"لا يوجد\" أو \"لا شيء\"، فمفيش آراء أحللها.",
                             "Every review is a placeholder such as \"nothing\", so there are no opinions to analyze.")
    analysed, eta, total = [], Eta(), len(sent_rows)
    left = eta.text(0, total)
    on_progress(0.0, Bi(f"بحلل {total} جملة ... {left}", f"Analyzing {total} sentences ... {left.en}"))
    for i in range(0, total, CHUNK_SENTENCES):
        analysed += pipeline.analyze([row["text"] for row in sent_rows[i:i + CHUNK_SENTENCES]])
        done, left = len(analysed), eta.text(len(analysed), total)
        on_progress(0.9 * done / total, Bi(f"حللت {done} من {total} جملة. {left}",
                                           f"Analyzed {done} of {total} sentences. {left.en}"))
    found = sum(len({o["aspect"] for o in r["opinions"]}) for r in analysed)
    hidden = prepared.business.hidden
    analysed = [{**r, "opinions": [o for o in r["opinions"] if o["aspect"] not in hidden]} for r in analysed]
    n_opinions = sum(len({o["aspect"] for o in r["opinions"]}) for r in analysed)
    if not n_opinions:
        raise UploadError("الموديل ملقاش أي رأي عن جانب معروف (خدمة، نظافة، سعر، ...) في الريفيوهات دي.",
                             "The model found no opinion about a known aspect (service, cleanliness, price, ...) in these reviews.")
    db_path = Path(folder) / "uploaded.sqlite"
    write_database(db_path, reviews, sent_rows, analysed)
    retriever = UploadedRetriever(db_path, encoder, lambda done, n: on_progress(
        0.9 + 0.1 * done / n, Bi(f"بجهز البحث: {done} من {n} جملة", f"Preparing search: {done} of {n} sentences")))
    tools = rt.AgentTools(db_path, retriever, pipeline, folder, model_note)
    counts = {"sentences": total, "placeholders_skipped": len(all_rows) - total, "opinions": n_opinions,
              "hidden_opinions": found - n_opinions, "english_sentences": sum(not has_arabic(r["text"]) for r in sent_rows)}
    return Analysis(tools, prepared, counts, time.perf_counter() - started)


# ---------------- results ----------------
def entity_names(analysis):
    return analysis.tools.hotels.sort_values("n_reviews", ascending=False, kind="stable").name.tolist()


def entity_label(name, lang):
    """Placeholder names are translated, names from the file are not."""
    return tr({str(e): e for e in (DEFAULT_ENTITY, UNKNOWN_ENTITY)}.get(name, name), lang)


def plain(text):
    return text.replace("<review>", "").replace("</review>", "")


def dashboard_data(analysis, entity, n_aspects=3):
    """Everything the dashboard shows, all of it from the existing agent tools."""
    tools = analysis.tools
    summary = tools.aspect_summary(entity)
    ranking = tools.priority_score(entity)["ranking"]
    # Small uploads can rank an aspect with no complaints first (shrinkage), so quotes need a real negative opinion.
    complained = [r["aspect"] for r in ranking if r["negative"] > 0]
    complaints = [{"aspect": a, **{k: c[k] for k in ("target", "count", "example_review_id")},
                   "example": plain(c["example"])}
                  for a in complained[:n_aspects] for c in tools.top_complaints(entity, a)["complaints"]]
    top = complained[0] if complained else None
    quotes = tools.search_reviews(f"مشكلة {analysis.prepared.business.label(top)}", hotel=entity, aspect=top, polarity="negative",
                                  k=5)["results"] if top else []
    return {"summary": summary, "ranking": ranking, "complaints": complaints, "top_aspect": top,
            "quotes": [{"row": q["review_id"], "text": plain(q["text"])} for q in quotes]}


def _spreadsheet_safe(value):
    """Review text is untrusted: stop Excel from running a cell that starts like a formula."""
    return "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


def export_rows(analysis, lang="ar"):
    """One row per (sentence, aspect) opinion for all entities, with EXPORT_COLUMNS."""
    df = pd.read_sql("""SELECT a.review_id AS row_number, h.name AS entity, r.rating, s.text AS sentence, a.aspect,
                               a.polarity, a.confidence, a.target_text AS target_words, a.categories
                        FROM aspect_opinions a JOIN sentences s ON s.sentence_id = a.sentence_id
                        JOIN reviews r ON r.review_id = a.review_id JOIN hotels h ON h.hotel_id = a.hotel_id
                        ORDER BY a.opinion_id""", analysis.tools.con)
    dates = analysis.prepared.reviews.set_index("row_number").date
    df["date"] = df.row_number.map(dates)
    df["aspect_ar"] = df.aspect.map(analysis.prepared.business.label)
    df["language"] = df.sentence.map(lambda s: "arabic" if has_arabic(s) else "english")
    df["polarity_ar"] = df.polarity.map(POLARITY)
    df["entity"] = df.entity.map(lambda name: entity_label(name, lang))
    for c in ("entity", "date", "sentence", "target_words"):
        df[c] = df[c].map(_spreadsheet_safe)
    return df[EXPORT_COLUMNS]


def export_csv(analysis, lang="ar"):
    """CSV bytes; the BOM makes Excel read the Arabic correctly."""
    return export_rows(analysis, lang).to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")


# ---------------- sessions ----------------
class UploadSession:
    """The uploaded rows and results of one browser tab. close() deletes everything."""

    def __init__(self):
        self.rows, self.frame, self.analysis = None, None, None
        self.status = self.message = Bi("", "")   # what the page shows above and below the column pickers
        self.lang = None                          # the language the page shows now
        self.closed, self.last_used, self._folders = False, time.time(), []

    def new_folder(self):
        self._folders.append(tempfile.mkdtemp(prefix=f"{TEMP_PREFIX}{os.getpid()}_"))
        return self._folders[-1]

    def clear_results(self):
        if self.analysis:
            self.analysis.tools.con.close()    # Windows cannot delete an open file
            self.analysis = None
        for folder in self._folders:
            shutil.rmtree(folder, ignore_errors=True)
        self._folders = []

    def run(self, prepared, pipeline, encoder, model_note, on_progress=lambda fraction, text: None):
        self.clear_results()
        try:
            analysis = analyse_reviews(prepared, pipeline, encoder, model_note, self.new_folder(), on_progress)
        except Exception:
            self.clear_results()
            raise
        self.analysis = analysis
        if self.closed:    # the user closed the page or uploaded another file while the models were running
            self.clear_results()
            raise UploadError("الجلسة اتقفلت أو اترفع ملف جديد، فالنتيجة دي اتمسحت.",
                             "The session was closed or another file was uploaded, so this result was deleted.")
        return analysis

    def close(self):
        self.closed = True
        self.clear_results()
        self.rows = self.frame = None


class SessionStore:
    """session id -> UploadSession. Sessions idle for longer than max_idle seconds are deleted."""

    def __init__(self, max_idle=3600):
        self.max_idle, self._sessions, self._lock = max_idle, {}, threading.Lock()

    def start(self, key):
        """A fresh session for a new file; the previous file of this browser tab is deleted."""
        now = time.time()
        with self._lock:
            old = [k for k, s in self._sessions.items() if k == key or now - s.last_used > self.max_idle]
            dropped = [self._sessions.pop(k) for k in old]
            session = self._sessions[key] = UploadSession()
        for s in dropped:
            s.close()
        return session

    def get(self, key):
        with self._lock:
            session = self._sessions.get(key)
        if session is None:
            raise UploadError("ارفع الملف الأول.",
                             "Upload a file first.")
        session.last_used = time.time()
        return session

    def end(self, key):
        with self._lock:
            session = self._sessions.pop(key, None)
        if session:
            session.close()

    def end_all(self):
        for key in list(self._sessions):
            self.end(key)


def remove_stale_folders():
    """Delete the data of earlier runs that were killed before they could clean up (their process is gone)."""
    for folder in Path(tempfile.gettempdir()).glob(TEMP_PREFIX + "*"):
        pid = folder.name[len(TEMP_PREFIX):].split("_")[0]
        if pid.isdigit() and not psutil.pid_exists(int(pid)):
            shutil.rmtree(folder, ignore_errors=True)
