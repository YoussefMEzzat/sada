"""Tests of the "upload your reviews" path (app/upload.py). No model downloads, no GPU.

The models are replaced by stubs. test_same_rows_as_the_corpus_database replays saved model output for a real hotel
and checks that the upload path stores exactly what the notebook stored in outputs/absa.sqlite.
"""
import io
import os
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402

DB = ROOT / "outputs" / "absa.sqlite"
GOOD, BAD, MIXED = "الموقع ممتاز وقريب من الخدمات", "الخدمة سيئة جدا والموظف بطيء", "الـ breakfast كان ممتاز and the staff رائعين"


class StubPipeline:
    """Keyword rules instead of the neural models: one SERVICE / LOCATION opinion per matching sentence."""

    def __init__(self):
        self.seen = []

    def analyze(self, sentences):
        self.seen += sentences
        return [{"sentence": s, "opinions": [
            {"category": c, "aspect": rt.CAT2ASPECT[c], "polarity": pol, "confidence": 0.9, "p_aspect": 0.95,
             "p_polarity": 0.95, "spans": [], "targets": [word]}
            for word, c, pol in [("الخدمة", "SERVICE#GENERAL", "negative"), ("الموقع", "LOCATION#GENERAL", "positive"),
                                 ("breakfast", "FOOD_DRINKS#QUALITY", "positive")] if word in s]} for s in sentences]


class StubEncoder:
    def encode(self, texts, **kwargs):
        vectors = np.array([[len(t), t.count("ا") + 1.0] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def frame(columns):
    return pd.DataFrame(columns, dtype=object, index=range(2, 2 + len(next(iter(columns.values())))))


@pytest.fixture
def run():
    """Analyse a frame in a session that is closed after the test."""
    session = up.UploadSession()

    def go(df, *args, pipeline=None, **kwargs):
        prepared = up.prepare_reviews(df, *args, **kwargs)
        return session.run(prepared, pipeline or StubPipeline(), StubEncoder(), "note")
    go.session = session
    yield go
    session.close()


# ---------------- reading files ----------------
@pytest.mark.parametrize("encoding, name", [("utf-8", "utf-8"), ("utf-8-sig", "utf-8"), ("cp1256", "cp1256"),
                                            ("utf-16", "utf-16")])
def test_csv_encodings(encoding, name):
    rows, found = up.parse_file(f"review,rating\n{GOOD},5\n".encode(encoding), "a.csv")
    assert found == name and rows == [["review", "rating"], [GOOD, "5"]]


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_csv_delimiters_and_quotes(delimiter):
    text = f'review{delimiter}rating\n"{GOOD}{delimiter}\nو{BAD}"{delimiter}5\n'
    rows, _ = up.parse_file(text.encode(), "a.csv")
    assert rows[1] == [f"{GOOD}{delimiter}\nو{BAD}", "5"]


def test_single_column_csv_keeps_commas():
    rows, _ = up.parse_file(f"review\n{GOOD}, {BAD}\n".encode(), "a.csv")
    assert rows[1] == [f"{GOOD}, {BAD}"]


def test_xlsx_types_and_row_numbers():
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    for row in [["التعليق", "التقييم", "التاريخ"], [GOOD, 5, datetime(2026, 1, 2)], [None, None, None], [BAD, 1.5, "x"]]:
        sheet.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    rows, _ = up.parse_file(buffer.getvalue(), "a.XLSX")
    assert rows[1] == [GOOD, "5", "2026-01-02"] and rows[3] == [BAD, "1.5", "x"]
    prepared = up.prepare_reviews(up.build_frame(rows), "التعليق")
    assert prepared.reviews.row_number.tolist() == [2, 4]   # the row numbers the user sees in Excel


@pytest.mark.parametrize("data, name, message", [
    (b"x", "a.xls", "XLSX"), (b"", "a.csv", "فاضي"), (b"\n\n", "a.csv", "فاضي"), (b"not a zip", "a.xlsx", "XLSX"),
    (b"a\x00b", "a.csv", "CSV"), ((GOOD * 5).encode() + b"\xff", "a.csv", "تالفة"),
])
def test_unreadable_files(data, name, message):
    with pytest.raises(up.UploadError, match=message):
        up.parse_file(data, name)


def test_file_size_limit(monkeypatch):
    monkeypatch.setattr(up, "MAX_FILE_MB", 0)
    with pytest.raises(up.UploadError, match="أكبر"):
        up.parse_file(b"abc", "a.csv")


# ---------------- header and columns ----------------
def test_build_frame_headers():
    df = up.build_frame([["review", "", "review"], [GOOD, "x"]])
    assert list(df.columns) == ["review", "عمود 2", "review (2)"] and df.index.tolist() == [2]
    assert df.iloc[0].tolist() == [GOOD, "x", ""]
    df = up.build_frame([[GOOD], [BAD]], has_header=False)
    assert list(df.columns) == ["عمود 1"] and df.index.tolist() == [1, 2]


def test_build_frame_errors():
    with pytest.raises(up.UploadError, match="الصف رقم 3"):     # unquoted comma inside a review
        up.build_frame([["review", "rating"], [GOOD, "5"], ["a", "b", "5"]])
    with pytest.raises(up.UploadError, match="من غير أي ريفيوهات"):
        up.build_frame([["review"]])
    with pytest.raises(up.UploadError, match="أول سطر فاضي"):
        up.build_frame([["", ""], [GOOD, "5"]])


def test_guess_columns_english_and_arabic():
    english = frame({"review_id": ["1", "2"], "hotel": ["أ", "ب"], "rating": ["5", "1"], "date": ["2026-01-01"] * 2,
                     "review": [GOOD, BAD]})
    assert up.guess_columns(english) == {"text": "review", "entity": "hotel", "rating": "rating", "date": "date"}
    arabic = frame({"الفرع": ["المعادي", "الدقي"], "التعليق": [GOOD, BAD], "التقييم": ["٥", "1/5"], "التاريخ": ["1/1", ""]})
    assert up.guess_columns(arabic) == {"text": "التعليق", "entity": "الفرع", "rating": "التقييم", "date": "التاريخ"}
    for name in ("Café", "cafe name", "اسم الكافيه", "المقهى"):
        assert up.guess_columns(frame({name: ["أ", "ب"], "التعليق": [GOOD, BAD]}))["entity"] == name


def test_guess_columns_uses_content_not_only_names():
    # "التقييم" holds the review text here, so it is the text column and not a rating.
    assert up.guess_columns(frame({"id": ["1", "2"], "التقييم": [GOOD, BAD]})) == \
        {"text": "التقييم", "entity": None, "rating": None, "date": None}
    assert up.guess_columns(frame({"a": ["x"], "b": ["1"]}))["text"] is None


@pytest.mark.parametrize("value, expected", [("4", 4), ("٤", 4), ("4,5", 4.5), ("4/5", 4), ("5 نجوم", 5), ("", None),
                                             ("ممتاز", None), ("2026-01-01", None)])
def test_parse_rating(value, expected):
    assert up.parse_rating(value) == expected


# ---------------- validation ----------------
def test_prepare_counts_every_skipped_row():
    df = frame({"t": [GOOD, "", "great hotel", GOOD, MIXED, "ممتاز", "ممتاز", BAD], "r": ["5", "", "", "5", "x", "", "", "1"]})
    prepared = up.prepare_reviews(df, "t", rating_col="r")
    assert prepared.counts == {"total": 8, "empty": 1, "no_arabic": 1, "duplicate": 1, "over_limit": 0, "analysed": 5}
    assert prepared.reviews.row_number.tolist() == [2, 6, 7, 8, 9]   # short repeated texts are different customers
    assert len(prepared.warnings) == 1 and "تقييم" in prepared.warnings[0]


def test_same_text_for_two_branches_is_not_a_duplicate():
    df = frame({"t": [GOOD, GOOD], "e": ["أ", "ب"]})
    assert up.prepare_reviews(df, "t").counts["duplicate"] == 1
    assert up.prepare_reviews(df, "t", "e").counts["duplicate"] == 0


def test_row_limit():
    df = frame({"t": ["", *(f"{GOOD} رقم {i}" for i in range(10))]})
    prepared = up.prepare_reviews(df, "t", limit=3)
    assert prepared.counts["analysed"] == 3 and prepared.counts["over_limit"] == 7 and prepared.counts["empty"] == 1
    assert up.prepare_reviews(df, "t").counts["analysed"] == 10


@pytest.mark.parametrize("values, message", [(["", " "], "فاضي"), (["good", "bad"], "مفيش نص عربي"),
                                             (["????? ???? ??", "???"], "علامات استفهام")])
def test_zero_valid_rows(values, message):
    with pytest.raises(up.UploadError, match=message):
        up.prepare_reviews(frame({"t": values}), "t")


def test_wrong_column_choices():
    df = frame({"t": [GOOD], "e": ["أ"]})
    for args in [(None,), ("missing",), ("t", "t"), ("t", "e", "e"), ("t", "missing")]:
        with pytest.raises(up.UploadError):
            up.prepare_reviews(df, *args)


# ---------------- analysis ----------------
@pytest.mark.skipif(not DB.exists(), reason="the Arabic hotel reviews (HARD) are not in the public repository")
def test_schema_equals_the_corpus_schema():
    def statements(con):
        return [" ".join(r[0].split()) for r in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name")]
    mine = sqlite3.connect(":memory:")
    mine.executescript(up.SCHEMA)
    corpus = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    assert statements(mine) == statements(corpus)
    corpus.close()


@pytest.mark.skipif(not DB.exists(), reason="the Arabic hotel reviews (HARD) are not in the public repository")
def test_same_rows_as_the_corpus_database(run):
    """A real hotel through the upload path, with the saved model output, gives the rows the notebook saved."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    hotel_id = con.execute("SELECT hotel_id FROM hotels WHERE name = 'فندق دار النعيم'").fetchone()[0]
    reviews = pd.read_sql("SELECT review_id, body, rating FROM reviews WHERE hotel_id = ? ORDER BY rowid", con, params=(hotel_id,))
    saved = {t: pd.read_sql(f"SELECT * FROM {t} WHERE hotel_id = ? ORDER BY rowid", con, params=(hotel_id,))
             for t in ["sentences", "category_opinions", "aspect_opinions", "opinion_targets"]}
    con.close()
    opinions = {}
    for r in saved["category_opinions"].to_dict("records"):
        opinions.setdefault(r["sentence_id"], []).append({**r, "targets": r["targets"].split(" | ") if r["targets"] else []})
    # reviews come back sorted by id; put them in the order in which the corpus job analysed them
    position = {rid: i for i, rid in enumerate(dict.fromkeys(saved["sentences"].review_id))}
    reviews = reviews.sort_values("review_id", key=lambda ids: ids.map(position).fillna(len(position)), kind="stable")
    order = iter(saved["sentences"].sentence_id)

    class Replay:
        def analyze(self, sentences):
            return [{"sentence": s, "opinions": opinions.get(next(order), [])} for s in sentences]

    df = pd.DataFrame({"t": reviews.body.astype(object), "r": reviews.rating.astype(str)}).set_axis(reviews.review_id)
    df["unique"] = [str(i) for i in reviews.review_id]     # keeps repeated reviews, as the corpus did
    result = run(df, "t", None, "r", "unique", pipeline=Replay())
    for table, expected in saved.items():
        got = pd.read_sql(f"SELECT * FROM {table} ORDER BY rowid", result.tools.con)
        drop = [c for c in ("hotel_id", "opinion_id") if c in expected]
        pd.testing.assert_frame_equal(got.drop(columns=drop), expected.drop(columns=drop), check_dtype=False)


def test_analysis_dashboard_and_placeholders(run):
    pipeline = StubPipeline()
    df = frame({"t": [BAD, f"{BAD}. {GOOD}", "لا يوجد", MIXED], "e": ["أ", "أ", "أ", "ب"], "r": ["1", "3", "", "5"]})
    result = run(df, "t", "e", "r", pipeline=pipeline)
    assert result.counts == {"sentences": 4, "placeholders_skipped": 1, "opinions": 4, "hidden_opinions": 0,
                             "english_sentences": 0}
    assert "لا يوجد" not in pipeline.seen and up.entity_names(result) == ["أ", "ب"]
    data = up.dashboard_data(result, "أ")
    assert data["summary"]["n_reviews"] == 3 and data["top_aspect"] == "SERVICE"
    assert data["complaints"] == [{"aspect": "SERVICE", "target": "الخدمة", "count": 2, "example_review_id": 2, "example": BAD}]
    assert {q["row"] for q in data["quotes"]} == {2, 3} and all("<review>" not in q["text"] for q in data["quotes"])
    happy = up.dashboard_data(result, "ب")
    assert happy["top_aspect"] is None and happy["complaints"] == [] and happy["quotes"] == []


def test_progress_reaches_the_end_with_a_measured_eta():
    steps, session = [], up.UploadSession()
    prepared = up.prepare_reviews(frame({"t": [f"{GOOD} {i}" for i in range(70)]}), "t")
    session.run(prepared, StubPipeline(), StubEncoder(), "note", lambda fraction, text: steps.append((fraction, text)))
    session.close()
    fractions = [f for f, _ in steps]
    assert fractions == sorted(fractions) and fractions[0] == 0 and fractions[-1] == pytest.approx(1)
    eta = up.Eta()
    eta.start = time.perf_counter() - 10
    assert "10 ثانية" in eta.text(50, 100) and "دقيقة" in eta.text(5, 100) and "10" not in eta.text(0, 100)


def test_nothing_to_analyse(run):
    with pytest.raises(up.UploadError, match="لا يوجد"):
        run(frame({"t": ["لا يوجد", "لا شيء"]}), "t")
    with pytest.raises(up.UploadError, match="ملقاش"):
        run(frame({"t": ["كلام عام"]}), "t")
    assert run.session.analysis is None and run.session._folders == []


# ---------------- business types ----------------
class RoomsPipeline:
    """One sentence with a food, a room and a general opinion."""

    def analyze(self, sentences):
        return [{"sentence": s, "opinions": [
            {"category": c, "aspect": rt.CAT2ASPECT[c], "polarity": "negative", "confidence": 0.9, "p_aspect": 0.9,
             "p_polarity": 0.9, "spans": [], "targets": ["x"]}
            for c in ("FOOD_DRINKS#QUALITY", "ROOMS#QUALITY", "HOTEL#GENERAL")]} for s in sentences]


@pytest.mark.parametrize("business, shown, hidden, general", [
    ("hotel", {"FOOD_DRINKS", "ROOMS", "HOTEL"}, 0, "الفندق عموما"),
    ("restaurant", {"FOOD_DRINKS", "HOTEL"}, 1, "المطعم عموما"),
    ("cafe", {"FOOD_DRINKS", "HOTEL"}, 1, "الكافيه عموما"),
    ("clinic", {"ROOMS", "HOTEL"}, 1, "العيادة عموما")])
def test_business_type_labels_and_hidden_aspects(run, business, shown, hidden, general):
    result = run(frame({"t": [BAD]}), "t", business=business, pipeline=RoomsPipeline())
    out = up.export_rows(result)
    assert set(out.aspect) == shown and result.counts["hidden_opinions"] == hidden
    assert {a["aspect"] for a in up.dashboard_data(result, up.DEFAULT_ENTITY)["summary"]["aspects"]} == shown
    assert out.set_index("aspect").aspect_ar["HOTEL"] == general


def test_business_types_are_valid():
    for b in up.BUSINESSES.values():
        assert set(b.labels) | set(b.hidden) <= set(rt.ASPECTS)
        assert len({b.label(a) for a in rt.ASPECTS}) == len(rt.ASPECTS)   # equal labels would merge chart bars
    assert [k for k, b in up.BUSINESSES.items() if b.measured] == ["hotel"]
    assert [k for k, b in up.BUSINESSES.items() if b.english] == ["restaurant", "cafe"]
    assert [k for k, b in up.BUSINESSES.items() if b.english_measured] == ["restaurant"]
    with pytest.raises(up.UploadError, match="نوع البيزنس"):
        up.prepare_reviews(frame({"t": [BAD]}), "t", business="bank")


# ---------------- export ----------------
def test_export_schema_and_content(run):
    df = frame({"t": [f"{BAD}. {GOOD}", f"={GOOD}"], "e": ["أ", "+ب"], "r": ["2", ""], "d": ["2026-01-01", ""]})
    result = run(df, "t", "e", "r", "d")
    data = up.export_csv(result)
    assert data.startswith(b"\xef\xbb\xbf")
    out = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    assert list(out.columns) == up.EXPORT_COLUMNS and len(out) == result.counts["opinions"] == 3
    first = out.iloc[0]
    assert (first.row_number, first.entity, first.date, first.aspect, first.polarity, first.polarity_ar) == \
        ("2", "أ", "2026-01-01", "SERVICE", "negative", "سلبي") and float(first.rating) == 2
    assert out.iloc[2].sentence == f"'={GOOD}" and out.iloc[2].entity == "'+ب"   # no formula injection


# ---------------- privacy ----------------
def test_temporary_data_is_deleted(run, capsys):
    result = run(frame({"t": [BAD]}), "t")
    folder = Path(run.session._folders[0])
    assert (folder / "uploaded.sqlite").exists() and result.tools.con
    assert not list(folder.glob("*.npy"))
    run.session.close()
    assert not folder.exists() and run.session.rows is None and run.session.analysis is None
    printed = capsys.readouterr()
    assert BAD not in printed.out + printed.err


def test_session_closed_during_analysis_keeps_nothing():
    session = up.UploadSession()

    class ClosingPipeline(StubPipeline):
        def analyze(self, sentences):
            session.closed = True
            return super().analyze(sentences)

    with pytest.raises(up.UploadError, match="اتقفلت"):
        session.run(up.prepare_reviews(frame({"t": [BAD]}), "t"), ClosingPipeline(), StubEncoder(), "note")
    assert session.analysis is None and session._folders == []


def test_session_store():
    store = up.SessionStore(max_idle=100)
    a, b = store.start("a"), store.start("b")
    a.rows = [["x"]]
    assert store.get("a") is a and store.start("a") is not a and a.closed and a.rows is None
    b.last_used -= 1000
    store.start("c")
    assert b.closed
    store.end("c")
    with pytest.raises(up.UploadError):
        store.get("c")
    store.end_all()


def test_leftovers_of_a_killed_run_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(up.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(up.psutil, "pid_exists", lambda pid: pid == os.getpid())
    dead = tmp_path / f"{up.TEMP_PREFIX}999999_abc"
    dead.mkdir()
    (dead / "uploaded.sqlite").write_text("x")
    alive = Path(up.UploadSession().new_folder())
    up.remove_stale_folders()
    assert not dead.exists() and alive.exists()
