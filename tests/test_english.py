"""Tests of the English path (restaurants and cafés): routing, upload rules and span decoding. The real models are not loaded."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests"))
import english  # noqa: E402
import language as lang  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402
from test_upload import BAD, GOOD, StubEncoder, StubPipeline  # noqa: E402

FOOD, SERVICE, FRANCO = "The food was great.", "Service was slow!", "el akl kan helw awy"


class EnglishStub(StubPipeline):
    def analyze(self, sentences):
        self.seen += sentences
        return [{"sentence": s, "opinions": [
            {"category": c, "aspect": rt.CAT2ASPECT[c], "polarity": pol, "confidence": 0.9, "p_aspect": 0.95,
             "p_polarity": 0.95, "spans": [], "targets": [word]}
            for word, c, pol in [("Service", "SERVICE#GENERAL", "negative"), ("service", "SERVICE#GENERAL", "negative"),
                                 ("food", "FOOD_DRINKS#QUALITY", "positive")] if word in s]} for s in sentences]


def frame(**columns):
    return pd.DataFrame(columns, dtype=object, index=range(2, 2 + len(next(iter(columns.values())))))


@pytest.fixture
def analyse():
    session = up.UploadSession()
    arabic = StubPipeline()
    router = english.Router(lambda: arabic, english.OnDemand(EnglishStub))

    def go(texts, business="restaurant"):
        prepared = up.prepare_reviews(frame(t=texts), "t", business=business, english=True)
        return session.run(prepared, router, StubEncoder(), "note")
    go.router = router
    yield go
    session.close()


def test_sentences_keep_their_order_and_franco_is_dropped():
    text = f"{BAD}. {FOOD} {FRANCO}. {SERVICE} 10/10 👍"
    assert lang.sentences_to_analyse(text, english=True) == [f"{BAD}.", FOOD, SERVICE]
    assert lang.sentences_to_analyse(text) == rt.split_sentences(text) == [f"{BAD}."]


def test_router_keeps_order_and_loads_english_only_when_needed():
    loads, arabic = [], StubPipeline()
    router = english.Router(lambda: arabic, english.OnDemand(lambda: loads.append(1) or EnglishStub()))
    mixed = "الـ breakfast was good and the staff too"      # any Arabic letter: the Arabic models, as before
    router.analyze([GOOD, mixed])
    assert not loads and arabic.seen == [GOOD, mixed]
    assert [r["sentence"] for r in router.analyze([FOOD, GOOD, SERVICE])] == [FOOD, GOOD, SERVICE]
    router.analyze([FOOD])
    assert len(loads) == 1 and router.english().seen == [FOOD, SERVICE, FOOD]


@pytest.mark.parametrize("business", ["restaurant", "cafe"])
def test_restaurant_and_cafe_uploads_use_both_languages(analyse, business):
    result = analyse([f"{BAD}. {FOOD}", SERVICE, "Bad service again", FRANCO], business)
    assert result.counts["sentences"] == 4 and result.counts["english_sentences"] == 3
    assert result.prepared.skipped_languages == {"english": 0, "franco": 1}
    out = up.export_rows(result, "en")
    assert out.language.tolist() == ["arabic", "english", "english", "english"]
    complaints = {c["target"]: c["count"] for c in up.dashboard_data(result, str(up.DEFAULT_ENTITY))["complaints"]}
    assert complaints == {"الخدمة": 1, "service": 2}        # "Service" and "service" are one complaint


@pytest.mark.parametrize("business", ["hotel", "clinic"])
def test_other_businesses_never_reach_the_english_models(analyse, business):
    result = analyse([f"{BAD}. {FOOD}", SERVICE], business)
    assert analyse.router.english._pipeline is None and result.counts["english_sentences"] == 0
    assert result.prepared.skipped_languages == {"english": 2, "franco": 0}
    with pytest.raises(up.UploadError, match="للمطاعم والكافيهات بس") as error:
        analyse([FOOD, SERVICE], business)
    assert "restaurants and cafés only" in error.value.text.en


def test_without_the_weights_nothing_changes(tmp_path):
    assert not english.available(tmp_path)
    prepared = up.prepare_reviews(frame(t=[GOOD, FOOD]), "t", business="restaurant")
    assert not prepared.english and prepared.counts["analysed"] == 1 and prepared.skipped_languages["english"] == 1
    with pytest.raises(up.UploadError, match="لسه مش مدعومين"):
        up.prepare_reviews(frame(t=[FOOD]), "t", business="restaurant")


def test_franco_only_restaurant_file():
    with pytest.raises(up.UploadError, match="العربي بحروف إنجليزي"):
        up.prepare_reviews(frame(t=[FRANCO]), "t", business="restaurant", english=True)


def test_guess_columns_for_english_files():
    df = frame(id=["1", "2"], branch=["فرع أ", "فرع ب"], city=["New York", "Cairo"], review=[FOOD, SERVICE])
    assert up.guess_columns(df, english=True)["text"] == "review" and up.guess_columns(df, english=True)["entity"] == "branch"
    assert up.guess_columns(frame(a=["1"], b=["The pasta was cold and bland"]), english=True)["text"] == "b"
    assert up.guess_columns(frame(a=["1"], city=["Cairo"]), english=True)["text"] is None
    arabic = frame(notes=["Paid by card at the desk"] * 2, x=[GOOD, BAD])
    assert up.guess_columns(arabic, english=True) == up.guess_columns(arabic)      # Arabic files are guessed as before


def test_spans_drop_the_space_inside_a_token():
    text = "the staff was rude"      # DeBERTa-style offsets include the space before the word
    assert english.decode_spans([0, 0, 1, 0, 0, 0], [(0, 0), (0, 3), (3, 9), (9, 13), (13, 18), (0, 0)],
                                [None, 0, 0, 0, 0, None], text) == [(4, 9)]


def test_every_category_has_an_english_description():
    assert len({english.describe(c) for c in rt.CATEGORIES}) == len(rt.CATEGORIES) == 34
