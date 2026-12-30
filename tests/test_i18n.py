"""Tests of the two interface languages (app/i18n.py). No models."""
import os
import re
import string
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import i18n  # noqa: E402
import runtime as rt  # noqa: E402
import upload as up  # noqa: E402

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
BILINGUAL = {**i18n.TEXT, **{f"aspect {a}": v for a, v in i18n.ASPECT.items()}, **i18n.POLARITY,
             **{f"{k} name": b.name for k, b in up.BUSINESSES.items()},
             **{f"{k} {a}": b.label(a) for k, b in up.BUSINESSES.items() for a in rt.ASPECTS}}


def fields(text):
    return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name)


@pytest.mark.parametrize("key", BILINGUAL)
def test_every_text_has_both_languages(key):
    text = BILINGUAL[key]
    assert text and text.en and not ARABIC_RE.search(text.en) and fields(text) == fields(text.en)
    assert ARABIC_RE.search(text) or key == "comma"


def test_every_key_used_by_the_app_exists():
    source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")
    used = set(re.findall(r"""\b(?:t|bi|user_error)\(["'](\w+)["']""", source))
    used |= set(re.findall(r"""(?:label|value)="(\w+)"\)""", source)) - {"hotel"}
    assert len(used) > 50 and used <= set(i18n.TEXT)


def test_translation_of_values_inside_a_text():
    message = i18n.bi("fix_first", aspect=i18n.ASPECT["SERVICE"])
    assert i18n.tr(message, "en") == "Fix first: Service" and i18n.tr(message, "ar") == "أول حاجة تتصلح: الخدمة"
    assert i18n.tr("اسم من الملف", "en") == "اسم من الملف"     # content is never translated


def test_upload_errors_are_bilingual():
    with pytest.raises(up.UploadError) as error:
        up.parse_file(b"", "a.csv")
    assert str(error.value) == "الملف فاضي." and error.value.text.en == "The file is empty."
    calls = re.findall(r"raise UploadError\((.*?)\)(?: from None)?\n", (ROOT / "app" / "upload.py").read_text(encoding="utf-8"), re.S)
    assert len(calls) > 20 and all(re.search(r"[A-Za-z]{3,} [a-z]+", c) for c in calls)


def test_placeholder_entity_follows_the_language():
    assert up.entity_label(str(up.DEFAULT_ENTITY), "en") == "All reviews"
    assert up.entity_label("فرع المعادي", "en") == "فرع المعادي"
