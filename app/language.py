"""Deterministic language detection per sentence: Arabic, English, or Arabic in Latin letters ("franco").

No model and no dependency. Latin text that is not franco is called English, so French or German would be too.
"""
import re

import runtime as rt

ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
WORD_RE = re.compile(r"[a-z0-9']+")
# Common Egyptian / Gulf words in Latin letters that are not ordinary English words.
FRANCO_WORDS = frozenset("""el elly elli wel fel bel akl kan kanet helw helwa 7elw kwayes kwayesa kwais mesh msh mosh awy
awi gedan geddan giddan bas bss kol kolo fe feh fih mafish mafeesh ana enta ento ehna howa heya da di dah leh leih ezay
keda kda ya3ni yaani makan sa3a wa7ed wa7da shokran shukran habibi wallah wallahi zay zayy raw3a gamil gameel gamila
wehesh we7esh ghali ghaly nedeef ndeef nedif moz3ig mozeeg zeft khales 5ales kaman lazem momtaz momtaza ta7fa
""".split())
ENGLISH_WORDS = frozenset("""the a an and or but is are was were be been it this that these those i we you they he she my our
your their to of in on at for from with not no very so too good bad great nice food service staff place price room clean
""".split())
# 2, 3, 5, 7, 8, 9 stand for Arabic sounds inside a word ("ba3d", "7elw"); "3rd", "2pm" and "5min" are not franco.
DIGIT_WORD_RE = re.compile(r"[a-z]+[235789][a-z]+|[37][aeiou]?[a-z]{2,}")
NUMBER_UNIT_RE = re.compile(r"\d+(?:st|nd|rd|th|am|pm|min|mins|minutes?|hours?|hrs?|days?|nights?|stars?|km|kg|x)")


def is_franco(sentence):
    words = WORD_RE.findall(sentence.lower())
    franco = sum(w in FRANCO_WORDS or bool(DIGIT_WORD_RE.fullmatch(w) and not NUMBER_UNIT_RE.fullmatch(w)) for w in words)
    return franco > sum(w in ENGLISH_WORDS for w in words) and 3 * franco >= len(words)


def detect_language(sentence):
    """-> "arabic", "english", "franco", or None when there are no Arabic or Latin letters. The majority script wins."""
    arabic, latin = len(ARABIC_LETTER_RE.findall(sentence)), len(LATIN_LETTER_RE.findall(sentence))
    if not arabic and not latin:
        return None
    if arabic >= latin:
        return "arabic"
    return "franco" if is_franco(sentence) else "english"


def has_arabic(sentence):
    """The same test as rt.split_sentences."""
    return bool(re.search(r"[\u0600-\u06FF]", sentence))


def sentences_to_analyse(text, english=False):
    """rt.split_sentences, plus the English sentences in their place when the English models may be used."""
    if not english:
        return rt.split_sentences(text)
    parts = [rt.clean_light(p) for p in rt.SENT_BOUNDARY_RE.split(str(text))]
    return [p for p in parts if len(p) >= 2 and (has_arabic(p) or detect_language(p) == "english")]


def sentences_without_arabic(text):
    """The sentences rt.split_sentences drops, as [(sentence, language)]. Fragments under two letters are ignored."""
    parts = [rt.clean_light(p) for p in rt.SENT_BOUNDARY_RE.split(str(text))]
    return [(p, detect_language(p)) for p in parts
            if len(LATIN_LETTER_RE.findall(p)) >= 2 and not has_arabic(p)]
