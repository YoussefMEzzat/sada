"""Sentences that praise one thing and criticise another: polarity from the clause that holds the aspect's target word.

The sentence is split at contrast words. An aspect whose target words are all inside one clause gets its polarity from
that clause, if another aspect has a target word in a different clause. Everything else keeps the whole-sentence
polarity: aspects without target words, targets in several clauses, and "the room was clean but simple", where both
halves are about the same thing and only together give the opinion. Only positive <-> negative changes are accepted: that
is the error this rule is for, and on dev the changes from or to neutral were mostly wrong.
No model is retrained and aspects and target words do not change. Measurements: docs/WEEK2_RESULTS.md.
"""
import re

import runtime as rt

MIN_WORDS = 2     # a shorter clause ("... but no") says too little to be classified alone
CONTRAST_RE = re.compile(r"""
    (?<!nothing\s)(?<!anything\s)(?<!all\s)\bbut\b(?!\s+also\b)
  | \bhowever\b | \balthough\b
  | (?<!\ba\s)(?<!worth\s)\bwhile\b
  | (?<!not\s)(?<!n't\s)(?<!have\s)(?<!has\s)(?<!had\s)(?<!as\s)\byet\b(?!\s+(?:another|to)\b)
  | (?<!\w)و?لكن(?:ه|ها|هم|ني|نا|ّ)?(?!\w)
  | (?<!\w)(?<!مش\s)و?بس(?!\w)
  | (?<!\w)و?بينما(?!\w)
  | (?<!\w)[إا]لا\s+[أإا]ن(?:ه|ها|هم|ني|نا)?(?!\w)
""", re.I | re.X)
OPENERS = ("although", "while", "بينما")     # "Although A, B": the clauses meet at the comma
COMMA_RE = re.compile(r"[,،]")


def split_clauses(sentence):
    """-> [(start, end), ...] covering the sentence; one item when there is no usable contrast word."""
    cuts = []
    for m in CONTRAST_RE.finditer(sentence):
        at = m.start()
        if not re.search(r"\w", sentence[:at]):
            comma = COMMA_RE.search(sentence, m.end()) if m.group().lower() in OPENERS else None
            if not comma:
                continue
            at = comma.end()
        cuts.append(at)
    spans, start = [], 0
    for end in [*sorted(set(cuts)), len(sentence)]:
        if len(re.findall(r"\w+", CONTRAST_RE.sub(" ", sentence[start:end]))) >= MIN_WORDS:
            spans.append((start, end))
            start = end
    if spans:       # a short tail stays with the clause before it
        spans[-1] = (spans[-1][0], len(sentence))
    return spans or [(0, len(sentence))]


def clause_of(sentence, targets, other_targets):
    """The clause text that holds every target span, or None when the whole sentence should be used.
    other_targets: the target spans of the other aspects in the sentence."""
    clauses = split_clauses(sentence)
    if len(clauses) < 2 or not targets:
        return None

    def homes(spans):
        return {next((i for i, (s, e) in enumerate(clauses) if s <= a and b <= e), None) for a, b in spans} - {None}

    home = homes(targets)
    if len(home) != 1 or not homes(other_targets) - home:
        return None
    s, e = clauses[home.pop()]
    return sentence[s:e].strip()


def accept(before, after):
    """Polarity indices -> the one to use."""
    return after if "neutral" not in (rt.POLARITIES[before], rt.POLARITIES[after]) else before


def refine_polarity(pipeline, results):
    """Reclassify the opinions of pipeline.analyze() that have a clause of their own. Returns new results."""
    jobs = [(i, j, clause) for i, r in enumerate(results) for j, o in enumerate(r["opinions"])
            if (clause := clause_of(r["sentence"], o["spans"], [
                s for other in r["opinions"] if other["aspect"] != o["aspect"] for s in other["spans"]]))]
    if not jobs:
        return results
    results = [{**r, "opinions": [dict(o) for o in r["opinions"]]} for r in results]
    probs = pipeline.sentiment([c for *_, c in jobs], [results[i]["opinions"][j]["category"] for i, j, _ in jobs])
    for (i, j, _), p in zip(jobs, probs, strict=True):
        opinion, k = results[i]["opinions"][j], int(p.argmax())
        if accept(rt.POLARITIES.index(opinion["polarity"]), k) != k:
            continue
        opinion.update(polarity=rt.POLARITIES[k], p_polarity=round(float(p[k]), 3),
                       confidence=round(opinion["p_aspect"] * float(p[k]), 3))
    return results
