"""Scoring of free-form and multiple-choice benchmarks.

``match_answer`` judges one free-form answer (LRS-VQA, LRS-GRO): an exact match
after normalisation, then - for count questions only - a numeric match, then a
WordNet synonym match. ``parse_choice`` extracts the chosen letter from a
multiple-choice answer (MME). Both scorers aggregate the per-record verdicts into
per-category accuracies, ``OA`` (overall accuracy) and ``AA`` (unweighted mean of
the per-category accuracies); free-form records may additionally carry a ``type``
(global / region / object), for which the same numbers and a ``type_macro`` mean
are reported.

Two third-party dependencies are optional. ``nltk`` with its WordNet corpus enables
synonym matching, ``word2number`` enables number words such as "twenty one". A
missing dependency only disables the step that needs it; importing this module
never raises.
"""

import re


def _load_wordnet():
    """Return the WordNet reader, or ``None`` when nltk or its corpus is unusable.

    ``nltk.corpus.wordnet`` is a lazy loader: importing it succeeds even when the
    corpus was never downloaded. The corpus only counts as available when a query
    actually reads it, hence the probe query.
    """
    try:
        from nltk.corpus import wordnet

        wordnet.synsets("entity")
    except Exception:
        return None
    return wordnet


def _load_word_to_num():
    """Return ``word2number``'s converter, or ``None`` when the package is missing."""
    try:
        from word2number.w2n import word_to_num
    except Exception:
        return None
    return word_to_num


_WORDNET = _load_wordnet()
_WORD_TO_NUM = _load_word_to_num()

#: Letters accepted by ``parse_choice``, in the order the patterns are tried.
_CHOICE_PATTERNS = (r"\(([A-E])\)", r"\(([A-H])\)", r"\b([A-H])\b")


def normalize_answer(answer):
    """Lower-case, strip, and drop a trailing run of ``. , ! ? ; :``.

    Returns ``""`` for an empty or ``None`` input.
    """
    if not answer:
        return ""
    return re.sub(r"[.,!?;:]+$", "", answer.strip().lower())


def parse_choice(text):
    """Return the chosen letter of a multiple-choice answer, or ``None``.

    The patterns are tried in order of decreasing certainty: a bracketed letter in
    the usual range A-E first, then any bracketed letter up to H, then any
    stand-alone letter up to H.
    """
    if not text:
        return None
    for pattern in _CHOICE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def match_answer(gt, pred, category="", question_id=""):
    """Judge a free-form answer; returns ``(correct, match_type)``.

    The first of the following steps that applies decides: exact match after
    normalisation, numeric equality (count questions only), WordNet synonym, else
    incorrect.
    """
    g = normalize_answer(gt)
    p = normalize_answer(pred)
    if g == p:
        return True, "exact"

    if _is_count_question(category, question_id):
        g_num = _to_number(g)
        p_num = _to_number(p)
        if g_num is not None and p_num is not None and g_num == p_num:
            return True, "number"

    if _WORDNET is not None and _is_synonym(g, p):
        return True, "synonym"
    return False, "incorrect"


def score_free_form(records):
    """Score free-form records.

    Each record is a dict with ``question_id``, ``category``, ``ground_truth``
    and ``predicted_answer``; ``status`` (skipped when present and not ``"ok"``)
    and ``type`` (``"global"`` / ``"region"`` / ``"object"``, LRS-GRO) are
    optional.

    Returns overall counts and accuracies in percent, per-category and (when any
    record has a ``type``) per-type breakdowns, and the match-type counts.
    """
    per_category = {}
    per_type = {}
    match_types = {"exact": 0, "number": 0, "synonym": 0, "incorrect": 0}
    n = n_correct = 0

    for record in records:
        if "status" in record and record["status"] != "ok":
            continue
        category = record["category"]
        correct, match_type = match_answer(
            record["ground_truth"],
            record.get("predicted_answer") or "",
            category,
            record["question_id"],
        )

        n += 1
        n_correct += correct
        match_types[match_type] += 1
        _tally(per_category, category, correct)

        record_type = record.get("type")
        if record_type:
            _tally(per_type, record_type, correct)

    result = {
        "n": n,
        "n_correct": n_correct,
        "OA": 100.0 * n_correct / n if n else 0.0,
        "AA": _macro(per_category),
        "per_category": per_category,
        "match_types": match_types,
    }
    if per_type:
        result["per_type"] = per_type
        result["type_macro"] = _macro(per_type)
    return result


def score_multiple_choice(records):
    """Score multiple-choice records: correct when the parsed letter equals the ground truth.

    Each record carries either ``parsed_choice`` (a letter or ``None``) or a
    free-text ``answer`` that is parsed here. Same aggregation as
    ``score_free_form``, without match types and without types.
    """
    per_category = {}
    n = n_correct = 0

    for record in records:
        if "status" in record and record["status"] != "ok":
            continue
        if "parsed_choice" in record:
            parsed = record["parsed_choice"]
        else:
            parsed = parse_choice(record.get("answer"))

        correct = parsed == record["ground_truth"]
        n += 1
        n_correct += correct
        _tally(per_category, record["category"], correct)

    return {
        "n": n,
        "n_correct": n_correct,
        "OA": 100.0 * n_correct / n if n else 0.0,
        "AA": _macro(per_category),
        "per_category": per_category,
    }


def _is_count_question(category, question_id):
    """A count question is flagged by its category ("count") or its id ("COUNT")."""
    return "count" in str(category).lower() or "COUNT" in str(question_id).upper()


def _to_number(text):
    """The number denoted by a normalised answer, or ``None`` when it denotes none.

    A plain integer is accepted with one leading minus sign. Number words are
    delegated to ``word2number`` when it is installed; a failed conversion (or a
    missing package) means "no number".
    """
    body = text[1:] if text.startswith("-") else text
    if body.isdigit():
        return int(text)
    if _WORD_TO_NUM is None:
        return None
    try:
        return _WORD_TO_NUM(text)
    except Exception:
        return None


def _derivational_names(synsets):
    """Lower-cased names of the lemmas derivationally related to ``synsets``."""
    names = set()
    for synset in synsets:
        for lemma in synset.lemmas():
            for related in lemma.derivationally_related_forms():
                names.add(related.name().lower())
    return names


def _is_synonym(g, p):
    """Whether WordNet relates ``g`` and ``p`` closely; any WordNet error means "no"."""
    try:
        g_synsets = _WORDNET.synsets(g)
        p_synsets = _WORDNET.synsets(p)

        # Same or nearly same meaning: e.g. "car" and "automobile" share a synset.
        for g_synset in g_synsets:
            for p_synset in p_synsets:
                similarity = g_synset.path_similarity(p_synset)
                if similarity is not None and similarity > 0.8:
                    return True

        # Different part of speech of the same root word, e.g. a noun and its verb.
        g_names = _derivational_names(g_synsets)
        p_names = _derivational_names(p_synsets)
        return g in p_names or p in g_names or bool(g_names & p_names)
    except Exception:
        return False


def _tally(bucket, key, correct):
    """Add one verdict to ``bucket[key]`` (``n``, ``n_correct``, ``acc`` in percent)."""
    entry = bucket.setdefault(key, {"n": 0, "n_correct": 0})
    entry["n"] += 1
    entry["n_correct"] += correct
    entry["acc"] = 100.0 * entry["n_correct"] / entry["n"]


def _macro(bucket):
    """Unweighted mean of the accuracies in ``bucket`` (``0.0`` when it is empty)."""
    return sum(entry["acc"] for entry in bucket.values()) / len(bucket) if bucket else 0.0
