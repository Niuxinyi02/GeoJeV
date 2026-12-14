"""Scoring: answer matching and aggregation."""
from geojev.evaluation import (match_answer, normalize_answer, parse_choice,
                               score_free_form, score_multiple_choice)


def test_normalize_answer():
    assert normalize_answer(None) == "" and normalize_answer("") == ""
    assert normalize_answer("  Ship.,!;?:  ") == "ship"
    assert normalize_answer("Eiffel Tower.") == "eiffel tower"


def test_exact_number_and_synonym_matches():
    assert match_answer("Ship", "ship") == (True, "exact")
    assert match_answer("two", "2", "count", "C_1") == (True, "number")
    assert match_answer("twenty one", "21", "", "x_COUNT_9") == (True, "number")
    assert match_answer("2", "3", "count", "C_2") == (False, "incorrect")
    assert match_answer("ship", "ships") == (True, "synonym")
    assert match_answer("road", "river") == (False, "incorrect")


def test_parse_choice():
    assert parse_choice("(B) Blue") == "B"
    assert parse_choice("The answer is C") == "C"
    assert parse_choice("(H) something") == "H"
    assert parse_choice("I do not know") is None and parse_choice("") is None


def _record(qid, cat, gt, pred, status="ok", **extra):
    r = {"question_id": qid, "category": cat, "ground_truth": gt,
         "predicted_answer": pred, "status": status}
    r.update(extra)
    return r


def test_free_form_aggregation():
    records = [
        _record("a1", "count", "2", "two"), _record("a2", "count", "5", "6"),
        _record("b1", "scene type", "port", "port"), _record("b2", "scene type", "port", "port"),
        _record("b3", "scene type", "port", "port"),
        _record("c1", "object category", "ship", "ship", status="error: oom"),
    ]
    s = score_free_form(records)
    assert s["n"] == 5 and s["n_correct"] == 4
    assert abs(s["OA"] - 80.0) < 1e-9            # 4 of 5
    assert s["AA"] == 75.0                           # mean(50, 100), not weighted
    assert s["per_category"]["count"] == {"n": 2, "n_correct": 1, "acc": 50.0}
    assert s["match_types"] == {"exact": 3, "number": 1, "synonym": 0, "incorrect": 1}


def test_free_form_question_type_macro():
    records = [
        _record("g1", "Scene Type", "port", "port", type="global"),
        _record("g2", "Scene Type", "port", "port", type="global"),
        _record("r1", "Position", "left", "right", type="region"),
        _record("o1", "Category", "ship", "ship", type="object"),
        _record("o2", "Category", "ship", "car", type="object"),
        _record("o3", "Category", "ship", "car", type="object"),
    ]
    s = score_free_form(records)
    assert s["per_type"]["global"]["acc"] == 100.0
    assert abs(s["type_macro"] - (100.0 + 0.0 + 33.333333333333336) / 3) < 1e-9


def test_multiple_choice_aggregation():
    records = [
        {"question_id": "m1", "category": "color", "ground_truth": "A", "parsed_choice": "A"},
        {"question_id": "m2", "category": "color", "ground_truth": "B", "parsed_choice": "C"},
        {"question_id": "m3", "category": "position", "ground_truth": "D", "answer": "(D) left"},
    ]
    s = score_multiple_choice(records)
    assert s["n"] == 3 and s["n_correct"] == 2 and s["AA"] == 75.0


def test_empty_input():
    assert score_free_form([])["n"] == 0 and score_multiple_choice([])["n"] == 0


TESTS = [
    test_normalize_answer,
    test_exact_number_and_synonym_matches,
    test_parse_choice,
    test_free_form_aggregation,
    test_free_form_question_type_macro,
    test_multiple_choice_aggregation,
    test_empty_input,
]
