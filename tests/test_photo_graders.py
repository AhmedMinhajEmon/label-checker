"""Field-level graders for photo readings: free."""

import pytest

from evals.photo_dataset import PhotoCase
from evals.photo_graders import (
    grade_ingredients,
    grade_reading,
    grade_text,
    summarize_readings,
    token_recall,
    tokens,
)


def test_tokens_ignore_case_spacing_and_punctuation_but_keep_numbers():
    assert tokens("Net Wt 4.5oz (127g)") == ["net", "wt", "4.5", "oz", "127", "g"]
    assert tokens(".25 oz") == [".25", "oz"]
    assert tokens("Goat’s Milk") == ["goats", "milk"]


def test_token_recall():
    assert token_recall("4 oz (118.29 ml)", "4 OZ (118.29 ML)") == 1.0
    assert token_recall("4 oz", "40 oz") == 0.5


@pytest.mark.parametrize(
    ("expected", "got", "status"),
    [
        ("4 fl. oz.", "4 fl oz", "correct"),
        ("4 fl. oz.", "4 oz", "wrong"),  # net quantity must be exact
        ("4 fl. oz.", None, "missed"),
        (None, None, "correct_absent"),
        (None, "Net Wt 4 oz", "made_up"),  # not in the photo, but the reader filled it in
        (["RemedyRoots", None], None, "correct_absent"),  # either answer is fine
        (["RemedyRoots", None], "RemedyRoots", "correct"),
        ("SKIP", "anything", "skipped"),
    ],
)
def test_grade_text(expected, got, status):
    assert grade_text(expected, got, threshold=1.0) == status


def test_ingredients_count_items_however_the_reader_split_them():
    key = ["Saponified Olive, Coconut, & Palm Oils", "Raw Honey"]
    status, score = grade_ingredients(
        key, ["Saponified Olive", "Coconut", "Palm Oils", "Raw Honey"]
    )
    assert status == "correct" and score.found == 2 and score.supported == 4

    status, score = grade_ingredients(key, ["Raw Honey", "Lavender Oil"])
    assert status == "wrong" and score.found == 1 and score.supported == 1

    assert grade_ingredients(None, ["Water"])[0] == "made_up"
    assert grade_ingredients(None, [])[0] == "correct_absent"


def make_case(**expect):
    return PhotoCase.model_validate(
        {
            "photo_id": "S99_1",
            "file": "x.jpg",
            "sample_id": "S99",
            "kind": ["label"],
            "expect": {"product_name": "Eczema Balm", "net_quantity": None} | expect,
            "must_find": ["CLAIM_DRUG"],
        }
    )


def test_grade_reading_and_summary():
    case = make_case(claims=["relieves itch"])
    reading = {
        "photo_kind": "label",
        "transcript": "ECZEMA BALM relieves itch",
        "label": {
            "product_name": "ECZEMA BALM",
            "net_quantity": "Net Wt 2 oz",  # made up: the key says it's not in the photo
            "ingredients": [],
            "business_info": None,
            "claims": ["relieves itch"],
        },
    }
    g = grade_reading(case, reading)
    assert g.kind_ok and g.claims_found == 1
    assert g.fields == {
        "product_name": "correct",
        "net_quantity": "made_up",
        "business_info": "correct_absent",
        "ingredients": "correct_absent",
    }
    assert g.in_transcript == {"product_name": True}

    s = summarize_readings([g])
    assert s.overall_accuracy == 0.75 and s.made_up == 1 and s.absent_parts == 3


def test_ocr_reading_is_graded_on_the_transcript_only():
    g = grade_reading(make_case(), {"transcript": "ECZEMA BA1M"})  # a typical OCR slip
    assert g.fields == {} and g.kind_ok is None
    assert g.in_transcript == {"product_name": False}


def test_missing_parts_get_the_not_visible_rules_for_free():
    case = make_case()
    assert "NETQ_NOT_VISIBLE" in case.may_find and "BIZ_NOT_VISIBLE" in case.may_find
