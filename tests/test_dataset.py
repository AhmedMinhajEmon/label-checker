"""Checks on the golden dataset itself. A broken dataset gives a confident wrong score."""

import pytest
from pydantic import ValidationError

from evals.dataset import EvalCase, load_dataset

CASES = load_dataset()


def test_dataset_size_and_mix():
    kinds = [c.kind for c in CASES]
    assert 30 <= len(CASES) <= 60
    assert kinds.count("clean") >= 5, "need enough clean labels to measure false alarms"
    assert kinds.count("edge") >= 3


def test_every_drug_risk_rule_we_have_seen_is_covered():
    covered = {r.value for c in CASES for r in c.must_find}
    assert {"CLAIM_DRUG", "DRUG_ACTIVE", "CLAIM_TESTIMONIAL"} <= covered


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_case_text_is_usable(case):
    assert case.text.strip()
    assert len(case.text) < 2000


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"must_find": ["CLAIM_DRUG"], "may_find": ["CLAIM_DRUG"]}, "must_find AND may_find"),
        ({"kind": "clean", "must_find": ["CLAIM_DRUG"]}, "clean case"),
        ({"kind": "bad", "must_find": []}, "at least one"),
        ({"must_find": ["NETQ_NOT_VISIBLE"]}, "photo-only rules"),
        ({"must_find": ["NOT_A_RULE"]}, "must_find"),
    ],
)
def test_bad_cases_are_rejected(changes, message):
    data = {
        "case_id": "T1",
        "source": "synthetic",
        "kind": "bad",
        "text": "x",
        "must_find": ["CLAIM_DRUG"],
        "may_find": [],
    }
    with pytest.raises(ValidationError, match=message):
        EvalCase.model_validate(data | changes)
