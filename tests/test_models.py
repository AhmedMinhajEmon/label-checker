import csv

import pytest
from pydantic import ValidationError

from app.config import ROOT
from app.models import CheckResult, LabelCheck, RuleId, Severity, Violation
from app.prompts import RULE_DESCRIPTIONS, SYSTEM_PROMPT

PHASE0 = ROOT / "data" / "phase0" / "violations.csv"


def phase0_rule_ids() -> set[str]:
    with open(PHASE0, encoding="utf-8") as f:
        return {row["rule_id"] for row in csv.DictReader(f)}


def test_every_phase0_rule_id_is_known():
    # OK_* rows are "passes", not violations, so they don't need a RuleId.
    expected = {r for r in phase0_rule_ids() if not r.startswith("OK_")}
    assert expected <= {r.value for r in RuleId}


def test_every_rule_has_a_description_in_the_prompt():
    assert set(RULE_DESCRIPTIONS) == set(RuleId)
    for rule in RuleId:
        assert rule.value in SYSTEM_PROMPT


@pytest.mark.parametrize("bad_field", ["rule_id", "severity", "field"])
def test_violation_rejects_unknown_values(bad_field):
    data = {
        "rule_id": "CLAIM_DRUG",
        "field": "claims",
        "severity": "high",
        "evidence": "heals eczema",
        "explanation": "Disease claim.",
        "suggested_fix": "Remove it.",
    }
    data[bad_field] = "NOT_A_REAL_VALUE"
    with pytest.raises(ValidationError):
        Violation(**data)


def test_llm_schema_has_no_usage_fields():
    # The model must never be asked to invent its own cost numbers.
    schema = LabelCheck.model_json_schema()
    assert "usage" not in schema["properties"]
    assert "usage" in CheckResult.model_json_schema()["properties"]


def test_severity_values_match_phase0():
    used = set()
    with open(PHASE0, encoding="utf-8") as f:
        used = {row["severity"] for row in csv.DictReader(f)}
    assert used - {"pass"} <= {s.value for s in Severity}
