"""The graders are code we trust to judge the model, so they get tests of their own. Free."""

import pytest

from evals.dataset import EvalCase
from evals.graders import f1, grade_case, summarize


def case(case_id="X1", kind="bad", must=("CLAIM_DRUG", "NETQ_WRONG_UNIT"), may=("NETQ_FORMAT",)):
    return EvalCase(
        case_id=case_id,
        source="synthetic",
        kind=kind,
        text="...",
        must_find=list(must),
        may_find=list(may),
    )


def test_grade_case_sorts_every_rule_into_one_bucket():
    g = grade_case(case(), reported={"CLAIM_DRUG", "NETQ_FORMAT", "INGR_GENERIC"})
    assert g.tp == {"CLAIM_DRUG"}
    assert g.fn == {"NETQ_WRONG_UNIT"}  # missed
    assert g.fp == {"INGR_GENERIC"}  # not expected at all
    assert g.ignored == {"NETQ_FORMAT"}  # borderline: not counted either way
    assert g.flagged and not g.perfect


def test_borderline_rule_alone_does_not_count_as_flagging_a_clean_label():
    g = grade_case(case(kind="edge", must=(), may=("CLAIM_GRAY",)), reported={"CLAIM_GRAY"})
    assert not g.flagged and g.perfect


def test_an_error_counts_as_missing_everything():
    g = grade_case(case(), reported=set(), error="TimeoutError()")
    assert g.fn == {"CLAIM_DRUG", "NETQ_WRONG_UNIT"}
    assert not g.perfect


def test_summary_metrics_by_hand():
    # Case A: 2 expected, finds 1, plus 1 false alarm. Case B: clean, 1 false alarm.
    a = grade_case(case("A"), reported={"CLAIM_DRUG", "INGR_GENERIC"})
    b = grade_case(case("B", kind="clean", must=(), may=()), reported={"NETQ_FORMAT"})
    s = summarize([a, b])
    assert (s.tp, s.fn, s.fp) == (1, 1, 2)
    assert s.recall == pytest.approx(1 / 2)
    assert s.precision == pytest.approx(1 / 3)
    assert s.f1 == pytest.approx(2 * (1 / 3) * (1 / 2) / (1 / 3 + 1 / 2))
    assert s.drug_risk_recall == 1.0  # the one drug claim was found
    assert s.clean_false_alarm_rate == 1.0
    assert s.confusion == {"bad_label_flagged": 1, "ok_label_flagged": 1}
    assert s.per_rule["NETQ_WRONG_UNIT"].recall == 0.0


def test_flaky_rule_is_reported_when_repeats_disagree():
    c = case(must=("NETQ_PLACEMENT",), may=())
    grades = [
        grade_case(c, {"NETQ_PLACEMENT"}, repeat=1),
        grade_case(c, set(), repeat=2),
        grade_case(c, {"NETQ_PLACEMENT", "CLAIM_GRAY"}, repeat=3),
    ]
    s = summarize(grades)
    assert s.flaky_misses == {"NETQ_PLACEMENT": {"X1": (2, 3)}}
    assert s.flaky_alarms == {"CLAIM_GRAY": {"X1": (1, 3)}}


def test_stable_answers_are_not_flaky():
    c = case(must=("CLAIM_DRUG",), may=())
    s = summarize([grade_case(c, {"CLAIM_DRUG"}, repeat=r) for r in (1, 2, 3)])
    assert s.flaky_misses == {} and s.flaky_alarms == {}


def test_empty_inputs_give_none_not_a_crash():
    s = summarize([])
    assert s.recall is None and s.precision is None and s.f1 is None


@pytest.mark.parametrize(
    ("p", "r", "expected"), [(1.0, 1.0, 1.0), (0.5, 1.0, 2 / 3), (0.0, 1.0, 0.0), (None, 1.0, None)]
)
def test_f1(p, r, expected):
    assert f1(p, r) == (pytest.approx(expected) if expected is not None else None)
