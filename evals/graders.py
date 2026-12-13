"""Code-based graders: compare what the checker reported with what the dataset expects.

We grade at the level of rule ids per case (a set comparison):

    true positive  (TP)  expected AND reported        -> a problem we caught
    false negative (FN)  expected, NOT reported       -> a MISSED violation (the costly one)
    false positive (FP)  reported, not expected       -> a false alarm
    ignored              reported or not, in may_find -> borderline, not counted

    precision = TP / (TP + FP)   "when it flags something, how often is it right?"
    recall    = TP / (TP + FN)   "of the real problems, how many did it catch?"
    F1        = 2PR / (P + R)    one number that drops if either one is bad
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from evals.dataset import EvalCase

# The problems that can get a maker in real trouble: the product becomes an unapproved drug.
DRUG_RISK_RULES = {"CLAIM_DRUG", "DRUG_ACTIVE", "CLAIM_BEFORE_AFTER", "CLAIM_TESTIMONIAL"}


@dataclass
class CaseGrade:
    case_id: str
    kind: str
    repeat: int
    tp: set[str]
    fn: set[str]
    fp: set[str]
    ignored: set[str]
    error: str | None = None

    @property
    def flagged(self) -> bool:
        """Did the checker say 'this label has a problem' (borderline rules don't count)?"""
        return bool(self.tp or self.fp)

    @property
    def perfect(self) -> bool:
        return not self.fn and not self.fp and self.error is None


def grade_case(
    case: EvalCase, reported: set[str], repeat: int = 1, error: str | None = None
) -> CaseGrade:
    must = {r.value for r in case.must_find}
    may = {r.value for r in case.may_find}
    if error is not None:
        # The check crashed: every expected problem was missed.
        return CaseGrade(case.case_id, case.kind, repeat, set(), must, set(), set(), error)
    return CaseGrade(
        case_id=case.case_id,
        kind=case.kind,
        repeat=repeat,
        tp=must & reported,
        fn=must - reported,
        fp=reported - must - may,
        ignored=reported & may,
    )


def ratio(top: int, bottom: int) -> float | None:
    """None instead of a ZeroDivisionError when there is nothing to measure."""
    return top / bottom if bottom else None


def f1(precision: float | None, recall: float | None) -> float | None:
    if not precision or not recall:
        return 0.0 if precision is not None and recall is not None else None
    return 2 * precision * recall / (precision + recall)


@dataclass
class RuleScore:
    tp: int = 0
    fn: int = 0
    fp: int = 0

    @property
    def precision(self):
        return ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self):
        return ratio(self.tp, self.tp + self.fn)


@dataclass
class Summary:
    runs: int
    tp: int
    fn: int
    fp: int
    precision: float | None
    recall: float | None
    f1: float | None
    drug_risk_recall: float | None
    clean_false_alarm_rate: float | None  # share of clean-label runs with any false alarm
    perfect_rate: float | None  # share of runs with no miss and no false alarm
    errors: int
    # Label level: was a bad label flagged at all? (bad = has must_find)
    confusion: dict[str, int] = field(default_factory=dict)
    per_rule: dict[str, RuleScore] = field(default_factory=dict)
    # rule -> {case_id: (times found, times run)} for expected rules found only some of the time
    flaky_misses: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)
    flaky_alarms: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)


def summarize(grades: list[CaseGrade]) -> Summary:
    tp = sum(len(g.tp) for g in grades)
    fn = sum(len(g.fn) for g in grades)
    fp = sum(len(g.fp) for g in grades)
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)

    drug_tp = sum(len(g.tp & DRUG_RISK_RULES) for g in grades)
    drug_fn = sum(len(g.fn & DRUG_RISK_RULES) for g in grades)

    clean = [g for g in grades if g.kind == "clean"]

    confusion = Counter()
    for g in grades:
        actual = "bad" if (g.tp or g.fn) else "ok"
        predicted = "flagged" if g.flagged else "passed"
        confusion[f"{actual}_label_{predicted}"] += 1

    per_rule: dict[str, RuleScore] = defaultdict(RuleScore)
    for g in grades:
        for r in g.tp:
            per_rule[r].tp += 1
        for r in g.fn:
            per_rule[r].fn += 1
        for r in g.fp:
            per_rule[r].fp += 1

    # Flakiness: the same case run several times gives different answers.
    found = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # rule -> case -> [hits, runs]
    alarms = defaultdict(lambda: defaultdict(int))
    runs_per_case = Counter(g.case_id for g in grades)
    for g in grades:
        for r in g.tp | g.fn:
            found[r][g.case_id][1] += 1
            found[r][g.case_id][0] += r in g.tp
        for r in g.fp:
            alarms[r][g.case_id] += 1
    flaky_misses = {
        rule: {c: (h, n) for c, (h, n) in cases.items() if 0 < h < n}
        for rule, cases in found.items()
    }
    flaky_alarms = {
        rule: {c: (k, runs_per_case[c]) for c, k in cases.items() if k < runs_per_case[c]}
        for rule, cases in alarms.items()
    }

    return Summary(
        runs=len(grades),
        tp=tp,
        fn=fn,
        fp=fp,
        precision=precision,
        recall=recall,
        f1=f1(precision, recall),
        drug_risk_recall=ratio(drug_tp, drug_tp + drug_fn),
        clean_false_alarm_rate=ratio(sum(1 for g in clean if g.fp), len(clean)),
        perfect_rate=ratio(sum(1 for g in grades if g.perfect), len(grades)),
        errors=sum(1 for g in grades if g.error),
        confusion=dict(confusion),
        per_rule=dict(per_rule),
        flaky_misses={r: c for r, c in flaky_misses.items() if c},
        flaky_alarms={r: c for r, c in flaky_alarms.items() if c},
    )
