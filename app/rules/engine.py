"""Run every check, and combine code's answers with the LLM's.

    report = run_rules(text)            # free, instant, same answer every time
    final  = merge(llm_violations, report)

How merge() decides, rule by rule:
    code says FAIL     -> code's violation (exact evidence, same every run)
    code says PASS     -> no violation, even if the LLM reported one
    code says UNKNOWN  -> whatever the LLM said
    rule code doesn't check at all (claims, ...) -> whatever the LLM said
"""

from dataclasses import dataclass, field

from app.models import RuleId, Severity, Violation
from app.rules.checks import ALL_CHECKS, Context, RuleResult, Status
from app.rules.parse import ParsedLabel, parse_label

# Every rule id code can ever decide. Anything else (claims, MfD for, ...) is the LLM's job.
CODE_RULES: frozenset[RuleId] = frozenset({
    RuleId.NETQ_MISSING_FRONT, RuleId.NETQ_WRONG_UNIT, RuleId.NETQ_US_UNITS_MISSING,
    RuleId.NETQ_CONVERSION_ERROR, RuleId.NETQ_APPROX, RuleId.NETQ_CONTAINER_SIZE,
    RuleId.NETQ_FORMAT, RuleId.NETQ_PLACEMENT,
    RuleId.INGR_NOT_LISTED, RuleId.INGR_MAY_CONTAIN, RuleId.INGR_ALTERNATIVES,
    RuleId.INGR_INCONSISTENT, RuleId.INGR_DUPLICATE, RuleId.INGR_NON_INCI,
    RuleId.INGR_TRADE_NAME, RuleId.INGR_GENERIC, RuleId.INGR_UNNAMED, RuleId.DRUG_ACTIVE,
    RuleId.BIZ_ADDRESS_MISSING, RuleId.BIZ_ADDRESS_INCOMPLETE,
})  # fmt: skip


SEVERITY_ORDER = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2, Severity.INFO: 3}


@dataclass
class RulesReport:
    label: ParsedLabel
    results: dict[RuleId, RuleResult] = field(default_factory=dict)

    @property
    def violations(self) -> list[Violation]:
        return [v for r in self.results.values() if r.status == Status.FAIL for v in r.violations]

    @property
    def decided(self) -> set[RuleId]:
        """Rules where code gave a definite answer (FAIL or PASS)."""
        return {rule for rule, r in self.results.items() if r.status != Status.UNKNOWN}

    def summary(self) -> str:
        """One line per rule, for people: 'FAIL NETQ_WRONG_UNIT  form=solid ('balm')'."""
        return "\n".join(
            f"  {r.status.upper():7} {rule.value:24} {r.why}"
            for rule, r in sorted(self.results.items(), key=lambda kv: kv[0].value)
        )


def run_rules(text: str, photo: bool = False) -> RulesReport:
    """All deterministic checks on one label's text. No API call, no cost."""
    label = parse_label(text)
    report = RulesReport(label=label)
    for check in ALL_CHECKS:
        for result in check(label, Context(photo=photo)):
            assert result.rule in CODE_RULES, f"{result.rule} missing from CODE_RULES"
            report.results[result.rule] = result
    return report


def merge(llm_violations: list[Violation], report: RulesReport) -> list[Violation]:
    """Code's answer where code is sure, the LLM's everywhere else."""
    decided = report.decided
    kept = [v for v in llm_violations if v.rule_id not in decided]
    # Most serious first, so a drug claim never hides below a formatting note.
    return sorted(kept + report.violations, key=lambda v: SEVERITY_ORDER[v.severity])
