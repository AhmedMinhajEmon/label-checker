"""Phase 4: rules-as-code. Deterministic checks that run before / next to the LLM."""

from app.rules.engine import CODE_RULES, RulesReport, merge, run_rules

__all__ = ["CODE_RULES", "RulesReport", "merge", "run_rules"]
