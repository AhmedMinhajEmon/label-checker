"""Re-score saved eval runs with the Phase 4 rules engine. Free: no API calls.

The rules engine is plain code, so we don't need to pay the LLM again to see what it adds.
A saved run already holds the LLM's answer for every label; we run the rules on the same
text and combine them exactly like app/checker.py does.

    --rules off    the LLM's answer alone (what Phase 2 / 3 measured)
    --rules only   code alone, no LLM (what we'd get for $0)
    --rules on     code + LLM, combined by app.rules.merge (what the app now does)
"""

import copy

from app.models import LabelField, PhotoReading, Severity, Violation
from app.rules import merge, run_rules
from app.vision import reading_to_text
from evals.dataset import load_dataset

MODES = ("off", "only", "on")


def _llm_violations(record: dict) -> list[Violation]:
    """What the LLM said. New runs save it separately; older runs only have 'violations'."""
    raw = record.get("llm_violations")
    if raw is None:
        raw = record.get("violations") or []
    full = [Violation.model_validate(v) for v in raw if "evidence" in v]
    if full or not record.get("reported"):
        return full
    # Old runs (the Phase 1 log replay) kept only the rule ids: rebuild bare violations.
    return [
        Violation(rule_id=r, field=LabelField.WHOLE_LABEL, severity=Severity.INFO,
                  evidence="", explanation="(only the rule id was saved)", suggested_fix="")
        for r in record["reported"]
    ]  # fmt: skip


def _rescore(record: dict, text: str, photo: bool, mode: str) -> dict:
    rec = copy.deepcopy(record)
    llm = _llm_violations(record)
    if mode == "off":
        final = llm
    else:
        report = run_rules(text, photo=photo)
        final = report.violations if mode == "only" else merge(llm, report)
    rec["violations"] = [v.model_dump(mode="json") for v in final]
    rec["reported"] = sorted({v.rule_id.value for v in final})
    return rec


def rescore_text_run(results: dict, mode: str, dataset: str | None = None) -> dict:
    """Text eval run (evals/run.py) -> the same run as if made with --rules <mode>."""
    if mode not in MODES:
        raise ValueError(mode)
    texts = {c.case_id: c.text for c in load_dataset(dataset or results["dataset"])}
    out = copy.deepcopy(results)
    out["records"] = [
        _rescore(r, texts[r["case_id"]], False, mode)
        if r["case_id"] in texts and not r.get("error")
        else r
        for r in results["records"]
    ]
    out["run_id"] = f"{results['run_id']} [rules {mode}]"
    return out


def rescore_photo_run(results: dict, mode: str) -> dict:
    """Photo eval run made with --check (evals/run_photos.py), rescored the same way."""
    if mode not in MODES:
        raise ValueError(mode)
    out = copy.deepcopy(results)
    records = []
    for r in results["records"]:
        reading = r.get("reading")
        # No reading, or a "no label" photo that never reached the checker: nothing to add.
        if not reading or r.get("error") or r.get("reported") is None:
            records.append(r)
            continue
        fields = {k: v for k, v in reading.items() if k in PhotoReading.model_fields}
        text = reading_to_text(PhotoReading.model_validate(fields))
        if not text or r.get("reported") == ["LABEL_NOT_SHOWN"]:
            records.append(r)
            continue
        records.append(_rescore(r, text, True, mode))
    out["records"] = records
    out["run_id"] = f"{results['run_id']} [rules {mode}]"
    return out
