"""Load and validate the golden dataset.

One case per line in evals/datasets/<name>.jsonl:

    case_id    unique id (Phase 0 sample id like "S13", or "CLEAN01", "EDGE03"...)
    source     where the text came from: phase0_label | phase0_listing | synthetic
    kind       bad (has problems) | clean (no problems) | edge (needs judgment)
    text       the label text we send to the checker (treated as the WHOLE label)
    must_find  rule ids a correct check has to report. Missing one = a missed violation.
    may_find   borderline rule ids. Reporting them, or not, is never counted against us.
    notes      why the answer is what it is (for humans)

Any rule id the checker reports that is in neither list is a false alarm.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from app.config import ROOT
from app.models import RuleId

DATASETS = ROOT / "evals" / "datasets"
DEFAULT_DATASET = "labels_v2"

# These rules need a photo; a text check should never be expected to report them.
PHOTO_ONLY = {
    RuleId.NETQ_NOT_VISIBLE,
    RuleId.BIZ_NOT_VISIBLE,
    RuleId.LABEL_NOT_SHOWN,
    RuleId.IMAGE_NOT_REAL,
}


class EvalCase(BaseModel):
    case_id: str
    source: Literal["phase0_label", "phase0_listing", "synthetic"]
    kind: Literal["bad", "clean", "edge"]
    text: str
    must_find: list[RuleId]
    may_find: list[RuleId] = []
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self):
        both = set(self.must_find) & set(self.may_find)
        if both:
            raise ValueError(f"{self.case_id}: {sorted(both)} is in must_find AND may_find")
        if self.kind == "clean" and (self.must_find or self.may_find):
            raise ValueError(f"{self.case_id}: a clean case must have empty lists")
        if self.kind == "bad" and not self.must_find:
            raise ValueError(f"{self.case_id}: a bad case needs at least one must_find")
        photo = (set(self.must_find) | set(self.may_find)) & PHOTO_ONLY
        if photo:
            raise ValueError(f"{self.case_id}: photo-only rules in a text case: {sorted(photo)}")
        return self


def load_dataset(name: str = DEFAULT_DATASET) -> list[EvalCase]:
    path = Path(name) if name.endswith(".jsonl") else DATASETS / f"{name}.jsonl"
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase.model_validate(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
    ids = [c.case_id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
    return cases
