"""Load the photo answer key (Phase 3). One photo per line in evals/datasets/photos_v0.jsonl:

    photo_id       "S14_1": Phase 0 sample id + photo number (data/phase0/label_photos.csv)
    file           the image in data/phase0/label_photos/
    kind           photo_kind values a good reader may give, e.g. ["marketing", "label"]
    multi_product  several products in one photo (fields are for the most prominent one)
    expect         what a careful person reads in THIS photo, per label part:
                     "some text"        the reader should find this
                     ["a", "b", null]   any of these is right (null = "not visible" is OK too)
                     null               not in the photo: the reader must say null / []
                     "SKIP"             in the photo but cut off or too small: not graded
                   ingredients is a list of items, null or "SKIP"; claims is a list of key
                   phrases the reader should catch (others it finds are not penalised)
    must_find      rule ids the photo path must report from THIS photo alone
    may_find       borderline rule ids (not counted either way)
    notes          why, for humans

Rules about parts the photo doesn't show (NETQ_NOT_VISIBLE, BIZ_NOT_VISIBLE) are always
allowed when that part is null in `expect`: the loader adds them to may_find for you.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from app.config import ROOT
from app.models import PhotoKind, RuleId

DATASETS = ROOT / "evals" / "datasets"
PHOTOS = ROOT / "data" / "phase0" / "label_photos"
DEFAULT_PHOTO_DATASET = "photos_v2"
SKIP = "SKIP"

TextExpect = str | list[str | None] | None


class Expect(BaseModel):
    product_name: TextExpect = None
    net_quantity: TextExpect = None
    ingredients: list[str] | Literal["SKIP"] | None = None
    business_info: TextExpect = None
    claims: list[str] = []


class PhotoCase(BaseModel):
    photo_id: str
    file: str
    sample_id: str
    kind: list[PhotoKind]
    multi_product: bool = False
    expect: Expect
    must_find: list[RuleId]
    may_find: list[RuleId] = []
    notes: str = ""

    @property
    def case_id(self) -> str:  # so the Phase 2 graders can grade photo cases too
        return self.photo_id

    @property
    def path(self) -> Path:
        return PHOTOS / self.file

    @model_validator(mode="after")
    def _consistent(self):
        both = set(self.must_find) & set(self.may_find)
        if both:
            raise ValueError(f"{self.photo_id}: {sorted(both)} is in must_find AND may_find")
        if not self.photo_id.startswith(self.sample_id):
            raise ValueError(f"{self.photo_id}: doesn't match sample_id {self.sample_id}")
        # Free pass for "can't see it" rules when the part really isn't in the photo.
        extra = []
        if self.expect.net_quantity is None:
            extra.append(RuleId.NETQ_NOT_VISIBLE)
        if self.expect.business_info is None:
            extra.append(RuleId.BIZ_NOT_VISIBLE)
        self.may_find = list(self.may_find) + [
            r for r in extra if r not in self.may_find and r not in self.must_find
        ]
        return self


def load_photo_dataset(name: str = DEFAULT_PHOTO_DATASET) -> list[PhotoCase]:
    path = Path(name) if name.endswith(".jsonl") else DATASETS / f"{name}.jsonl"
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(PhotoCase.model_validate(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
    ids = [c.photo_id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate photo ids: {sorted(duplicates)}")
    return cases
