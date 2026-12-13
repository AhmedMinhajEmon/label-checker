"""Checks on the photo answer key itself."""

import csv

import pytest

from app.config import ROOT
from evals.photo_dataset import PHOTOS, load_photo_dataset

CASES = load_photo_dataset()


def test_every_phase0_photo_is_in_the_key_once():
    with open(ROOT / "data/phase0/label_photos.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {f"{r['sample_id']}_{r['photo_no']}" for r in rows} == {c.photo_id for c in CASES}
    assert len(CASES) >= 20  # the plan asks for 20+ real photos


def test_key_has_a_mix_of_photo_kinds():
    first_kinds = [c.kind[0].value for c in CASES]
    assert first_kinds.count("marketing") >= 4
    assert first_kinds.count("no_label") >= 1
    assert sum(1 for c in CASES if c.expect.ingredients not in (None, "SKIP")) >= 8


@pytest.mark.skipif(not PHOTOS.exists(), reason="photos not downloaded (data/phase0)")
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.photo_id)
def test_photo_file_exists(case):
    assert case.path.exists(), f"missing {case.file}: run data/phase0/download_label_photos.py"
