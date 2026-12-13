from evals.run_regulations import first_rank, matches


def test_matches_citations():
    assert matches("21 CFR 701.13(f)", ["21 CFR 701.13"])
    assert matches("21 CFR 701.13", ["21 CFR 701.13"])
    assert not matches("21 CFR 701.130", ["21 CFR 701.13"])
    assert not matches("21 CFR 701.1", ["21 CFR 701.13"])
    assert matches("21 CFR 740.10(a)", ["21 CFR 740"])  # a whole part
    assert matches("FDA: Cosmetic Ingredient Names: Water", ["FDA: Cosmetic Ingredient Names"])


def test_first_rank():
    assert first_rank(["21 CFR 701.3(a)", "21 CFR 701.13(f)"], ["21 CFR 701.13"]) == 2
    assert first_rank(["21 CFR 701.3(a)"], ["21 CFR 701.13"]) is None
