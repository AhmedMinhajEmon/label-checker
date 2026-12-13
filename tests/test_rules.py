"""Tests for the rules engine (app/rules/). Free and instant: no API calls.

Each rule gets at least one FAIL, one PASS and, where it exists, one UNKNOWN case. Label texts
here are made up for the tests (not from the eval dataset), so the rules are also checked on
labels they weren't written against.
"""

import pytest

from app import checker, config
from app.models import LabelField, RuleId, Severity, Violation
from app.rules import CODE_RULES, merge, run_rules
from app.rules.checks import Status
from app.rules.parse import Form, find_amounts, parse_label, split_ingredients

R = RuleId
GOOD_ADDRESS = "Birch & Bramble, 22 River Rd, Dayton, OH 45402"


def status(text: str, rule: RuleId, photo: bool = False) -> Status:
    return run_rules(text, photo=photo).results[rule].status


def label(name="Calendula Body Butter", qty="Net Wt 4 oz (113 g)", ingr=None, biz=GOOD_ADDRESS):
    ingr = ingr or "Butyrospermum Parkii (Shea) Butter, Cera Alba (Beeswax), Tocopherol"
    parts = [name, qty, f"Ingredients: {ingr}" if ingr != "-" else "", biz]
    return "\n".join(p for p in parts if p)


# ------------------------------------------------------------------ parsing


def test_find_amounts_reads_units_and_numbers():
    amounts = find_amounts("Net 8 fl. oz. (237 mL)")
    assert [(a.value, a.unit) for a in amounts] == [(8, "fl oz"), (237, "ml")]
    assert [(a.value, a.unit) for a in find_amounts("APPROX 60 GRAMS")] == [(60, "g")]
    assert [(a.value, a.unit) for a in find_amounts("2oz amber glass jar")] == [(2, "oz")]
    assert find_amounts("12 Elm Street") == []
    assert find_amounts("9 FL. OZ (266 m)")[-1].unit == "fl oz"  # '266 m' is not a unit


@pytest.mark.parametrize(
    "name, form",
    [
        ("Whipped Body Butter", Form.SOLID),
        ("Lemon Balm Lip Salve", Form.SOLID),  # last form word wins: a salve
        ("Goat Milk Liquid Hand Soap", Form.LIQUID),
        ("Lavender Beard & Face Oil", Form.LIQUID),
        ("After The Rain Lotion Bar", Form.SOLID),
        ("Calendula Body Lotion", Form.LIQUID),
        ("Goat Milk Hand Soap", Form.UNKNOWN),  # bar or liquid? can't tell
        ("Midnight Rose", Form.UNKNOWN),
    ],
)
def test_product_form_from_name(name, form):
    assert parse_label(name + "\nNet Wt 4 oz (113 g)").form == form


def test_split_ingredients_handles_brackets_and_sentences():
    items = split_ingredients(
        "Aqua (Water), Cocos Nucifera (Coconut, Virgin) Oil, and Fragrance. "
        "May contain: mica. Apply to damp skin and rinse well after use."
    )
    assert items == ["Aqua (Water)", "Cocos Nucifera (Coconut, Virgin) Oil", "Fragrance", "mica"]


# ------------------------------------------------------------------ net quantity


def test_missing_net_quantity():
    assert status(label(qty=""), R.NETQ_MISSING_FRONT) == Status.FAIL
    assert status(label(), R.NETQ_MISSING_FRONT) == Status.PASS
    # A photo may just not show it; a soap may be exempt: leave it to the LLM.
    assert status(label(qty=""), R.NETQ_MISSING_FRONT, photo=True) == Status.UNKNOWN
    assert status(label(name="Oat Soap", qty=""), R.NETQ_MISSING_FRONT) == Status.UNKNOWN


@pytest.mark.parametrize(
    "name, qty, expected",
    [
        ("Shea Balm", "Net 2 fl oz (59 mL)", Status.FAIL),  # balm in fluid ounces
        ("Shea Balm", "Net Wt 2 oz (57 g)", Status.PASS),
        ("Rose Body Lotion", "Net Wt 8 oz (227 g)", Status.FAIL),  # lotion by weight
        ("Rose Body Lotion", "Net 8 fl oz (237 mL)", Status.PASS),
        ("Midnight Rose", "Net Wt 8 oz (227 g)", Status.UNKNOWN),  # can't tell solid/liquid
    ],
)
def test_wrong_unit(name, qty, expected):
    assert status(label(name=name, qty=qty), R.NETQ_WRONG_UNIT) == expected


def test_wrong_unit_suggests_a_fix():
    report = run_rules(label(name="Shea Balm", qty="4 oz (118 ml)"))
    (v,) = report.results[R.NETQ_WRONG_UNIT].violations
    assert v.suggested_fix == "Net Wt 4 oz (113 g)"
    assert v.evidence == "4 oz (118 ml)"


def test_metric_only():
    assert status(label(qty="Net Wt 100 g"), R.NETQ_US_UNITS_MISSING) == Status.FAIL
    assert status(label(), R.NETQ_US_UNITS_MISSING) == Status.PASS


@pytest.mark.parametrize(
    "qty, expected",
    [
        ("Net Wt 2 oz (60 g)", Status.FAIL),  # 2 oz = 56.7 g
        ("Net Wt 2 oz (57 g)", Status.PASS),
        ("Net Wt 4.5 oz (127 g)", Status.PASS),  # 127.6 rounded down: fine
        ("Net Wt 1 lb (454 g)", Status.PASS),
        ("Net Wt 1 lb (400 g)", Status.FAIL),
        ("Net Wt 4 oz", Status.PASS),  # nothing to compare
    ],
)
def test_conversion(qty, expected):
    assert status(label(qty=qty), R.NETQ_CONVERSION_ERROR) == expected


def test_conversion_on_liquids():
    lotion = "Rose Body Lotion"
    assert status(label(name=lotion, qty="Net 8 fl oz (250 mL)"), R.NETQ_CONVERSION_ERROR) == (
        Status.FAIL
    )
    assert status(label(name=lotion, qty="Net 8 fl oz (237 mL)"), R.NETQ_CONVERSION_ERROR) == (
        Status.PASS
    )


def test_approx_and_container():
    assert status(label(qty="Approx. 3 oz (85 g)"), R.NETQ_APPROX) == Status.FAIL
    assert status(label(), R.NETQ_APPROX) == Status.PASS
    assert status(label(qty="4 oz tin"), R.NETQ_CONTAINER_SIZE) == Status.FAIL
    assert status(label(), R.NETQ_CONTAINER_SIZE) == Status.PASS


@pytest.mark.parametrize(
    "qty, expected",
    [
        ("Net Wt 4 oz (113 g)", Status.PASS),
        ("NET WT. 4 OZ (113 G)", Status.PASS),
        ("4 oz (113 g)", Status.FAIL),  # no "Net Wt"
        ("Net Wt 4 oz", Status.FAIL),  # no metric
        ("Net Wt .25 oz (7 g)", Status.FAIL),  # leading decimal point
    ],
)
def test_format(qty, expected):
    assert status(label(qty=qty), R.NETQ_FORMAT) == expected


def test_placement():
    inside = "Shea Balm\nIngredients: Tallow, Cera Alba (Beeswax). 4 oz\n" + GOOD_ADDRESS
    assert status(inside, R.NETQ_PLACEMENT) == Status.FAIL
    assert status(inside, R.NETQ_PLACEMENT, photo=True) == Status.FAIL
    on_top = "Net Wt 4 oz (113 g)\nShea Balm\nIngredients: Tallow\n" + GOOD_ADDRESS
    assert status(on_top, R.NETQ_PLACEMENT) == Status.FAIL
    assert status(on_top, R.NETQ_PLACEMENT, photo=True) == Status.UNKNOWN  # reader's line order
    assert status(label(), R.NETQ_PLACEMENT) == Status.PASS
    after = "Shea Balm\nIngredients: Tallow\nNet Wt 4 oz (113 g)\n" + GOOD_ADDRESS
    assert status(after, R.NETQ_PLACEMENT) == Status.UNKNOWN  # depends on the panel layout
    assert status(label(qty=""), R.NETQ_PLACEMENT) == Status.UNKNOWN


# ------------------------------------------------------------------ ingredients


def test_ingredients_missing():
    assert status(label(ingr="-"), R.INGR_NOT_LISTED) == Status.FAIL
    assert status(label(), R.INGR_NOT_LISTED) == Status.PASS
    assert status(label(ingr="-"), R.INGR_NOT_LISTED, photo=True) == Status.UNKNOWN
    assert status(label(name="Oat Soap", ingr="-"), R.INGR_NOT_LISTED) == Status.UNKNOWN
    # With no list, the item-by-item rules can't say anything.
    assert status(label(ingr="-"), R.INGR_NON_INCI) == Status.UNKNOWN


def test_may_contain_and_alternatives():
    assert status(label(ingr="Tallow, Fragrance. May contain: mica"), R.INGR_MAY_CONTAIN) == (
        Status.FAIL
    )
    assert status(label(), R.INGR_MAY_CONTAIN) == Status.PASS
    either = "Tallow, Cera Alba (Beeswax) or Candelilla Wax"
    assert status(label(ingr=either), R.INGR_ALTERNATIVES) == Status.FAIL
    assert status(label(), R.INGR_ALTERNATIVES) == Status.PASS


def test_two_lists_must_agree():
    two = label() + "\nFull ingredients: Tallow, Tocopherol"
    assert status(two, R.INGR_INCONSISTENT) == Status.FAIL
    same = label(ingr="Tallow, Tocopherol") + "\nFull ingredients: Tallow, Tocopherol"
    assert status(same, R.INGR_INCONSISTENT) == Status.PASS
    assert status(label(), R.INGR_INCONSISTENT) == Status.PASS
    assert status(two, R.INGR_INCONSISTENT, photo=True) == Status.UNKNOWN  # several products


def test_non_inci_names():
    report = run_rules(label(ingr="Shea Butter, Purified Water, Cera Alba (Beeswax)"))
    result = report.results[R.INGR_NON_INCI]
    assert result.status == Status.FAIL
    (v,) = result.violations
    assert v.evidence == "Shea Butter, Purified Water"
    assert "Butyrospermum Parkii (Shea) Butter" in v.suggested_fix
    assert "Water (Aqua)" in v.suggested_fix


def test_inci_names_with_common_name_in_brackets_are_fine():
    ok = "Aqua (Water), Mel (Honey), Fragrance (Parfum), Cera Alba (Beeswax)"
    assert status(label(ingr=ok), R.INGR_NON_INCI) == Status.UNKNOWN  # nothing found
    assert run_rules(label(ingr=ok)).violations == []


def test_dictionary_rules_never_pass():
    """A name we don't know may still be wrong, so no finding = UNKNOWN, not PASS."""
    report = run_rules(label())
    for rule in (R.INGR_NON_INCI, R.INGR_TRADE_NAME, R.INGR_GENERIC, R.INGR_UNNAMED,
                 R.DRUG_ACTIVE):  # fmt: skip
        assert report.results[rule].status == Status.UNKNOWN


def test_soap_may_use_common_names():
    soap = label(name="Oatmeal Soap", ingr="Saponified Olive Oil, Oatmeal")
    assert status(soap, R.INGR_NON_INCI) == Status.UNKNOWN


def test_saponified_oils_get_their_salt_names():
    report = run_rules(label(name="Shea Butter Bar Cleanser", ingr="Saponified Coconut Oil"))
    # A "bar" might be soap: left open. A scrub isn't:
    assert report.results[R.INGR_NON_INCI].status == Status.UNKNOWN
    scrub = run_rules(label(name="Sugar Scrub", ingr="Sucrose, Saponified Coconut Oil"))
    assert "Sodium Cocoate" in scrub.results[R.INGR_NON_INCI].violations[0].suggested_fix


def test_trade_generic_unnamed_and_drug_actives():
    text = label(ingr="Tallow, Optiphen, Vitamin E, Essential Oils, Emulsifiers, Salicylic Acid")
    report = run_rules(text)
    assert report.results[R.INGR_TRADE_NAME].status == Status.FAIL
    assert "Tocopherol" in report.results[R.INGR_TRADE_NAME].violations[0].suggested_fix
    assert report.results[R.INGR_GENERIC].status == Status.FAIL
    assert report.results[R.INGR_UNNAMED].status == Status.FAIL
    active = report.results[R.DRUG_ACTIVE]
    assert active.status == Status.FAIL
    assert active.violations[0].severity == Severity.HIGH


def test_misspelled_names_are_caught_by_fuzzy_matching():
    report = run_rules(label(ingr="Shae Butter, Tallow"))
    result = report.results[R.INGR_NON_INCI]
    assert result.status == Status.FAIL
    assert "read as 'shea butter'" in result.violations[0].explanation


def test_duplicates():
    assert status(label(ingr="Aqua, Glycerin, Purified Water"), R.INGR_DUPLICATE) == Status.FAIL
    assert status(label(ingr="Tallow, Tallow"), R.INGR_DUPLICATE) == Status.FAIL
    assert status(label(), R.INGR_DUPLICATE) == Status.UNKNOWN
    lye_soap = label(name="Oat Soap", ingr="Sodium Olivate, Sodium Hydroxide")
    assert status(lye_soap, R.INGR_DUPLICATE) == Status.FAIL
    lye_lotion = label(name="Rose Lotion", qty="Net 8 fl oz (237 mL)",
                       ingr="Water, Stearic Acid, Sodium Hydroxide")  # fmt: skip
    assert status(lye_lotion, R.INGR_DUPLICATE) == Status.UNKNOWN  # pH adjuster: fine


# ------------------------------------------------------------------ business


@pytest.mark.parametrize(
    "biz, missing, incomplete",
    [
        (GOOD_ADDRESS, Status.PASS, Status.PASS),
        ("Birch & Bramble, Dayton, OH", Status.PASS, Status.FAIL),
        ("Made in Eugene, Oregon", Status.PASS, Status.FAIL),
        ("Handcrafted in Upstate NY", Status.PASS, Status.FAIL),
        ("birchandbramble.etsy.com", Status.FAIL, Status.PASS),
        ("", Status.FAIL, Status.PASS),
    ],
)
def test_business_place(biz, missing, incomplete):
    text = label(biz=biz)
    assert status(text, R.BIZ_ADDRESS_MISSING) == missing
    assert status(text, R.BIZ_ADDRESS_INCOMPLETE) == incomplete


def test_business_in_photos_and_soap():
    assert status(label(biz=""), R.BIZ_ADDRESS_MISSING, photo=True) == Status.UNKNOWN
    assert status(label(biz=GOOD_ADDRESS), R.BIZ_ADDRESS_MISSING, photo=True) == Status.PASS
    assert status(label(name="Oat Soap", biz=""), R.BIZ_ADDRESS_MISSING) == Status.UNKNOWN


def test_state_codes_in_normal_words_dont_count():
    text = label(biz="Good for dry OR oily skin. Made IN small batches")
    assert status(text, R.BIZ_ADDRESS_MISSING) == Status.FAIL


# ------------------------------------------------------------------ engine and merge


def test_clean_label_has_no_violations():
    report = run_rules(label())
    assert report.violations == []
    assert R.NETQ_FORMAT in report.decided
    assert "PASS" in report.summary()


def test_every_rule_reported_once_and_known():
    report = run_rules(label())
    assert set(report.results) == set(CODE_RULES)


def _llm(rule, evidence="x"):
    return Violation(rule_id=rule, field=LabelField.WHOLE_LABEL, severity=Severity.LOW,
                     evidence=evidence, explanation="", suggested_fix="")  # fmt: skip


def test_merge_code_wins_where_sure_llm_elsewhere():
    report = run_rules(label(name="Shea Balm", qty="Net 2 fl oz (59 mL)"))
    llm = [
        _llm(R.NETQ_FORMAT),  # code says PASS -> dropped
        _llm(R.CLAIM_DRUG),  # code never checks claims -> kept
        _llm(R.INGR_GENERIC),  # code says UNKNOWN -> kept
    ]
    final = {v.rule_id for v in merge(llm, report)}
    assert final == {R.CLAIM_DRUG, R.INGR_GENERIC, R.NETQ_WRONG_UNIT}


def test_merge_puts_serious_problems_first():
    report = run_rules(label(qty=""))  # NETQ_MISSING_FRONT is high
    final = merge([_llm(R.CLAIM_GRAY)], report)
    assert final[0].severity == Severity.HIGH


def test_checker_without_rules(monkeypatch):
    """LABEL_CHECKER_RULES=off gives the Phase 1-3 behaviour (the LLM's answer only)."""
    monkeypatch.setattr(config, "USE_RULES", False)
    from tests.test_checker import fake_response

    class Client:
        class beta:  # noqa: N801
            class messages:  # noqa: N801
                @staticmethod
                def parse(**kwargs):
                    return fake_response()

    monkeypatch.setattr(checker, "get_client", lambda: Client)
    monkeypatch.setattr(checker, "_log_check", lambda *a, **k: None)
    result = checker.check_label_text("Eczema Balm\n4 fl oz")
    assert [v.rule_id for v in result.violations] == [R.CLAIM_DRUG]
    assert result.code_decided == []
