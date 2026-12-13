"""The deterministic checks. Each one looks at a ParsedLabel and returns a RuleResult per rule:

    FAIL     the rule is broken: here is the violation, with evidence and a fix
    PASS     we checked, and it's fine
    UNKNOWN  code can't decide (needs judgment, layout we can't see, or a name we don't know)

UNKNOWN is the important one. Code is only trusted where it is certain; everything else is
left to the LLM. See engine.merge() for how the two are combined.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from app.inci import inci_lookup, normalize, saponified_inci
from app.models import LabelField, RuleId, Severity, Violation
from app.rules.parse import (
    FL_OZ_TO_ML,
    LB_TO_G,
    OZ_TO_G,
    VOLUME_UNITS,
    Amount,
    Form,
    ParsedLabel,
)


class Status(StrEnum):
    FAIL = "fail"
    PASS = "pass"
    UNKNOWN = "unknown"


@dataclass
class RuleResult:
    rule: RuleId
    status: Status
    why: str  # one line: how code decided (shown in reports, handy when debugging)
    violations: list[Violation] = field(default_factory=list)


@dataclass
class Context:
    photo: bool = False  # text came from a photo: a missing part may be on a panel we didn't see


def _v(rule, fld, severity, evidence, explanation, fix) -> Violation:
    return Violation(
        rule_id=rule,
        field=fld,
        severity=severity,
        evidence=evidence,
        explanation=explanation,
        suggested_fix=fix,
    )


def fail(rule, why, *violations) -> RuleResult:
    return RuleResult(rule, Status.FAIL, why, list(violations))


def ok(rule, why) -> RuleResult:
    return RuleResult(rule, Status.PASS, why)


def unknown(rule, why) -> RuleResult:
    return RuleResult(rule, Status.UNKNOWN, why)


def is_bar_soap(label: ParsedLabel) -> bool:
    """Might be a true soap. True soap is exempt from cosmetic labeling, but only if it makes
    no cosmetic claim: that's a judgment call, so the 'missing X' rules leave soap to the LLM."""
    if label.form == Form.LIQUID:
        return False
    return label.form_word in ("soap", "bar") or any(
        re.search(r"\bsoap\b", line, re.IGNORECASE) for line in label.name_lines
    )


def _fmt(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def suggest_netq(label: ParsedLabel, amount: Amount) -> str:
    """'Net Wt 4 oz (113 g)' or 'Net 8 fl oz (237 mL)' from the printed US amount."""
    if label.form == Form.LIQUID:
        fl_oz = amount.value if amount.unit in ("oz", "fl oz") else amount.value / FL_OZ_TO_ML
        return f"Net {_fmt(fl_oz)} fl oz ({round(fl_oz * FL_OZ_TO_ML)} mL)"
    if amount.unit == "lb":
        return f"Net Wt {_fmt(amount.value)} lb ({round(amount.value * LB_TO_G)} g)"
    oz = amount.value if amount.unit in ("oz", "fl oz") else amount.value / OZ_TO_G
    return f"Net Wt {_fmt(oz)} oz ({round(oz * OZ_TO_G)} g)"


# ================================================================ net quantity


def check_net_quantity(label: ParsedLabel, ctx: Context) -> list[RuleResult]:
    R, F = RuleId, LabelField.NET_QUANTITY
    lines = label.quantity_lines
    rules = [
        R.NETQ_MISSING_FRONT, R.NETQ_WRONG_UNIT, R.NETQ_US_UNITS_MISSING,
        R.NETQ_CONVERSION_ERROR, R.NETQ_APPROX, R.NETQ_CONTAINER_SIZE, R.NETQ_FORMAT,
    ]  # fmt: skip
    if not lines:
        if ctx.photo or is_bar_soap(label):
            why = "no amount found, but " + (
                "the photo may not show it" if ctx.photo else "true soap may be exempt"
            )
            return [unknown(r, why) for r in rules]
        missing = fail(
            R.NETQ_MISSING_FRONT,
            "no amount with a unit anywhere on the label",
            _v(
                R.NETQ_MISSING_FRONT, F, Severity.HIGH, label.lines[0] if label.lines else "",
                "The label doesn't say how much product is inside.",
                "Add the net quantity at the bottom of the front panel, e.g. "
                + ("'Net 4 fl oz (118 mL)'." if label.form == Form.LIQUID
                   else "'Net Wt 4 oz (113 g)'."),
            ),
        )  # fmt: skip
        return [missing] + [unknown(r, "no net quantity to check") for r in rules[1:]]

    results = [ok(R.NETQ_MISSING_FRONT, f"found '{lines[0].text}'")]
    wrong, metric_only, conversion, approx, container, fmt = [], [], [], [], [], []
    for q in lines:
        units = {a.unit for a in q.amounts}
        us = [a for a in q.amounts if a.is_us]
        metric = [a for a in q.amounts if a.is_metric]
        low = q.text.lower()

        # Wrong kind of unit: weight for solids, fluid measure for liquids.
        if label.form == Form.SOLID and units & VOLUME_UNITS:
            wrong.append((q, "a " + label.form_word + " is a solid or semisolid, so it must be "
                          "declared by weight (oz and g), not fluid ounces or mL."))  # fmt: skip
        if label.form == Form.LIQUID and units & {"oz", "g", "kg", "lb"} and "fl oz" not in units:
            wrong.append((q, "a " + label.form_word + " is a liquid, so it must be declared in "
                          "fluid ounces and mL, not plain ounces or grams."))  # fmt: skip

        if metric and not us:
            metric_only.append(q)

        # US vs metric: do the two numbers agree?
        if us and metric:
            u, m = us[0], metric[0]
            if u.unit == "fl oz" or (u.unit == "oz" and m.unit == "ml"):
                expected, unit = u.value * FL_OZ_TO_ML, "mL"  # 'oz' next to mL = fl oz meant
                printed = m.value if m.unit == "ml" else None
            else:
                factor = LB_TO_G if u.unit == "lb" else OZ_TO_G
                expected, unit = u.value * factor, "g"
                printed = {"g": m.value, "kg": m.value * 1000}.get(m.unit)
            # Allow normal rounding: 1 whole unit, or 1% on big amounts.
            if printed is not None and abs(printed - expected) > max(1.0, 0.01 * expected):
                conversion.append((q, u, m, expected, unit))

        if any(w in low for w in ("approx", "about", "average", "avg", "~", "appx")):
            approx.append(q)
        if any(f" {w}" in f" {low}" for w in ("jar", "tin", "bottle", "container", "tube",
                                              "pot", "pump", "vial")):  # fmt: skip
            container.append(q)

        problems = []
        if "net" not in low.split() and not low.startswith("net"):
            problems.append("the word 'Net Wt' (solids) or 'Net' (liquids) is missing")
        if us and not metric:
            problems.append("the metric amount is missing")
        if any(a.text.startswith(".") for a in q.amounts):
            problems.append("write '0.25', not '.25'")
        if problems:
            fmt.append((q, problems))

    if label.form == Form.UNKNOWN:
        why = "can't tell from the name if it's solid or liquid"
        results.append(unknown(R.NETQ_WRONG_UNIT, why))
    elif wrong:
        results.append(fail(R.NETQ_WRONG_UNIT, f"form={label.form} ('{label.form_word}')", *[
            _v(R.NETQ_WRONG_UNIT, F, Severity.MEDIUM, q.text,
               why[0].upper() + why[1:],
               suggest_netq(label, ([a for a in q.amounts if a.is_us] or q.amounts)[0]))
            for q, why in wrong
        ]))  # fmt: skip
    else:
        results.append(ok(R.NETQ_WRONG_UNIT, f"units fit a {label.form} ('{label.form_word}')"))

    if metric_only:
        results.append(fail(R.NETQ_US_UNITS_MISSING, "only metric units", *[
            _v(R.NETQ_US_UNITS_MISSING, F, Severity.MEDIUM, q.text,
               "US labels need the amount in US units (oz or fl oz), with metric next to it.",
               suggest_netq(label, q.amounts[0]))
            for q in metric_only
        ]))  # fmt: skip
    else:
        results.append(ok(R.NETQ_US_UNITS_MISSING, "US units present"))

    if conversion:
        results.append(fail(R.NETQ_CONVERSION_ERROR, "US and metric amounts disagree", *[
            _v(R.NETQ_CONVERSION_ERROR, F, Severity.MEDIUM, q.text,
               f"{u.text} is {expected:.1f} {unit}, but the label says {m.text}.",
               f"{u.text} ({round(expected)} {unit})" if unit == "g" or label.form != Form.SOLID
               else suggest_netq(label, u))
            for q, u, m, expected, unit in conversion
        ]))  # fmt: skip
    else:
        results.append(ok(R.NETQ_CONVERSION_ERROR, "amounts agree (or only one unit given)"))

    if approx:
        results.append(fail(R.NETQ_APPROX, "'approx' / 'about' in the amount", *[
            _v(R.NETQ_APPROX, F, Severity.MEDIUM, q.text,
               "The net quantity must be the actual amount (at least that much is inside), "
               "not an approximate one.",
               suggest_netq(label, ([a for a in q.amounts if a.is_us] or q.amounts)[0]))
            for q in approx
        ]))  # fmt: skip
    else:
        results.append(ok(R.NETQ_APPROX, "no approximate wording"))

    if container:
        results.append(fail(R.NETQ_CONTAINER_SIZE, "a container word next to the amount", *[
            _v(R.NETQ_CONTAINER_SIZE, F, Severity.MEDIUM, q.text,
               "This gives the size of the container, not how much product is inside.",
               "Weigh the product and state it, e.g. "
               + suggest_netq(label, ([a for a in q.amounts if a.is_us] or q.amounts)[0]))
            for q in container
        ]))  # fmt: skip
    else:
        results.append(ok(R.NETQ_CONTAINER_SIZE, "no container words"))

    if fmt:
        results.append(fail(R.NETQ_FORMAT, "; ".join(p for _, ps in fmt for p in ps), *[
            _v(R.NETQ_FORMAT, F, Severity.LOW, q.text,
               "The amount is there but not in the required form: " + "; ".join(ps) + ".",
               suggest_netq(label, ([a for a in q.amounts if a.is_us] or q.amounts)[0]))
            for q, ps in fmt
        ]))  # fmt: skip
    else:
        results.append(ok(R.NETQ_FORMAT, "'Net' wording and both unit systems present"))
    return results


def check_placement(label: ParsedLabel, ctx: Context) -> list[RuleResult]:
    """Net quantity belongs in the bottom 30% of the front panel (21 CFR 701.13).

    Text has no layout, so code only decides the two clear cases and leaves the rest:
      - the amount is inside the ingredient statement           -> FAIL
      - the amount is the very first line, above the product name -> FAIL (text only: a photo
        reader may list lines in another order)
      - name first, then the amount, then the ingredients          -> PASS (the usual layout)
    """
    rule = RuleId.NETQ_PLACEMENT
    q_lines = label.quantity_lines
    if not q_lines:
        return [unknown(rule, "no net quantity")]
    ingr_lines = {il.index for il in label.ingredient_lists}
    for q in q_lines:
        if q.index in ingr_lines:
            return [fail(rule, "amount inside the ingredient line", _v(
                rule, LabelField.NET_QUANTITY, Severity.LOW, q.text,
                "The net quantity is run into the ingredient list, so it isn't a separate "
                "statement in the bottom area of the front panel.",
                "Print the net quantity on its own line at the bottom of the front panel.",
            ))]  # fmt: skip
    if ctx.photo:
        return [unknown(rule, "photo: line order doesn't show where things sit")]
    first = q_lines[0]
    if first.index == 0 and label.name_lines:
        return [fail(rule, "amount is the first line, above the product name", _v(
            rule, LabelField.NET_QUANTITY, Severity.LOW, first.text,
            "The net quantity is printed above the product name. It belongs in the bottom "
            "30% of the front panel.",
            "Move the net quantity to the bottom of the front panel, under the product name.",
        ))]  # fmt: skip
    first_ingr = label.first_ingredient_line
    if first.index > 0 and (first_ingr is None or first.index < first_ingr):
        return [ok(rule, "name, then amount, then ingredients")]
    return [unknown(rule, "amount comes after the ingredients: depends on the panel layout")]


# ================================================================ ingredients


def check_ingredients(label: ParsedLabel, ctx: Context) -> list[RuleResult]:
    R, F = RuleId, LabelField.INGREDIENTS
    lists = label.ingredient_lists
    results = []
    soap = is_bar_soap(label)

    # --- is there a list at all?
    if lists:
        results.append(ok(R.INGR_NOT_LISTED, f"{len(lists)} ingredient list(s)"))
    elif ctx.photo or soap:
        results.append(unknown(R.INGR_NOT_LISTED, "no list, but " + (
            "the photo may not show it" if ctx.photo else "true soap may be exempt")))  # fmt: skip
    else:
        results.append(fail(R.INGR_NOT_LISTED, "no 'Ingredients:' line", _v(
            R.INGR_NOT_LISTED, F, Severity.HIGH, label.lines[0] if label.lines else "",
            "Cosmetics must list their ingredients, in descending order of amount.",
            "Add 'Ingredients:' followed by every ingredient, largest amount first, by INCI name.",
        )))  # fmt: skip

    # --- 'may contain' anywhere in the text
    may = [line for line in label.lines if "may contain" in line.lower()
           or "may use" in line.lower()]  # fmt: skip
    if may:
        results.append(fail(R.INGR_MAY_CONTAIN, "'may contain' wording", _v(
            R.INGR_MAY_CONTAIN, F, Severity.MEDIUM, may[0],
            "'May contain' is only allowed for color additives across a line of shades. "
            "Every ingredient that is in this product must be listed plainly.",
            "List the ingredients this batch really contains, without 'may contain'.",
        )))  # fmt: skip
    else:
        results.append(ok(R.INGR_MAY_CONTAIN, "no 'may contain'"))

    if not lists:
        for rule in (R.INGR_ALTERNATIVES, R.INGR_INCONSISTENT, R.INGR_DUPLICATE, R.INGR_NON_INCI,
                     R.INGR_TRADE_NAME, R.INGR_GENERIC, R.INGR_UNNAMED, R.DRUG_ACTIVE):  # fmt: skip
            results.append(unknown(rule, "no ingredient list to check"))
        return results

    # --- 'X or Y'
    alts = [item for il in lists for item in il.items
            if " or " in f" {normalize(item)} "]  # fmt: skip
    if alts:
        results.append(fail(R.INGR_ALTERNATIVES, "'or' inside an entry", _v(
            R.INGR_ALTERNATIVES, F, Severity.MEDIUM, alts[0],
            "An ingredient list can't offer alternatives: it must say what this product contains.",
            "List only the ingredient actually used in this batch.",
        )))  # fmt: skip
    else:
        results.append(ok(R.INGR_ALTERNATIVES, "no 'or' entries"))

    # --- two lists that disagree
    if ctx.photo:
        results.append(unknown(R.INGR_INCONSISTENT, "photo may show several products"))
    elif len(lists) > 1:
        sets = [{_canonical(i) for i in il.items} for il in lists]
        if any(s != sets[0] for s in sets[1:]):
            diff = sorted(sets[0] ^ sets[1])
            results.append(fail(R.INGR_INCONSISTENT, f"lists differ in {diff}", _v(
                R.INGR_INCONSISTENT, F, Severity.MEDIUM, lists[1].text,
                "The label has two ingredient lists that don't match: "
                + ", ".join(diff) + ".",
                "Keep one complete, correct ingredient list.",
            )))  # fmt: skip
        else:
            results.append(ok(R.INGR_INCONSISTENT, "lists match"))
    else:
        results.append(ok(R.INGR_INCONSISTENT, "only one list"))

    # --- dictionary checks, item by item
    non_inci, trade, generic, unnamed, actives, raw, dupes = [], [], [], [], [], [], []
    for il in lists:
        seen = {}
        for item in il.items:
            key = _canonical(item)
            if key in seen and seen[key] != item:
                dupes.append(f"{seen[key]} / {item}")
            elif key in seen:
                dupes.append(f"{item} (twice)")
            seen.setdefault(key, item)

            sap = saponified_inci(item)
            if sap:
                non_inci.append((item, sap, ""))
                continue
            match = _lookup(item)
            if match is None:
                continue
            fuzzy = f" (read as '{match.name}')" if match.fuzzy else ""
            if match.kind == "common":
                non_inci.append((item, match.inci_name, fuzzy))
            elif match.kind == "trade":
                trade.append((item, match.inci_name, match.note))
            elif match.kind == "generic":
                generic.append((item, match.note))
            elif match.kind == "unnamed":
                unnamed.append((item, match.note))
            elif match.kind == "drug_active":
                actives.append((item, match.note))
            elif match.kind == "raw_material":
                raw.append((item, match.note))
        if len(lists) > 1:
            break  # INGR_INCONSISTENT covers the second list

    # Dictionary rules can FAIL but never PASS: a name we don't know may still be wrong,
    # so "nothing found" is UNKNOWN and the LLM's opinion stands.
    if non_inci and not soap:
        results.append(fail(R.INGR_NON_INCI, f"{len(non_inci)} common name(s)", _v(
            R.INGR_NON_INCI, F, Severity.MEDIUM, ", ".join(i for i, _, _ in non_inci),
            "Ingredients must use their standard (INCI) label names. "
            + "; ".join(f"'{i}' should be '{inci}'{fz}" for i, inci, fz in non_inci) + ".",
            ", ".join(inci for _, inci, _ in non_inci),
        )))  # fmt: skip
    else:
        results.append(unknown(R.INGR_NON_INCI, "true soap: common names may be fine"
                               if non_inci else "no known common names"))  # fmt: skip

    if trade:
        results.append(fail(R.INGR_TRADE_NAME, f"{len(trade)} trade name(s)", _v(
            R.INGR_TRADE_NAME, F, Severity.MEDIUM, ", ".join(i for i, _, _ in trade),
            "Brand or product names aren't ingredient names: list what is in them. "
            + "; ".join(f"'{i}' = {inci}" for i, inci, _ in trade) + ".",
            ", ".join(inci for _, inci, _ in trade),
        )))  # fmt: skip
    else:
        results.append(unknown(R.INGR_TRADE_NAME, "no known trade names"))

    if generic:
        results.append(fail(R.INGR_GENERIC, f"{len(generic)} group word(s)", _v(
            R.INGR_GENERIC, F, Severity.LOW, ", ".join(i for i, _ in generic),
            "A group word hides the real ingredients: each one must be named.",
            "; ".join(f"{i}: {note}" for i, note in generic),
        )))  # fmt: skip
    else:
        results.append(unknown(R.INGR_GENERIC, "no known group words"))

    if unnamed:
        results.append(fail(R.INGR_UNNAMED, f"{len(unnamed)} unnamed role(s)", _v(
            R.INGR_UNNAMED, F, Severity.MEDIUM, ", ".join(i for i, _ in unnamed),
            "This says what an ingredient does, not what it is.",
            "; ".join(f"{i}: {note}" for i, note in unnamed),
        )))  # fmt: skip
    else:
        results.append(unknown(R.INGR_UNNAMED, "no known unnamed roles"))

    if actives:
        results.append(fail(R.DRUG_ACTIVE, f"{len(actives)} drug active(s)", _v(
            R.DRUG_ACTIVE, F, Severity.HIGH, ", ".join(i for i, _ in actives),
            "This is an active ingredient of an over-the-counter drug ("
            + "; ".join(note for _, note in actives)
            + "). A product with it is a drug and must follow the drug rules.",
            "Remove the ingredient, or follow the FDA OTC drug rules (drug facts label, "
            "registration).",
        )))  # fmt: skip
    else:
        results.append(unknown(R.DRUG_ACTIVE, "no known drug actives"))

    raw_in_soap = raw if soap or _has_soap_salts(lists) else []
    if dupes or raw_in_soap:
        problems = [f"listed twice: {d}" for d in dupes] + [f"{i}: {n}" for i, n in raw_in_soap]
        results.append(fail(R.INGR_DUPLICATE, "; ".join(problems), _v(
            R.INGR_DUPLICATE, F, Severity.LOW,
            ", ".join([d.split(" / ")[-1].replace(" (twice)", "") for d in dupes]
                      + [i for i, _ in raw_in_soap]),
            "Each ingredient appears once in the list. " + "; ".join(problems) + ".",
            "Remove the repeated entry and keep it once, in its place by amount.",
        )))  # fmt: skip
    else:
        results.append(unknown(R.INGR_DUPLICATE, "no repeats (lye in non-soap is a judgment call)"))
    return results


def _has_soap_salts(lists) -> bool:
    """'Sodium Olivate', 'saponified oils': the product was made with lye, so lye is used up."""
    for il in lists:
        for item in il.items:
            key = normalize(item)
            if "saponified" in key or re.fullmatch(r"(sodium|potassium) \w+ate", key):
                return True
    return False


def _lookup(item: str):
    """Look up an entry, also trying the text outside / inside (parentheses)."""
    outside = re.sub(r"\([^)]*\)", " ", item)
    inside = " ".join(re.findall(r"\(([^)]*)\)", item))
    match = inci_lookup(outside)
    if match is None or match.kind == "inci":
        return match
    # 'Aqua (Water)', 'Parfum (Fragrance)': the English name in brackets makes it fine.
    if match.kind == "common" and inside:
        inner = inci_lookup(inside, fuzzy=False)
        if inner is not None and inner.kind == "inci":
            return inner
    return match


def _canonical(item: str) -> str:
    """Same thing, same key: 'Purified Water' and 'Aqua' are both water."""
    match = _lookup(item)
    if match is not None and match.inci_name:
        return match.inci_name.lower()
    return normalize(item)


# ================================================================ business name and place


def check_business(label: ParsedLabel, ctx: Context) -> list[RuleResult]:
    R, F = RuleId, LabelField.BUSINESS_INFO
    places = label.place_lines
    complete = [p for p in places if p.has_street and p.has_zip]
    if complete:
        why = f"full address: '{complete[0].text}'"
        return [ok(R.BIZ_ADDRESS_MISSING, why), ok(R.BIZ_ADDRESS_INCOMPLETE, why)]
    if ctx.photo:
        why = "photo: the full address may be on a panel we didn't see"
        return [unknown(R.BIZ_ADDRESS_MISSING, why), unknown(R.BIZ_ADDRESS_INCOMPLETE, why)]
    if is_bar_soap(label) and not places:
        why = "no address, but true soap may be exempt"
        return [unknown(R.BIZ_ADDRESS_MISSING, why), unknown(R.BIZ_ADDRESS_INCOMPLETE, why)]
    if places:
        p = places[0]
        missing = [w for w, has in (("street", p.has_street), ("ZIP code", p.has_zip)) if not has]
        return [
            ok(R.BIZ_ADDRESS_MISSING, f"a place is given: '{p.text}'"),
            fail(R.BIZ_ADDRESS_INCOMPLETE, "missing " + " and ".join(missing), _v(
                R.BIZ_ADDRESS_INCOMPLETE, F, Severity.MEDIUM, p.text,
                "The business place needs the business name, street address, city, state and "
                "ZIP code. This one is missing the " + " and ".join(missing) + ".",
                "Business Name, 123 Main St, City, ST 12345",
            )),
        ]  # fmt: skip
    evidence = label.lines[label.url_lines[0]] if label.url_lines else "(no business info)"
    only = "Only a website is given. " if label.url_lines else ""
    return [
        fail(R.BIZ_ADDRESS_MISSING, "no city/state anywhere", _v(
            R.BIZ_ADDRESS_MISSING, F, Severity.HIGH, evidence,
            only + "The label must name the business and its place (street, city, state, ZIP).",
            "Business Name, 123 Main St, City, ST 12345",
        )),
        ok(R.BIZ_ADDRESS_INCOMPLETE, "covered by BIZ_ADDRESS_MISSING"),
    ]  # fmt: skip


ALL_CHECKS: list[Callable[[ParsedLabel, Context], list[RuleResult]]] = [
    check_net_quantity,
    check_placement,
    check_ingredients,
    check_business,
]
