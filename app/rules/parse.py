"""Turn raw label text into the pieces the rules need. Plain Python, no AI.

The parser is deliberately simple: one line of label text = one line here. It finds
    - net quantity statements ("Net Wt 4 oz (113 g)") and reads every amount + unit in them
    - ingredient lists ("Ingredients: a, b, c") and splits them into single ingredients
    - what kind of product it is (solid like a balm, liquid like a lotion), from its name
    - lines that look like a business name and place
"""

import re
from dataclasses import dataclass, field
from enum import StrEnum

# ---------------------------------------------------------------- amounts and units

OZ_TO_G = 28.3495
FL_OZ_TO_ML = 29.5735
LB_TO_G = 453.592

# Each unit: (regex, canonical name). Longer patterns first so "fl oz" wins over "oz".
_UNITS = [
    (r"fl\.?\s*oz\.?|fluid\s+ounces?", "fl oz"),
    (r"oz\.?|ounces?", "oz"),
    (r"lbs?\.?|pounds?", "lb"),
    (r"kg|kilograms?", "kg"),
    (r"g|gr|gm|grams?", "g"),
    (r"ml|milliliters?|millilitres?", "ml"),
]
_AMOUNT_RE = re.compile(
    r"(?<![\w.])(?P<num>\d+(?:\.\d+)?|\.\d+)\s*(?P<unit>"
    + "|".join(f"(?:{p})" for p, _ in _UNITS)
    + r")(?![a-z])",
    re.IGNORECASE,
)
US_UNITS = {"oz", "fl oz", "lb"}
METRIC_UNITS = {"g", "kg", "ml"}
WEIGHT_UNITS = {"oz", "lb", "g", "kg"}
VOLUME_UNITS = {"fl oz", "ml"}


def _canonical_unit(raw: str) -> str:
    for pattern, name in _UNITS:
        if re.fullmatch(pattern, raw.strip(), re.IGNORECASE):
            return name
    raise ValueError(raw)


@dataclass
class Amount:
    value: float
    unit: str  # canonical: oz, fl oz, lb, g, kg, ml
    text: str  # as printed, e.g. "4 fl. oz."

    @property
    def is_us(self) -> bool:
        return self.unit in US_UNITS

    @property
    def is_metric(self) -> bool:
        return self.unit in METRIC_UNITS


@dataclass
class QuantityLine:
    index: int  # line number in the label text, from 0
    text: str
    amounts: list[Amount]


def find_amounts(line: str) -> list[Amount]:
    return [
        Amount(float(m["num"]), _canonical_unit(m["unit"]), m.group(0).strip())
        for m in _AMOUNT_RE.finditer(line)
    ]


# ---------------------------------------------------------------- product form


class Form(StrEnum):
    SOLID = "solid"  # bars, balms, butters, salves, scrubs, creams: declare by weight
    LIQUID = "liquid"  # lotions, oils, serums, liquid soap: declare by fluid measure
    UNKNOWN = "unknown"


# "soap" is UNKNOWN on purpose: a "Hand Soap" can be a bar or a liquid (photo S25_1).
# The LAST of these words in the product name usually says what it is:
# "Lemon Balm Lip Salve" is a salve, "Whipped Body Butter" a butter.
_FORM_WORDS = {
    "balm": Form.SOLID, "butter": Form.SOLID, "salve": Form.SOLID, "bar": Form.SOLID,
    "soap": Form.UNKNOWN, "scrub": Form.SOLID, "cream": Form.SOLID, "mask": Form.SOLID,
    "stick": Form.SOLID, "deodorant": Form.SOLID, "powder": Form.SOLID, "clay": Form.SOLID,
    "lotion": Form.LIQUID, "oil": Form.LIQUID, "serum": Form.LIQUID, "toner": Form.LIQUID,
    "mist": Form.LIQUID, "spray": Form.LIQUID, "wash": Form.LIQUID, "shampoo": Form.LIQUID,
    "conditioner": Form.LIQUID, "tonic": Form.LIQUID,
}  # fmt: skip
_FORM_RE = re.compile(r"\b(" + "|".join(_FORM_WORDS) + r")s?\b", re.IGNORECASE)


def product_form(name_lines: list[str]) -> tuple[Form, str]:
    """(form, the word that decided it). 'liquid' anywhere wins: 'Liquid Hand Soap'."""
    for line in name_lines:
        if re.search(r"\bliquid\b", line, re.IGNORECASE):
            return Form.LIQUID, "liquid"
        words = _FORM_RE.findall(line)
        if words:
            word = words[-1].lower()
            return _FORM_WORDS[word], word
    return Form.UNKNOWN, ""


# ---------------------------------------------------------------- ingredients

_INGR_HEAD_RE = re.compile(r"\b(?P<full>full\s+)?ingredients?\s*[:\-]\s*", re.IGNORECASE)


@dataclass
class IngredientList:
    index: int  # line number
    text: str  # everything after "Ingredients:"
    items: list[str]  # one entry per ingredient, as printed


def split_ingredients(text: str) -> list[str]:
    """Split on commas and sentence breaks, but not inside (parentheses)."""
    pieces: list[tuple[str, bool]] = []  # (text, starts a new sentence?)
    depth, current, new_sentence = 0, "", False
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        # A period ends an entry only when a new word starts after it ("Fragrance. May
        # contain: ...") - not in "0.5%".
        sentence_end = ch == "." and text[i + 1 : i + 2] == " "
        if depth == 0 and (ch in ",;" or sentence_end):
            pieces.append((current, new_sentence))
            current, new_sentence = "", sentence_end
        else:
            current += ch
    pieces.append((current, new_sentence))

    cleaned = []
    for item, starts_sentence in pieces:
        # Ingredient names are short. A long new sentence means the list has ended and
        # directions or warnings have started ("Apply to affected area as desired.").
        if starts_sentence and len(re.sub(r"\([^)]*\)", " ", item).split()) > 4:
            break
        item = re.sub(r"^\s*(and|&)\s+", "", item.strip(), flags=re.IGNORECASE)
        item = re.sub(r"^may contain\s*:?\s*", "", item, flags=re.IGNORECASE)
        item = item.strip(" .:*")
        if starts_sentence and _AMOUNT_RE.search(item):
            continue  # "... optiphen. Contains 8 oz": the net quantity, not an ingredient
        if item and not _AMOUNT_RE.fullmatch(item):
            cleaned.append(item)
    return cleaned


# ---------------------------------------------------------------- business info

STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}  # fmt: skip
_STATE_CODE = "|".join(STATES)
_STATE_NAME = "|".join(STATES.values())
# A state after a comma or before a ZIP ("Boise, ID 83702"), or at the end of a "Made in ..."
# line ("Handcrafted in Upstate NY"). Upper-case codes only, so "or"/"in"/"me" in normal
# words never count.
_PLACE_RE = re.compile(
    rf"(,\s*({_STATE_CODE}|{_STATE_NAME})\b)|(\b({_STATE_CODE})\s+\d{{5}}\b)"
    rf"|(\b(?i:made|handmade|handcrafted|crafted|produced)\b.*\b({_STATE_CODE}|{_STATE_NAME})\s*\.?$)",
)
_ZIP_RE = re.compile(r"\b\d{5}(-\d{4})?\b")
_STREET_RE = re.compile(
    r"\b\d+[A-Za-z]?\s+(\w+\.?\s+){0,3}(st|street|rd|road|ave|avenue|blvd|boulevard|ln|lane|"
    r"dr|drive|way|ct|court|pl|place|hwy|highway|pkwy|parkway|cir|circle|ter|terrace|trail|"
    r"trl|loop|route|rte|sq|square)\b\.?|\bp\.?\s*o\.?\s*box\s+\d+",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"\b[\w-]+(\.[\w-]+)*\.(com|net|org|shop|store|co|us)\b", re.IGNORECASE)


@dataclass
class PlaceLine:
    index: int
    text: str
    has_street: bool
    has_zip: bool


# ---------------------------------------------------------------- the parsed label


@dataclass
class ParsedLabel:
    text: str
    lines: list[str]
    quantity_lines: list[QuantityLine] = field(default_factory=list)
    ingredient_lists: list[IngredientList] = field(default_factory=list)
    place_lines: list[PlaceLine] = field(default_factory=list)
    url_lines: list[int] = field(default_factory=list)
    name_lines: list[str] = field(default_factory=list)  # lines before the first list/address
    form: Form = Form.UNKNOWN
    form_word: str = ""

    @property
    def first_ingredient_line(self) -> int | None:
        return self.ingredient_lists[0].index if self.ingredient_lists else None


def parse_label(text: str) -> ParsedLabel:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    label = ParsedLabel(text=text, lines=lines)
    for i, line in enumerate(lines):
        head = _INGR_HEAD_RE.search(line)
        if head:
            rest = line[head.end() :]
            label.ingredient_lists.append(IngredientList(i, rest, split_ingredients(rest)))
        amounts = find_amounts(line)
        if amounts:
            label.quantity_lines.append(QuantityLine(i, line, amounts))
        if _PLACE_RE.search(line):
            label.place_lines.append(
                PlaceLine(i, line, bool(_STREET_RE.search(line)), bool(_ZIP_RE.search(line)))
            )
        if _URL_RE.search(line) and not head:
            label.url_lines.append(i)

    # The product name: lines before the ingredients, skipping amounts, addresses and links.
    stop = label.first_ingredient_line if label.ingredient_lists else len(lines)
    skip = (
        {q.index for q in label.quantity_lines}
        | {p.index for p in label.place_lines}
        | set(label.url_lines)
    )
    label.name_lines = [line for i, line in enumerate(lines[:stop]) if i not in skip]
    label.form, label.form_word = product_form(label.name_lines)
    return label
