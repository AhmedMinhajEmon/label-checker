"""Field-level graders for reading photos (Phase 3). Free: plain Python, no AI judge.

For each label part we compare what the reader returned with the answer key:

    correct         the key has a value and the reader's value matches it
    correct_absent  the part isn't in the photo and the reader said null / []
    wrong           the reader gave a value, but not the right one
    missed          the key has a value, the reader said null ("couldn't read it")
    made_up         the part isn't in the photo, but the reader filled it in anyway
    skipped         the key says SKIP (cut off or tiny): not graded

"made_up" is the dangerous one: a reader that invents an ingredient list makes the checker
judge words that are not on the label.

"Matches" is forgiving about spacing, capitals and punctuation, strict about words and
numbers. We split both texts into tokens (words and numbers) and ask what share of the
key's tokens the reader found. Net quantity needs all of them: "4 oz" is not "40 oz".
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from evals.photo_dataset import SKIP, PhotoCase

TEXT_FIELDS = ("product_name", "net_quantity", "business_info")
FIELDS = (*TEXT_FIELDS, "ingredients")
# Share of the key's tokens the reader must get. Names and addresses may be a little
# shorter or longer in a reading; amounts must be exact.
THRESHOLD = {"product_name": 0.8, "net_quantity": 1.0, "business_info": 0.8, "ingredients": 0.8}


def tokens(text: str | None) -> list[str]:
    """'Net Wt 4.5oz (127g)' -> ['net', 'wt', '4.5', 'oz', '127', 'g']"""
    if not text:
        return []
    text = text.lower().replace("’", "'").replace("'", "")
    return re.findall(r"\d*\.\d+|\d+|[a-z]+", text)


def token_recall(expected: str, got: str | None) -> float:
    """Share of the expected tokens that appear in `got` (order doesn't matter)."""
    want = Counter(tokens(expected))
    if not want:
        return 1.0
    have = Counter(tokens(got))
    return sum(min(n, have[t]) for t, n in want.items()) / sum(want.values())


def _alternatives(expected) -> list[str | None]:
    return expected if isinstance(expected, list) else [expected]


def grade_text(expected, got: str | None, threshold: float) -> str:
    if expected == SKIP:
        return "skipped"
    options = _alternatives(expected)
    values = [o for o in options if o is not None]
    if not got or not got.strip():
        return "correct_absent" if None in options else "missed"
    if any(token_recall(v, got) >= threshold for v in values):
        return "correct"
    return "made_up" if not values else "wrong"


@dataclass
class IngredientScore:
    expected: int = 0  # items in the key
    found: int = 0  # key items the reader got
    returned: int = 0  # items the reader returned
    supported: int = 0  # reader items that are really on the label


def grade_ingredients(expected, got: list[str]) -> tuple[str, IngredientScore]:
    got = [g for g in got if g.strip()]
    if expected == SKIP:
        return "skipped", IngredientScore()
    if expected is None:
        return ("made_up" if got else "correct_absent"), IngredientScore(returned=len(got))
    if not got:
        return "missed", IngredientScore(expected=len(expected))
    # Compare against the whole list as one text, so "Olive, Coconut & Palm Oils" counts
    # whether the reader kept it as one item or split it in three.
    got_all, key_all = " ".join(got), " ".join(expected)
    score = IngredientScore(
        expected=len(expected),
        found=sum(token_recall(e, got_all) >= THRESHOLD["ingredients"] for e in expected),
        returned=len(got),
        supported=sum(token_recall(g, key_all) >= THRESHOLD["ingredients"] for g in got),
    )
    good = score.found / score.expected >= 0.9 and score.supported / score.returned >= 0.9
    return ("correct" if good else "wrong"), score


@dataclass
class PhotoGrade:
    photo_id: str
    kind_ok: bool | None  # None when the reader gives no kind (OCR)
    fields: dict[str, str]  # field -> status (structured reading)
    in_transcript: dict[str, bool]  # field -> was the key's text in the transcript?
    ingredients: IngredientScore
    claims_found: int
    claims_expected: int
    error: str | None = None


def _key_text(case: PhotoCase, name: str) -> str | None:
    """The first real value in the key, for the transcript test."""
    value = getattr(case.expect, name)
    if value == SKIP or value is None:
        return None
    if name == "ingredients":
        return " ".join(value) if value else None
    return next((v for v in _alternatives(value) if v is not None), None)


def grade_reading(case: PhotoCase, reading: dict | None, error: str | None = None) -> PhotoGrade:
    """Grade one reading (a PhotoReading as a dict, or {'transcript': ...} for OCR)."""
    claims_expected = len(case.expect.claims)
    if error or reading is None:
        return PhotoGrade(
            case.photo_id, False, {f: "error" for f in FIELDS}, {}, IngredientScore(), 0,
            claims_expected, error or "no reading",
        )  # fmt: skip
    transcript = reading.get("transcript", "")
    label = reading.get("label")

    in_transcript = {}
    for name in FIELDS:
        text = _key_text(case, name)
        if text is not None:
            in_transcript[name] = token_recall(text, transcript) >= THRESHOLD[name]

    fields: dict[str, str] = {}
    ingredients = IngredientScore()
    claims_found = 0
    if label is not None:
        for name in TEXT_FIELDS:
            fields[name] = grade_text(getattr(case.expect, name), label.get(name), THRESHOLD[name])
        fields["ingredients"], ingredients = grade_ingredients(
            case.expect.ingredients, label.get("ingredients") or []
        )
        claims_text = " ".join(label.get("claims") or [])
        claims_found = sum(token_recall(c, claims_text) >= 0.8 for c in case.expect.claims)
    else:  # OCR: only a transcript, so claims are looked for there
        claims_found = sum(token_recall(c, transcript) >= 0.8 for c in case.expect.claims)

    kind = reading.get("photo_kind")
    return PhotoGrade(
        photo_id=case.photo_id,
        kind_ok=None if kind is None else kind in {k.value for k in case.kind},
        fields=fields,
        in_transcript=in_transcript,
        ingredients=ingredients,
        claims_found=claims_found,
        claims_expected=claims_expected,
    )


@dataclass
class ReadingSummary:
    photos: int
    errors: int
    field_status: dict[str, Counter] = field(default_factory=dict)  # field -> status counts
    field_accuracy: dict[str, float | None] = field(default_factory=dict)
    overall_accuracy: float | None = None
    made_up: int = 0
    absent_parts: int = 0  # graded parts the key says are not in the photo
    transcript_hits: dict[str, tuple[int, int]] = field(default_factory=dict)
    ingredient_recall: float | None = None
    ingredient_precision: float | None = None
    claims_recall: float | None = None
    kind_accuracy: float | None = None


def _ratio(top: int, bottom: int) -> float | None:
    return top / bottom if bottom else None


def summarize_readings(grades: list[PhotoGrade]) -> ReadingSummary:
    status: dict[str, Counter] = defaultdict(Counter)
    hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    ing = IngredientScore()
    for g in grades:
        for name, s in g.fields.items():
            status[name][s] += 1
        for name, ok in g.in_transcript.items():
            hits[name][0] += ok
            hits[name][1] += 1
        ing.expected += g.ingredients.expected
        ing.found += g.ingredients.found
        ing.returned += g.ingredients.returned
        ing.supported += g.ingredients.supported

    def accuracy(c: Counter) -> float | None:
        graded = sum(n for s, n in c.items() if s != "skipped")
        return _ratio(c["correct"] + c["correct_absent"], graded)

    total = sum((status[f] for f in status), Counter())
    kinds = [g.kind_ok for g in grades if g.kind_ok is not None]
    return ReadingSummary(
        photos=len(grades),
        errors=sum(1 for g in grades if g.error),
        field_status=dict(status),
        field_accuracy={f: accuracy(status[f]) for f in FIELDS if f in status},
        overall_accuracy=accuracy(total) if status else None,
        made_up=total["made_up"],
        absent_parts=total["made_up"] + total["correct_absent"],
        transcript_hits={f: (h[0], h[1]) for f, h in hits.items()},
        ingredient_recall=_ratio(ing.found, ing.expected),
        ingredient_precision=_ratio(ing.supported, ing.returned),
        claims_recall=_ratio(
            sum(g.claims_found for g in grades), sum(g.claims_expected for g in grades)
        ),
        kind_accuracy=_ratio(sum(kinds), len(kinds)),
    )
