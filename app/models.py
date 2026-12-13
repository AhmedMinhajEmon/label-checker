"""Data shapes for the label checker.

Everything the LLM returns is validated against these pydantic models, so the rest
of the code can trust the types. The rule ids are the same ones used in
data/phase0/violations.csv, so Phase 2 evals can compare them directly.
"""

from enum import StrEnum

from pydantic import BaseModel, Field


class Severity(StrEnum):
    HIGH = "high"  # legal risk now (drug claim, missing required info)
    MEDIUM = "medium"  # clear rule break that needs fixing before printing
    LOW = "low"  # format or best-practice problem
    INFO = "info"  # could not verify from the text we were given


class LabelField(StrEnum):
    """Which part of the label a violation is about."""

    PRODUCT_NAME = "product_name"
    NET_QUANTITY = "net_quantity"
    INGREDIENTS = "ingredients"
    BUSINESS_INFO = "business_info"
    CLAIMS = "claims"
    WHOLE_LABEL = "whole_label"


class RuleId(StrEnum):
    """Stable rule ids. Add new ones deliberately: evals compare these strings."""

    # Claims: soap / cosmetic / drug
    CLAIM_DRUG = "CLAIM_DRUG"
    CLAIM_DISCLAIMER_NO_CURE = "CLAIM_DISCLAIMER_NO_CURE"
    CLAIM_BEFORE_AFTER = "CLAIM_BEFORE_AFTER"
    CLAIM_TESTIMONIAL = "CLAIM_TESTIMONIAL"
    CLAIM_GRAY = "CLAIM_GRAY"
    CLAIM_MISLEADING = "CLAIM_MISLEADING"
    CLAIM_DISPARAGING = "CLAIM_DISPARAGING"
    CLAIM_FREE_FROM = "CLAIM_FREE_FROM"
    CLAIM_ORGANIC = "CLAIM_ORGANIC"
    CLAIM_SOAP_LOST = "CLAIM_SOAP_LOST"
    CLAIM_SOAP_TO_COSMETIC = "CLAIM_SOAP_TO_COSMETIC"
    CLAIM_WATCH_INGREDIENT = "CLAIM_WATCH_INGREDIENT"
    DRUG_ACTIVE = "DRUG_ACTIVE"
    IDENTITY_MISLEADING = "IDENTITY_MISLEADING"

    # Net quantity
    NETQ_WRONG_UNIT = "NETQ_WRONG_UNIT"
    NETQ_FORMAT = "NETQ_FORMAT"
    NETQ_US_UNITS_MISSING = "NETQ_US_UNITS_MISSING"
    NETQ_CONVERSION_ERROR = "NETQ_CONVERSION_ERROR"
    NETQ_APPROX = "NETQ_APPROX"
    NETQ_CONTAINER_SIZE = "NETQ_CONTAINER_SIZE"
    NETQ_MISSING_FRONT = "NETQ_MISSING_FRONT"
    NETQ_PLACEMENT = "NETQ_PLACEMENT"
    NETQ_NOT_VISIBLE = "NETQ_NOT_VISIBLE"

    # Ingredients
    INGR_NON_INCI = "INGR_NON_INCI"
    INGR_GENERIC = "INGR_GENERIC"
    INGR_UNNAMED = "INGR_UNNAMED"
    INGR_TRADE_NAME = "INGR_TRADE_NAME"
    INGR_MAY_CONTAIN = "INGR_MAY_CONTAIN"
    INGR_ALTERNATIVES = "INGR_ALTERNATIVES"
    INGR_DUPLICATE = "INGR_DUPLICATE"
    INGR_INCOMPLETE = "INGR_INCOMPLETE"
    INGR_INCONSISTENT = "INGR_INCONSISTENT"
    INGR_MISSING = "INGR_MISSING"
    INGR_NOT_LISTED = "INGR_NOT_LISTED"

    # Business name and address
    BIZ_ADDRESS_MISSING = "BIZ_ADDRESS_MISSING"
    BIZ_ADDRESS_INCOMPLETE = "BIZ_ADDRESS_INCOMPLETE"
    BIZ_MFD_FOR = "BIZ_MFD_FOR"
    BIZ_INCONSISTENT = "BIZ_INCONSISTENT"
    BIZ_NOT_VISIBLE = "BIZ_NOT_VISIBLE"

    # Whole label / evidence quality
    LABEL_MINIMAL = "LABEL_MINIMAL"
    LABEL_NOT_SHOWN = "LABEL_NOT_SHOWN"
    IMAGE_NOT_REAL = "IMAGE_NOT_REAL"
    RESALE_LABELING = "RESALE_LABELING"


class Label(BaseModel):
    """The label's contents, pulled out of the raw text. None means 'not on the label'."""

    product_name: str | None = Field(description="Identity statement, e.g. 'Whipped Body Butter'")
    net_quantity: str | None = Field(description="Exactly as printed, e.g. 'Net Wt 4 oz (113 g)'")
    ingredients: list[str] = Field(description="Ingredients in the printed order, as printed")
    business_info: str | None = Field(description="Business name and address as printed")
    claims: list[str] = Field(description="Every marketing or benefit phrase, quoted exactly")


class Violation(BaseModel):
    rule_id: RuleId
    field: LabelField
    severity: Severity
    evidence: str = Field(description="The exact words from the label that break the rule")
    explanation: str = Field(description="One or two plain sentences: why this is a problem")
    suggested_fix: str = Field(description="Concrete replacement text or action")


class LabelCheck(BaseModel):
    """What we ask the LLM to return. Kept separate so the schema has no cost fields."""

    label: Label
    violations: list[Violation]


class CheckUsage(BaseModel):
    """Cost and speed of one check. Filled in by our code, never by the model."""

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float
    latency_ms: int
    attempts: int = 1


class CheckResult(LabelCheck):
    """`violations` is the final answer. With the rules engine on (Phase 4) it is code's
    verdict where code is sure plus the LLM's for everything else; `llm_violations` keeps
    what the LLM said on its own, and `code_decided` lists the rules code settled."""

    usage: CheckUsage
    llm_violations: list[Violation] = []
    code_decided: list[RuleId] = []


# ---------------------------------------------------------------- Phase 3: reading photos


class PhotoKind(StrEnum):
    LABEL = "label"  # a product label with readable text
    MARKETING = "marketing"  # an ad, review, before/after or comparison graphic
    NO_LABEL = "no_label"  # a product with no label, or a label too small to read


class Readability(StrEnum):
    """How much of one label part the photo lets us read. This is our 'uncertainty'."""

    READ = "read"  # fully visible and legible
    PARTLY = "partly"  # cut off, curved away, blurred or covered in places
    NOT_VISIBLE = "not_visible"  # not in the photo (maybe on a panel we weren't shown)


class FieldReadability(BaseModel):
    product_name: Readability
    net_quantity: Readability
    ingredients: Readability
    business_info: Readability


class PhotoReading(BaseModel):
    """What we ask the vision model to return for one or more photos of one product."""

    photo_kind: PhotoKind
    products_in_photo: int = Field(description="How many separate products are shown")
    panels_shown: list[str] = Field(
        description="Which sides of the package can be seen, from: front, back, side, lid, "
        "bottom, full wrap, marketing graphic"
    )
    transcript: str = Field(
        description="Every word on the product and packaging, as printed, one line per line "
        "of text. Write [?] for a word you can't make out. Leave out words that are only "
        "photo decoration (e.g. 'New designe' script added over the photo)."
    )
    label: Label = Field(
        description="The fields of the main product. null / [] when not visible. Never fill "
        "a field from memory or from what is usual for this kind of product."
    )
    readability: FieldReadability
    pictures_with_claims: list[str] = Field(
        default_factory=list,
        description="Pictures that make a claim without words, a few words each: a "
        "before/after comparison, skin shown clearing up, a rash or wound, a medical symbol. "
        "[] if none. Not decoration like flowers or the product itself.",
    )
    looks_like_mockup: bool = Field(
        description="True if the image looks computer-generated or a design mock-up rather "
        "than a photo of a real, printed label"
    )
    notes: str = Field(description="Short: glare, curved text, cut-off panels, tiny print")


class ImageInfo(BaseModel):
    file: str
    original_size: tuple[int, int]
    sent_size: tuple[int, int]
    image_tokens: int


class ReadResult(PhotoReading):
    images: list[ImageInfo]
    usage: CheckUsage


class PhotoCheckResult(BaseModel):
    """Photo path end to end: what we read, then what the text checker found in it."""

    reading: ReadResult
    check: CheckResult | None  # None when nothing readable was found (no call made)
    violations: list[Violation]
    cost_usd: float
