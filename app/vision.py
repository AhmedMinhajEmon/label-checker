"""Phase 3: read a label from photos, then check it with the Phase 1 text checker.

    photo(s) --prepare_image--> image blocks --Claude (vision)--> PhotoReading
             (rotate, resize)                  (structured output)     |
                                                                       v
                              reading_to_text + photo_context --> check_label_text()

Two separate calls on purpose. Reading and checking are different jobs, so each can be
measured on its own (evals/run_photos.py) and swapped on its own (a cheaper reader model,
or OCR, without touching the checker).
"""

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app import checker, config
from app.checker import FALLBACK_BETA, CheckError, check_label_text, estimate_cost
from app.images import DEFAULT_MAX_SIDE, prepare_image
from app.models import (
    CheckUsage,
    ImageInfo,
    LabelField,
    PhotoCheckResult,
    PhotoKind,
    PhotoReading,
    Readability,
    ReadResult,
    RuleId,
    Severity,
    Violation,
)

logger = logging.getLogger("label_checker")

READ_PROMPT = """\
You read the packaging of handmade soap and cosmetic products from photos, for a tool that \
checks labels against US FDA labeling rules. You only read; another step does the checking.

Rules:
- Copy text exactly as printed: same spelling, same capitals, same numbers and units. Do not \
fix typos, convert units or expand abbreviations. "4 fl. oz." stays "4 fl. oz.".
- Never guess. If a word is unreadable write [?]. If a part of the label is not in the \
photo, return null (or []) for it and mark it not_visible. A missing ingredient list on a \
front-only photo is normal: say not_visible, don't invent one.
- Ingredients: one list item per ingredient, in printed order, including any parenthesis \
that belongs to it, e.g. "Cocoa Butter (Theobroma cocoa)". Drop the word "Ingredients:".
- business_info: the business name together with any city, state, street, ZIP, phone or \
website printed with it.
- claims: every marketing or benefit phrase printed on the product or graphic, quoted \
exactly ("All Natural", "relieves itch", "Sulfate Free"). A customer review shown in a \
graphic counts as a claim too.
- Several products in one photo: fill `label` for the most prominent one (or the leftmost \
if equal) and put the text of all of them in the transcript.
- Text added over the photo by the seller (a banner, a review, a comparison chart) is part \
of the marketing: transcribe it, and use photo_kind "marketing" when that is the main thing \
shown.
- photo_kind "no_label": no package or printed label is shown at all, e.g. a bare soap bar. \
A caption the seller added over such a photo doesn't make it a label or a marketing graphic.
- Pictures can make claims too. Describe any picture that promises a result without words \
in pictures_with_claims: e.g. "side-by-side photos of an arm with red, scaly patches, then \
clear skin (before/after)". Describe what is shown; don't name a disease you can't see.
"""

# Our own instructions for the checker when its text came from photos. Without this, the
# checker treats the text as the WHOLE label and reports "no ingredient list" for every
# front-only photo.
PHOTO_CONTEXT = """\
This label text was read from product photos, not typed in by the maker. The photos showed \
these panels: {panels}. Readable label parts: {shown}. Not in the photos: {not_shown}.
For this check only:
- Don't report a part as missing (INGR_NOT_LISTED, BIZ_ADDRESS_MISSING, LABEL_MINIMAL) when \
it may be on a panel the photos don't show. You may use NETQ_NOT_VISIBLE or BIZ_NOT_VISIBLE \
(severity info) for a part that is not visible.
- NETQ_MISSING_FRONT is right only when the front panel is shown and has no net quantity.
- You may use the photo-only rule ids: NETQ_NOT_VISIBLE, BIZ_NOT_VISIBLE, LABEL_NOT_SHOWN, \
IMAGE_NOT_REAL.{mockup}
- A word in [?] could not be read: never base a violation on it.
- A line starting "[Picture]" describes an image, not printed text. Judge it as a claim: a \
before/after picture of a skin problem is CLAIM_BEFORE_AFTER, even with no words."""

PART_NAMES = {
    "product_name": "the product name",
    "net_quantity": "the net quantity",
    "ingredients": "an ingredient list",
    "business_info": "business name and place",
}


class ReadError(Exception):
    """The model answered but we could not get a valid PhotoReading out of it."""


def _call_model(content: list[dict], model: str, effort: str):
    kwargs = {}
    if not model.startswith("claude-haiku"):
        # Server-side fallback if the model declines; Haiku 5.5 doesn't offer it.
        kwargs = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    response = checker.get_client().beta.messages.parse(
        model=model,
        max_tokens=config.MAX_TOKENS,
        system=READ_PROMPT,
        messages=[{"role": "user", "content": content}],
        output_format=PhotoReading,
        output_config={"effort": effort},
        **kwargs,
    )
    if response.stop_reason == "refusal":
        raise ReadError(f"model declined the request ({response.stop_details})")
    if response.stop_reason == "max_tokens":
        raise ReadError("answer was cut off at max_tokens")
    if response.parsed_output is None:
        raise ReadError(f"no parsed output (stop_reason={response.stop_reason})")
    return response


def read_label(
    photos: str | Path | list[str | Path],
    model: str | None = None,
    effort: str | None = None,
    max_side: int = DEFAULT_MAX_SIDE,
    autocontrast: bool = False,
) -> ReadResult:
    """Read one product's label from one or more photos (e.g. front + back)."""
    paths = [Path(p) for p in (photos if isinstance(photos, list) else [photos])]
    if not paths:
        raise ValueError("no photos given")
    model = model or config.READER_MODEL
    effort = effort or config.READER_EFFORT

    prepared = [prepare_image(p, max_side=max_side, autocontrast=autocontrast) for p in paths]
    content: list[dict] = []
    for n, (path, image) in enumerate(zip(paths, prepared, strict=True), start=1):
        content.append({"type": "text", "text": f"Photo {n} ({path.name}):"})
        content.append(image.as_content_block())
    content.append({"type": "text", "text": "Read the label in these photos."})

    attempts = 0

    @retry(
        retry=retry_if_exception_type((ReadError, ValidationError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=10),
        reraise=True,
    )
    def attempt():
        nonlocal attempts
        attempts += 1
        return _call_model(content, model, effort)

    started = time.perf_counter()
    response = attempt()
    usage = CheckUsage(
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cache_read_tokens=response.usage.cache_read_input_tokens or 0,
        cache_write_tokens=response.usage.cache_creation_input_tokens or 0,
        cost_usd=estimate_cost(response.model, response.usage),
        latency_ms=round((time.perf_counter() - started) * 1000),
        attempts=attempts,
    )
    images = [
        ImageInfo(
            file=p.name,
            original_size=im.original_size,
            sent_size=im.sent_size,
            image_tokens=im.tokens,
        )
        for p, im in zip(paths, prepared, strict=True)
    ]
    result = ReadResult(**response.parsed_output.model_dump(), images=images, usage=usage)
    _log_read(result, request_id=getattr(response, "_request_id", None))
    return result


def reading_to_text(reading: PhotoReading) -> str:
    """The text we hand to the checker: the transcript word for word, then any picture that
    makes a claim without words (a before/after photo has no text for the checker to see)."""
    lines = [reading.transcript.strip()]
    lines += [f"[Picture] {p.strip()}" for p in reading.pictures_with_claims if p.strip()]
    return "\n".join(line for line in lines if line)


def photo_context(reading: PhotoReading) -> str:
    """Tell the checker which parts of the package the photos did and didn't show."""
    seen = reading.readability.model_dump()
    shown = [PART_NAMES[k] for k, v in seen.items() if v != Readability.NOT_VISIBLE]
    partly = [PART_NAMES[k] for k, v in seen.items() if v == Readability.PARTLY]
    not_shown = [PART_NAMES[k] for k, v in seen.items() if v == Readability.NOT_VISIBLE]
    shown_text = ", ".join(shown) or "no label parts"
    if partly:
        shown_text += f" (only partly readable: {', '.join(partly)})"
    mockup = (
        "\n- The reader thinks this image is a computer-made mock-up, not a real label: "
        "report IMAGE_NOT_REAL."
        if reading.looks_like_mockup
        else ""
    )
    return PHOTO_CONTEXT.format(
        panels=", ".join(reading.panels_shown) or "unknown",
        shown=shown_text,
        not_shown=", ".join(not_shown) or "nothing",
        mockup=mockup,
    )


def check_label_photo(photos, **read_options) -> PhotoCheckResult:
    """Photo in, violations out: read_label() then check_label_text()."""
    reading = read_label(photos, **read_options)
    text = reading_to_text(reading)
    if reading.photo_kind == PhotoKind.NO_LABEL or not text:
        # Nothing to check, so don't pay for a second call: report it ourselves.
        no_label = Violation(
            rule_id=RuleId.LABEL_NOT_SHOWN,
            field=LabelField.WHOLE_LABEL,
            severity=Severity.INFO,
            evidence="(no readable label in the photo)",
            explanation="We couldn't find label text to check in this photo.",
            suggested_fix="Send a clear photo of each side of the label.",
        )
        return PhotoCheckResult(
            reading=reading, check=None, violations=[no_label], cost_usd=reading.usage.cost_usd
        )
    check = check_label_text(text, context=photo_context(reading))
    return PhotoCheckResult(
        reading=reading,
        check=check,
        violations=check.violations,
        cost_usd=round(reading.usage.cost_usd + check.usage.cost_usd, 6),
    )


def _log_read(result: ReadResult, request_id: str | None) -> None:
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "event": "label_read",
        "request_id": request_id,
        "files": [i.file for i in result.images],
        "image_tokens": sum(i.image_tokens for i in result.images),
        "photo_kind": result.photo_kind.value,
        **result.usage.model_dump(),
    }
    logger.info(json.dumps(record))
    config.LOG_DIR.mkdir(exist_ok=True)
    with open(config.LOG_DIR / "reads.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# Re-exported so callers can catch every "the model answer was unusable" error in one place.
__all__ = ["CheckError", "ReadError", "check_label_photo", "read_label", "reading_to_text"]
