"""check_label_text: paste label text, get a validated CheckResult back.

Flow: build the request -> Claude answers in our JSON schema (structured outputs) ->
pydantic validates it -> the rules engine checks the same text in code and its sure answers
replace the LLM's (Phase 4) -> we add cost and latency -> we log one JSON line per check.
"""

import json
import logging
import time
from datetime import UTC, datetime

import anthropic
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app import config
from app.models import CheckResult, CheckUsage, LabelCheck
from app.prompts import SYSTEM_PROMPT
from app.rules import merge, run_rules

logger = logging.getLogger("label_checker")

# Lets a request the main model declines be finished by another model on the server
# (rare for this task, but cheap insurance).
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class CheckError(Exception):
    """The model answered but we could not get a valid LabelCheck out of it."""


_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    # Created lazily so importing this module (e.g. in tests) needs no API key.
    # The SDK already retries 429 / 5xx / connection errors with backoff (max_retries).
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=3, timeout=120.0)
    return _client


def estimate_cost(model: str, usage) -> float:
    """US$ cost of one response, from its token counts."""
    prices = config.PRICES.get(model) or config.PRICES[config.MODEL]
    price_in, price_out, price_cache_read, price_cache_write = prices
    cache_read = usage.cache_read_input_tokens or 0
    cache_write = usage.cache_creation_input_tokens or 0
    dollars = (
        usage.input_tokens * price_in
        + usage.output_tokens * price_out
        + cache_read * price_cache_read
        + cache_write * price_cache_write
    )
    return round(dollars / 1_000_000, 6)


def _call_model(text: str, context: str | None = None):
    """One API call. Raises CheckError if the answer can't be used."""
    messages = [{"role": "user", "content": f"<label>\n{text}\n</label>"}]
    if context:
        # A system message *inside* the conversation: our own instructions for this one
        # check (e.g. "this text came from a photo"). It sits after the cached system prompt,
        # so the cache still works and the text-only path is unchanged.
        messages.append({"role": "system", "content": context})
    response = get_client().beta.messages.parse(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        # The cache breakpoint sits at the end of the system prompt, so every check (whatever
        # the label) reuses the cached rules + schema. A breakpoint after the label would only
        # help when the exact same label is checked again.
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        messages=messages,
        output_format=LabelCheck,  # pydantic model -> JSON Schema -> guaranteed shape
        output_config={"effort": config.EFFORT},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise CheckError(f"model declined the request ({response.stop_details})")
    if response.stop_reason == "max_tokens":
        raise CheckError("answer was cut off at max_tokens")
    if response.parsed_output is None:
        raise CheckError(f"no parsed output (stop_reason={response.stop_reason})")
    return response


def check_label_text(text: str, context: str | None = None) -> CheckResult:
    """Check one label's text against the labeling rules.

    context: extra instructions for this check only. The photo path (app/vision.py) uses it
    to say which parts of the package the photo showed.
    """
    if not text.strip():
        raise ValueError("label text is empty")

    attempts = 0

    # validate -> retry: if the answer is unusable, ask again (up to 3 tries in total).
    @retry(
        retry=retry_if_exception_type((CheckError, ValidationError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=10),
        reraise=True,
    )
    def attempt():
        nonlocal attempts
        attempts += 1
        return _call_model(text, context)

    started = time.perf_counter()
    response = attempt()
    latency_ms = round((time.perf_counter() - started) * 1000)

    usage = CheckUsage(
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cache_read_tokens=response.usage.cache_read_input_tokens or 0,
        cache_write_tokens=response.usage.cache_creation_input_tokens or 0,
        cost_usd=estimate_cost(response.model, response.usage),
        latency_ms=latency_ms,
        attempts=attempts,
    )
    result = CheckResult(**response.parsed_output.model_dump(), usage=usage)
    result.llm_violations = list(result.violations)
    if config.USE_RULES:
        # A context means the text came from a photo: a missing part may just be out of shot.
        report = run_rules(text, photo=context is not None)
        result.violations = merge(result.llm_violations, report)
        result.code_decided = sorted(report.decided)
    _log_check(result, request_id=getattr(response, "_request_id", None), photo=bool(context))
    return result


def _log_check(result: CheckResult, request_id: str | None, photo: bool = False) -> None:
    """Structured log: one JSON object per check, to the console and logs/checks.jsonl."""
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "event": "label_checked",
        "request_id": request_id,
        "photo": photo,
        "violations": len(result.violations),
        "rule_ids": sorted({v.rule_id.value for v in result.violations}),
        "llm_rule_ids": sorted({v.rule_id.value for v in result.llm_violations}),
        "code_decided": len(result.code_decided),
        **result.usage.model_dump(),
    }
    logger.info(json.dumps(record))
    config.LOG_DIR.mkdir(exist_ok=True)
    with open(config.LOG_DIR / "checks.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
