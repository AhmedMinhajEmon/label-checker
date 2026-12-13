"""Phase 3 eval: read every photo in the photo answer key, save the readings, print the score.

    uv run python -m evals.run_photos --reader tesseract       # OCR: free, runs on your PC
    uv run python -m evals.run_photos --limit 3                # Claude reader, smoke test
    uv run python -m evals.run_photos                          # all 36 photos (Opus 5.5)
    uv run python -m evals.run_photos --model claude-haiku-5-5 # same, cheaper model
    uv run python -m evals.run_photos --max-side 1024          # smaller images = cheaper
    uv run python -m evals.run_photos --check                  # also run the checker on each

Claude runs COST REAL MONEY: it prints an estimate and asks first (skip with --yes).
Results go to evals/results/photos/, so `python -m evals.photo_report` can re-grade them
for free whenever you fix the answer key.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import SimpleNamespace

from app import config
from app.checker import check_label_text
from app.images import DEFAULT_MAX_SIDE, prepare_image
from app.vision import check_label_photo, read_label
from evals.photo_dataset import DEFAULT_PHOTO_DATASET, PhotoCase, load_photo_dataset
from evals.photo_report import PHOTO_RESULTS, format_photo_report
from evals.run import cache_write_cost, typical_cost_per_check

# Photo checks vs text checks, measured 2026-12-13: $0.0301 vs $0.0173 per check.
PHOTO_CHECK_FACTOR = 1.75

# For the estimate: the reading prompt + JSON schema, and a typical answer (transcript,
# fields and some thinking at low effort). Check logs/reads.jsonl after a run and adjust.
PROMPT_TOKENS = 1500
OUTPUT_TOKENS = 1500

# OCR has no idea which panels it saw, so the checker gets a cautious, general note.
OCR_CONTEXT = (
    "This text came from OCR of a product photo, so it may contain reading mistakes, and "
    "the photo may show only part of the package. Don't report a part as missing "
    "(INGR_NOT_LISTED, BIZ_ADDRESS_MISSING, LABEL_MINIMAL) when it may be on a panel that "
    "isn't shown. You may use NETQ_NOT_VISIBLE, BIZ_NOT_VISIBLE, LABEL_NOT_SHOWN."
)


def estimate_cost(cases: list[PhotoCase], model: str, max_side: int, check: bool) -> float:
    price_in, price_out, *_ = config.PRICES.get(model) or config.PRICES[config.MODEL]
    image_tokens = sum(prepare_image(c.path, max_side=max_side).tokens for c in cases)
    reading = (
        (image_tokens + len(cases) * PROMPT_TOKENS) * price_in
        + len(cases) * OUTPUT_TOKENS * price_out
    ) / 1_000_000
    checking = 0.0
    if check:
        # The checker's cached prompt has usually expired between runs, so one check pays
        # to write it again. run_photos checks one photo first, so the others read it.
        checking = len(cases) * typical_cost_per_photo_check() + cache_write_cost()
    return reading + checking


def typical_cost_per_photo_check() -> float:
    """Mean checker cost of the last 36 photo checks in logs/checks.jsonl.

    Photo checks cost more than text checks (about $0.030 vs $0.017 on 2026-12-13): the photo
    instruction adds input, and photos give more findings, so longer answers. With no photo
    checks logged yet, scale the text figure by that ratio."""
    log = config.LOG_DIR / "checks.jsonl"
    rows = []
    if log.exists():
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    costs = [
        r["cost_usd"]
        for r in rows
        if r.get("photo") and r.get("model") == config.MODEL and r.get("cost_usd")
    ][-36:]
    if costs:
        return sum(costs) / len(costs)
    return typical_cost_per_check() * PHOTO_CHECK_FACTOR


def run_one(case: PhotoCase, args) -> dict:
    record = {
        "photo_id": case.photo_id,
        "reading": None,
        "reported": None,
        "violations": None,
        "cost_usd": None,
        "latency_ms": None,
        "image_tokens": None,
        "error": None,
    }
    started = time.perf_counter()
    try:
        if args.reader == "tesseract":
            from app.ocr import ocr_image

            text = ocr_image(case.path, preprocess=not args.no_preprocess)
            record["reading"] = {"transcript": text}
            record["cost_usd"] = 0.0
            if args.check and text.strip():
                result = check_label_text(text, context=OCR_CONTEXT)
                record["violations"] = [v.model_dump(mode="json") for v in result.violations]
                record["llm_violations"] = [
                    v.model_dump(mode="json") for v in result.llm_violations
                ]
                record["cost_usd"] = result.usage.cost_usd
            elif args.check:  # OCR found no text at all: same answer as the Claude path
                record["violations"] = [{"rule_id": "LABEL_NOT_SHOWN"}]
        else:
            options = dict(model=args.model, max_side=args.max_side, autocontrast=args.autocontrast)
            if args.check:
                result = check_label_photo(case.path, **options)
                reading = result.reading
                record["violations"] = [v.model_dump(mode="json") for v in result.violations]
                if result.check is not None:  # Phase 4: the LLM's answer before the rules
                    record["llm_violations"] = [
                        v.model_dump(mode="json") for v in result.check.llm_violations
                    ]
                record["cost_usd"] = result.cost_usd
            else:
                reading = read_label(case.path, **options)
                record["cost_usd"] = reading.usage.cost_usd
            record["reading"] = reading.model_dump(mode="json", exclude={"usage", "images"})
            record["image_tokens"] = sum(i.image_tokens for i in reading.images)
    except Exception as exc:  # noqa: BLE001 - one broken photo must not stop the eval
        record["error"] = repr(exc)
    record["latency_ms"] = round((time.perf_counter() - started) * 1000)
    if record["violations"] is not None:
        record["reported"] = sorted({v["rule_id"] for v in record["violations"]})
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=DEFAULT_PHOTO_DATASET)
    parser.add_argument("--reader", choices=["claude", "tesseract"], default="claude")
    parser.add_argument("--model", default=config.READER_MODEL, help="Claude reader model")
    parser.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE, help="pixels")
    parser.add_argument("--autocontrast", action="store_true", help="stretch contrast first")
    parser.add_argument("--no-preprocess", action="store_true", help="OCR on the raw photo")
    parser.add_argument("--check", action="store_true", help="also run the label checker")
    parser.add_argument("--limit", type=int, help="only the first N photos")
    parser.add_argument("--photos", help="comma-separated photo ids, e.g. S14_1,S28_2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--note", default="")
    parser.add_argument("--yes", action="store_true", help="don't ask before spending money")
    args = parser.parse_args()

    cases = load_photo_dataset(args.dataset)
    if args.photos:
        wanted = set(args.photos.split(","))
        cases = [c for c in cases if c.photo_id in wanted]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("No photos selected.")
        return 1

    if args.reader == "tesseract":
        name = "tesseract" + ("-raw" if args.no_preprocess else "")
        cost = len(cases) * typical_cost_per_check() if args.check else 0.0
        print(f"{len(cases)} photos with Tesseract OCR (free, on this computer).")
    else:
        name = f"{args.model}_{args.max_side}px" + ("_contrast" if args.autocontrast else "")
        cost = estimate_cost(cases, args.model, args.max_side, args.check)
        print(
            f"{len(cases)} photos, reader {args.model} (effort {config.READER_EFFORT}), "
            f"images up to {args.max_side}px."
        )
    if cost > 0:
        print(
            f"Estimated cost: ${cost:.2f}"
            + (" (incl. one checker call per photo)" if args.check else "")
        )
        if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
            print("Cancelled, nothing spent.")
            return 1

    started = time.perf_counter()
    records = []

    def show(record):
        records.append(record)
        status = f"ERROR {record['error']}" if record["error"] else "read"
        if record["reported"] is not None:
            status += f", {len(record['reported'])} rule ids"
        print(f"  [{len(records):>2}/{len(cases)}] {record['photo_id']:6} {status}")

    # With --check, check one photo alone first: it writes the checker's prompt cache, and
    # the parallel ones then read it. Started together, each would pay for its own write.
    first, rest = (cases[:1], cases[1:]) if args.check else ([], cases)
    for case in first:
        show(run_one(case, args))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(lambda c: run_one(c, args), rest):
            show(record)

    now = datetime.now(UTC)
    run_id = f"{now:%Y-%m-%dT%H%M}_{name}" + ("_check" if args.check else "")
    results = {
        "run_id": run_id,
        "created": now.isoformat(),
        "dataset": args.dataset,
        "reader": args.reader,
        "model": args.model if args.reader == "claude" else "tesseract",
        "effort": config.READER_EFFORT if args.reader == "claude" else None,
        "max_side": args.max_side if args.reader == "claude" else None,
        "checked": args.check,
        "checker_model": config.MODEL if args.check else None,
        "note": args.note,
        "seconds": round(time.perf_counter() - started),
        "records": records,
    }
    PHOTO_RESULTS.mkdir(parents=True, exist_ok=True)
    out = PHOTO_RESULTS / f"{run_id}.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print()
    print(format_photo_report(results))
    print(f"\nSaved: {out}")
    return 0


# Kept for tests: lets them build args without the command line.
def default_args(**changes) -> SimpleNamespace:
    base = dict(
        reader="claude", model=config.READER_MODEL, max_side=DEFAULT_MAX_SIDE,
        autocontrast=False, no_preprocess=False, check=False,
    )  # fmt: skip
    return SimpleNamespace(**(base | changes))


if __name__ == "__main__":
    sys.exit(main())
