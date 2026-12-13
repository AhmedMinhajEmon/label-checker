"""Run the label checker over the golden dataset, save the answers, print the score report.

    uv run python -m evals.run --limit 3        # cheap smoke test (3 checks)
    uv run python -m evals.run                  # whole dataset once
    uv run python -m evals.run --repeats 3      # each label 3 times: measures flakiness
    uv run python -m evals.run --cases S13,S14  # only some cases

COSTS REAL MONEY. It prints the estimated cost and asks before it starts (skip with --yes).
Answers are saved to evals/results/<time>_<model>_<effort>.json, so you can re-grade
them later for free with `python -m evals.report`.
"""

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from app import config
from app.checker import check_label_text
from evals.dataset import DEFAULT_DATASET, EvalCase, load_dataset
from evals.graders import summarize
from evals.report import RESULTS, format_report, grade_results

# Used for the estimate only when logs/checks.jsonl has no history yet.
FALLBACK_COST_PER_CHECK = 0.03
# The cached part of every request (rules + JSON schema), in tokens. See logs/checks.jsonl.
CACHED_PROMPT_TOKENS = 6100


def typical_cost_per_check() -> float:
    """Mean cost of the last 20 real checks, from logs/checks.jsonl."""
    log = config.LOG_DIR / "checks.jsonl"
    if not log.exists():
        return FALLBACK_COST_PER_CHECK
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()[-20:]]
    # Only warm-cache checks: a cold one pays the one-off cache write, counted separately.
    costs = [
        r["cost_usd"]
        for r in rows
        if r.get("model") == config.MODEL and r.get("cache_read_tokens", 0) > 0
    ]
    return statistics.mean(costs) if costs else FALLBACK_COST_PER_CHECK


def cache_write_cost() -> float:
    """One-off cost of writing the prompt cache (it expires after 5 idle minutes)."""
    price_write = config.PRICES[config.MODEL][3]
    return CACHED_PROMPT_TOKENS * price_write / 1_000_000


def run_one(case: EvalCase, repeat: int) -> dict:
    record = {
        "case_id": case.case_id,
        "repeat": repeat,
        "reported": [],
        "violations": [],
        "cost_usd": None,
        "latency_ms": None,
        "error": None,
    }
    try:
        result = check_label_text(case.text)
    except Exception as exc:  # noqa: BLE001 - one broken check must not stop the whole eval
        record["error"] = repr(exc)
        return record
    record["reported"] = sorted({v.rule_id.value for v in result.violations})
    record["violations"] = [v.model_dump(mode="json") for v in result.violations]
    # Phase 4: what the LLM said before the rules engine, so `report --rules` can compare.
    record["llm_violations"] = [v.model_dump(mode="json") for v in result.llm_violations]
    record["cost_usd"] = result.usage.cost_usd
    record["latency_ms"] = result.usage.latency_ms
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--repeats", type=int, default=1, help="run each case N times")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--cases", help="comma-separated case ids, e.g. S13,S14")
    parser.add_argument("--workers", type=int, default=4, help="checks running at once")
    parser.add_argument("--note", default="", help="saved with the results, e.g. 'baseline'")
    parser.add_argument("--yes", action="store_true", help="don't ask before spending money")
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c.case_id in wanted]
    if args.limit:
        cases = cases[: args.limit]
    jobs = [(c, r) for r in range(1, args.repeats + 1) for c in cases]

    estimate = len(jobs) * typical_cost_per_check() + cache_write_cost()
    print(
        f"{len(cases)} cases x {args.repeats} repeat(s) = {len(jobs)} checks on "
        f"{config.MODEL} (effort {config.EFFORT}). Estimated cost: ${estimate:.2f}"
    )
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        print("Cancelled, nothing spent.")
        return 1

    started = time.perf_counter()
    records = []

    def show(record):
        records.append(record)
        status = "ERROR" if record["error"] else f"{len(record['reported'])} rule ids"
        where = f"[{len(records):>3}/{len(jobs)}] {record['case_id']:8} run {record['repeat']}"
        print(f"  {where}: {status}")

    # Warm the prompt cache with ONE check first. If several checks start at the same
    # moment on a cold cache, each pays the cache write (125% price) and none reads it.
    show(run_one(*jobs[0]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(lambda job: run_one(*job), jobs[1:]):
            show(record)

    now = datetime.now(UTC)
    run_id = f"{now:%Y-%m-%dT%H%M}_{config.MODEL}_{config.EFFORT}"
    results = {
        "run_id": run_id,
        "created": now.isoformat(),
        "dataset": args.dataset,
        "model": config.MODEL,
        "effort": config.EFFORT,
        "rules": config.USE_RULES,
        "repeats": args.repeats,
        "note": args.note,
        "seconds": round(time.perf_counter() - started),
        "records": records,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{run_id}.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")

    grades = grade_results(results)
    print()
    print(format_report(results, grades, summarize(grades)))
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
