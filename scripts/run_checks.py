"""Phase 1 'done when' check: run N label checks in a row and report validity, cost, latency.

    uv run python scripts/run_checks.py            # 50 checks over data/phase1/label_texts.jsonl
    uv run python scripts/run_checks.py -n 3       # quick smoke test first (cheap)

Costs real money: about 50 x the per-check cost. Run -n 3 first to see the price.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.checker import CheckError, check_label_text  # noqa: E402
from app.config import ROOT  # noqa: E402
from app.models import CheckResult  # noqa: E402

SAMPLES = ROOT / "data" / "phase1" / "label_texts.jsonl"


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=50, help="number of checks to run")
    args = parser.parse_args()

    samples = [json.loads(line) for line in SAMPLES.read_text(encoding="utf-8").splitlines()]
    costs, latencies, failures = [], [], []

    print(f"{'#':>3}  {'sample':8} {'ok':3} {'viol':>4} {'cost $':>9} {'ms':>7}  rule ids")
    for i in range(args.n):
        sample = samples[i % len(samples)]
        try:
            result = check_label_text(sample["text"])
            # Round-trip through JSON: proves the object is a valid CheckResult end to end.
            CheckResult.model_validate_json(result.model_dump_json())
        except (CheckError, ValidationError, Exception) as exc:  # noqa: BLE001
            failures.append((i + 1, sample["sample_id"], repr(exc)))
            print(f"{i + 1:>3}  {sample['sample_id']:8} NO   {exc!r}")
            continue
        u = result.usage
        costs.append(u.cost_usd)
        latencies.append(u.latency_ms)
        rules = ",".join(sorted({v.rule_id.value for v in result.violations}))
        print(
            f"{i + 1:>3}  {sample['sample_id']:8} yes {len(result.violations):>4} "
            f"{u.cost_usd:>9.5f} {u.latency_ms:>7}  {rules}"
        )

    print("\n=== Summary ===")
    print(f"valid CheckResults: {len(costs)}/{args.n}")
    if costs:
        print(f"cost per check:  mean ${statistics.mean(costs):.4f}  total ${sum(costs):.4f}")
        print(
            f"latency (ms):    p50 {percentile(latencies, 50):.0f}  "
            f"p95 {percentile(latencies, 95):.0f}  max {max(latencies)}"
        )
    for n, sid, err in failures:
        print(f"FAILED #{n} {sid}: {err}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
