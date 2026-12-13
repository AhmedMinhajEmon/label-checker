"""Turn Phase 1's 50-run log into an eval result, so it can be scored for free.

run_checks.py cycled through data/phase1/label_texts.jsonl in order, and every check wrote
one line (with its rule ids) to logs/checks.jsonl. So the last 50 log lines line up with
samples 1, 2, ..., 12, 1, 2, ... That lets us grade checks we already paid for.

    uv run python scripts/replay_phase1_logs.py
    uv run python -m evals.report evals/results/phase1-replay.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import LOG_DIR, ROOT  # noqa: E402

RUN_LENGTH = 50
SAMPLES = ROOT / "data" / "phase1" / "label_texts.jsonl"
OUT = ROOT / "evals" / "results" / "phase1-replay.json"


def main() -> int:
    samples = [json.loads(line) for line in SAMPLES.read_text(encoding="utf-8").splitlines()]
    logs = [json.loads(line) for line in (LOG_DIR / "checks.jsonl").read_text().splitlines()]
    if len(logs) < RUN_LENGTH:
        sys.exit(f"Need at least {RUN_LENGTH} log lines, found {len(logs)}")
    run = logs[-RUN_LENGTH:]

    seen = Counter()
    records = []
    for i, row in enumerate(run):
        case_id = samples[i % len(samples)]["sample_id"]
        seen[case_id] += 1
        records.append(
            {
                "case_id": case_id,
                "repeat": seen[case_id],
                "reported": row["rule_ids"],
                "violations": [],
                "cost_usd": row["cost_usd"],
                "latency_ms": row["latency_ms"],
                "error": None,
            }
        )

    results = {
        "run_id": "phase1-replay",
        "created": run[-1]["ts"],
        "dataset": "labels_v0",
        "model": run[-1]["model"],
        "effort": "medium",
        "repeats": max(seen.values()),
        "note": "Phase 1's 50-run, re-graded from logs (12 labels, 4-5 runs each)",
        "records": records,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({len(records)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
