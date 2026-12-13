"""Score regulation search (Phase 4). Did we find the right part of the rules?

    uv run python -m evals.run_regulations              # search only: FREE
    uv run python -m evals.run_regulations --answer     # also ask Claude: COSTS MONEY

Search metrics (free):
    hit@1 / hit@3 / hit@5   the expected source is in the top 1 / 3 / 5 results
    MRR                     mean of 1/rank of the first right result (1.0 = always first)

Answer metric (--answer): "cites the right source" = at least one citation in Claude's answer
points at an expected source. Read the answers too: a right citation doesn't make the answer
right. Saved to evals/results/regulations/.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from app import config
from app.regulations import DB_PATH, answer_question, build_index, search_regulations

DATASET = Path(__file__).resolve().parent / "datasets" / "regulation_questions_v0.jsonl"
RESULTS = Path(__file__).resolve().parent / "results" / "regulations"
COST_PER_ANSWER = {"claude-opus-5-5": 0.02, "claude-haiku-5-5": 0.001}


def matches(citation: str, expect: list[str]) -> bool:
    """'21 CFR 701.13(f)' matches an expected '21 CFR 701.13'; an FDA page matches by title."""
    return any(citation == e or citation.startswith(e + "(") or citation.startswith(e + ".")
               or citation.startswith(e + ":") or (e.endswith(tuple("0123456789"))
               and citation.startswith(e) and not citation[len(e):len(e) + 1].isdigit())
               for e in expect)  # fmt: skip


def first_rank(citations: list[str], expect: list[str]) -> int | None:
    for rank, citation in enumerate(citations, 1):
        if matches(citation, expect):
            return rank
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answer", action="store_true", help="also get cited answers (paid)")
    parser.add_argument("--model", default=config.MODEL)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    if not DB_PATH.exists():
        print(f"Indexed {build_index()} chunks.")
    questions = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]

    rows, rr = [], []
    for q in questions:
        cites = [h.chunk.citation for h in search_regulations(q["question"], k=args.k)]
        rank = first_rank(cites, q["expect"])
        rr.append(1 / rank if rank else 0.0)
        rows.append({**q, "retrieved": cites, "rank": rank})
        mark = f"#{rank}" if rank else "MISS"
        print(f"  {q['qid']} {mark:>4}  {q['question'][:60]:60}  top: {cites[0] if cites else '-'}")

    n = len(rows)
    for k in (1, 3, 5):
        hits = sum(1 for r in rows if r["rank"] and r["rank"] <= k)
        print(f"hit@{k}: {hits}/{n} = {hits / n:.0%}", end="   ")
    print(f"MRR: {sum(rr) / n:.2f}")

    if args.answer:
        estimate = n * COST_PER_ANSWER.get(args.model, 0.02)
        print(f"\n{n} answers on {args.model}. Estimated cost: ${estimate:.2f}")
        if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
            print("Cancelled, nothing spent.")
            return 1
        total, right = 0.0, 0
        for row in rows:
            result = answer_question(row["question"], k=args.k, model=args.model)
            total += result.cost_usd
            cited = [c["citation"] for c in result.citations]
            row.update(answer=result.answer, cited=cited, cost_usd=result.cost_usd,
                       cites_right=any(matches(c, row["expect"]) for c in cited))  # fmt: skip
            right += row["cites_right"]
            print(f"\n{row['qid']} {'OK ' if row['cites_right'] else 'BAD'} {row['question']}")
            print("   " + result.answer.replace("\n", "\n   "))
            print(f"   cited: {', '.join(dict.fromkeys(cited)) or 'nothing'}")
        print(f"\nCites the right source: {right}/{n} = {right / n:.0%}   cost ${total:.3f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    name = f"{now:%Y-%m-%dT%H%M}_search" + (f"_answer_{args.model}" if args.answer else "")
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps({"created": now.isoformat(), "k": args.k, "rows": rows}, indent=1),
                   encoding="utf-8")  # fmt: skip
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
