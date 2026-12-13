"""Grade a saved eval run and print the score report. Free: no API calls.

    uv run python -m evals.report                       # the newest run in evals/results/
    uv run python -m evals.report evals/results/X.json  # one run
    uv run python -m evals.report OLD.json NEW.json     # compare two runs side by side
    uv run python -m evals.report X.json --dataset labels_v1   # re-grade on a newer key
    uv run python -m evals.report X.json --rules all   # LLM alone vs code alone vs both

Grading happens here, not when the run is made. So if you fix a label in the dataset,
just re-run this on old results: no need to pay for the checks again.
"""

import argparse
import json
import sys
from pathlib import Path

from evals.dataset import load_dataset
from evals.graders import CaseGrade, Summary, grade_case, summarize

RESULTS = Path(__file__).resolve().parent / "results"


def load_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def grade_results(results: dict, dataset: str | None = None) -> list[CaseGrade]:
    """Grade against the dataset the run used, or another version (e.g. after fixing labels)."""
    cases = {c.case_id: c for c in load_dataset(dataset or results["dataset"])}
    grades = []
    for rec in results["records"]:
        case = cases.get(rec["case_id"])
        if case is None:
            print(f"  (skipping {rec['case_id']}: no longer in the dataset)", file=sys.stderr)
            continue
        grades.append(grade_case(case, set(rec["reported"]), rec["repeat"], rec.get("error")))
    return grades


def pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x * 100:5.1f}%"


def format_report(results: dict, grades: list[CaseGrade], s: Summary) -> str:
    costs = [r["cost_usd"] for r in results["records"] if r.get("cost_usd") is not None]
    lines = [
        f"=== Eval report: {results['run_id']} ===",
        f"dataset {results['dataset']} | model {results['model']} | effort {results['effort']} "
        f"| {len({g.case_id for g in grades})} cases x {results['repeats']} repeat(s) "
        f"= {s.runs} checks" + (f" | note: {results['note']}" if results.get("note") else ""),
        "",
        "Headline (rule ids per case)",
        f"  recall            {pct(s.recall)}   caught {s.tp} of {s.tp + s.fn} expected problems",
        f"  precision         {pct(s.precision)}   {s.fp} false alarm(s)",
        f"  F1                {pct(s.f1)}",
        f"  drug-risk recall  {pct(s.drug_risk_recall)}   (CLAIM_DRUG, DRUG_ACTIVE, ...)",
        f"  clean labels with a false alarm  {pct(s.clean_false_alarm_rate)}",
        f"  perfect checks    {pct(s.perfect_rate)}   (no miss and no false alarm)",
        f"  errors            {s.errors}",
    ]
    if costs:
        lines.append(
            f"  cost              ${sum(costs):.3f} total, ${sum(costs) / len(costs):.4f} per check"
        )

    c = {
        k: s.confusion.get(k, 0)
        for k in ("bad_label_flagged", "bad_label_passed", "ok_label_flagged", "ok_label_passed")
    }
    lines += [
        "",
        "Label level (counted per check): did a label with problems get flagged at all?",
        "                     flagged   passed",
        f"  label has problems  {c['bad_label_flagged']:>5}   {c['bad_label_passed']:>6}"
        "   <- 'passed' here is the worst outcome",
        f"  label is fine       {c['ok_label_flagged']:>5}   {c['ok_label_passed']:>6}",
        "",
        "Per rule (sorted by misses)",
        f"  {'rule_id':26} {'TP':>3} {'FN':>3} {'FP':>3}  {'recall':>7} {'precision':>9}",
    ]
    rows = sorted(s.per_rule.items(), key=lambda kv: (-kv[1].fn, -kv[1].fp, kv[0]))
    for rule, r in rows:
        lines.append(
            f"  {rule:26} {r.tp:>3} {r.fn:>3} {r.fp:>3}  {pct(r.recall):>7} {pct(r.precision):>9}"
        )

    misses = [g for g in grades if g.fn or g.error]
    if misses:
        lines += ["", "Missed violations (case: rules it should have found)"]
        for g in misses:
            what = f"ERROR {g.error}" if g.error else ", ".join(sorted(g.fn))
            lines.append(f"  {g.case_id:8} run {g.repeat}: {what}")
    alarms = [g for g in grades if g.fp]
    if alarms:
        lines += ["", "False alarms (case: rules it reported that the dataset doesn't expect)"]
        for g in alarms:
            lines.append(f"  {g.case_id:8} run {g.repeat}: {', '.join(sorted(g.fp))}")

    if results["repeats"] > 1:
        lines += ["", "Flaky answers (same label, different result between runs)"]
        if not s.flaky_misses and not s.flaky_alarms:
            lines.append("  none: every repeat gave the same graded answer")
        for rule, cases in sorted(s.flaky_misses.items()):
            for case_id, (hits, n) in sorted(cases.items()):
                lines.append(f"  found {hits}/{n}  {rule} on {case_id}")
        for rule, cases in sorted(s.flaky_alarms.items()):
            for case_id, (hits, n) in sorted(cases.items()):
                lines.append(f"  alarm {hits}/{n}  {rule} on {case_id}")
    return "\n".join(lines)


def format_comparison(a: dict, sa: Summary, b: dict, sb: Summary) -> str:
    def row(name, x, y):
        delta = "" if x is None or y is None else f"{(y - x) * 100:+6.1f} pts"
        return f"  {name:18} {pct(x):>8} {pct(y):>8}  {delta}"

    return "\n".join(
        [
            f"=== Compare: {a['run_id']}  ->  {b['run_id']} ===",
            f"  {'':18} {'before':>8} {'after':>8}  change",
            row("recall", sa.recall, sb.recall),
            row("precision", sa.precision, sb.precision),
            row("F1", sa.f1, sb.f1),
            row("drug-risk recall", sa.drug_risk_recall, sb.drug_risk_recall),
            row("clean false alarm", sa.clean_false_alarm_rate, sb.clean_false_alarm_rate),
            row("perfect checks", sa.perfect_rate, sb.perfect_rate),
        ]
    )


def format_rules_table(results: dict, dataset: str | None = None) -> str:
    """One saved run scored three ways: LLM alone, code alone, code + LLM (Phase 4)."""
    from evals.with_rules import MODES, rescore_text_run

    names = {"off": "LLM only", "only": "code only", "on": "code + LLM"}
    rows = {m: summarize(grade_results(rescore_text_run(results, m, dataset), dataset))
            for m in MODES}  # fmt: skip
    lines = [
        f"=== Rules engine on {results['run_id']} (dataset {dataset or results['dataset']}) ===",
        f"  {'':20}" + "".join(f"{names[m]:>12}" for m in MODES),
    ]
    for label, get in [
        ("recall", lambda s: pct(s.recall)),
        ("precision", lambda s: pct(s.precision)),
        ("F1", lambda s: pct(s.f1)),
        ("drug-risk recall", lambda s: pct(s.drug_risk_recall)),
        ("missed problems", lambda s: str(s.fn)),
        ("false alarms", lambda s: str(s.fp)),
        ("perfect checks", lambda s: pct(s.perfect_rate)),
    ]:
        lines.append(f"  {label:20}" + "".join(f"{get(rows[m]):>12}" for m in MODES))
    lines.append("  ('code only' never looks at claims, so its recall is low by design.)")
    return "\n".join(lines)


def newest_result() -> Path:
    files = sorted(RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("No results yet. Run: uv run python -m evals.run")
    return files[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="*", help="one result file, or two to compare")
    parser.add_argument("--dataset", help="grade against this dataset version instead")
    parser.add_argument(
        "--rules",
        choices=["off", "only", "on", "all"],
        help="re-score with the Phase 4 rules engine: off = LLM alone, only = code alone, "
        "on = code + LLM, all = a table of all three (free, no API calls)",
    )
    args = parser.parse_args()

    paths = args.results or [newest_result()]
    if args.rules == "all":
        if len(paths) != 1:
            parser.error("--rules all takes one result file")
        print(format_rules_table(load_results(paths[0]), args.dataset))
        return 0

    def load_one(path):
        results = load_results(path)
        if args.rules:
            from evals.with_rules import rescore_text_run

            results = rescore_text_run(results, args.rules, args.dataset)
        return results

    if len(paths) == 1:
        results = load_one(paths[0])
        if args.dataset:
            results["dataset"] = f"{args.dataset} (re-graded; run used {results['dataset']})"
        grades = grade_results(results, args.dataset)
        print(format_report(results, grades, summarize(grades)))
    elif len(paths) == 2:
        a, b = load_one(paths[0]), load_one(paths[1])
        sa, sb = (
            summarize(grade_results(a, args.dataset)),
            summarize(grade_results(b, args.dataset)),
        )
        print(format_comparison(a, sa, b, sb))
    else:
        parser.error("give one result file, or two to compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
