"""Grade saved photo runs and print the report. Free: no API calls.

    uv run python -m evals.photo_report                      # newest run in results/photos/
    uv run python -m evals.photo_report X.json               # one run, with per-photo detail
    uv run python -m evals.photo_report A.json B.json ...    # compare runs side by side
    uv run python -m evals.photo_report X.json --rules all   # --check run: LLM vs code vs both

Two questions, two parts of the report:
  1. Reading: did we get the label's words right?  (field-level accuracy, photo_graders.py)
  2. Checking (runs made with --check): did the photo path find the right problems?
     Same precision / recall as Phase 2, against must_find / may_find in photos_v0.jsonl.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from evals.graders import grade_case, summarize
from evals.photo_dataset import load_photo_dataset
from evals.photo_graders import (
    FIELDS,
    PhotoGrade,
    ReadingSummary,
    grade_reading,
    summarize_readings,
)

PHOTO_RESULTS = Path(__file__).resolve().parent / "results" / "photos"
STATUS_ORDER = ("correct", "correct_absent", "wrong", "missed", "made_up", "skipped", "error")


def pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x * 100:5.1f}%"


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def grade_run(results: dict, dataset: str | None = None) -> tuple[list[PhotoGrade], list]:
    """Reading grades, and (if the run was checked) Phase 2 style rule grades."""
    cases = {c.photo_id: c for c in load_photo_dataset(dataset or results["dataset"])}
    reading_grades, rule_grades = [], []
    for rec in results["records"]:
        case = cases.get(rec["photo_id"])
        if case is None:
            print(f"  (skipping {rec['photo_id']}: no longer in the dataset)", file=sys.stderr)
            continue
        reading_grades.append(grade_reading(case, rec.get("reading"), rec.get("error")))
        if results.get("checked"):
            # The Phase 2 grader needs a case with a text kind: "clean" means "this photo
            # shows nothing we must report", so any rule it reports is a false alarm.
            as_case = SimpleNamespace(
                case_id=case.photo_id,
                kind="bad" if case.must_find else "clean",
                must_find=case.must_find,
                may_find=case.may_find,
            )
            reported = set(rec.get("reported") or [])
            rule_grades.append(grade_case(as_case, reported, 1, rec.get("error")))
    return reading_grades, rule_grades


def _cost_lines(results: dict) -> list[str]:
    records = results["records"]
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    tokens = [r["image_tokens"] for r in records if r.get("image_tokens")]
    lines = []
    if costs:
        lines.append(
            f"  cost              ${sum(costs):.3f} total, ${sum(costs) / len(costs):.4f} per photo"
        )
    if tokens:
        lines.append(f"  image tokens      {sum(tokens) / len(tokens):,.0f} per photo on average")
    return lines


def format_photo_report(results: dict, dataset: str | None = None, detail: bool = True) -> str:
    grades, rule_grades = grade_run(results, dataset)
    s = summarize_readings(grades)
    title = results["model"] + (f" at {results['max_side']}px" if results.get("max_side") else "")
    lines = [
        f"=== Photo eval: {results['run_id']} ===",
        f"dataset {results['dataset']} | reader {title} | {s.photos} photos"
        + (f" | note: {results['note']}" if results.get("note") else ""),
        "",
        "1. Reading",
    ]
    if s.field_status:
        lines += [
            f"  field accuracy    {pct(s.overall_accuracy)}   (all graded label parts)",
            f"  made-up parts     {s.made_up} of {s.absent_parts}   "
            "(parts NOT in the photo that the reader filled in anyway)",
            f"  ingredients       recall {pct(s.ingredient_recall)}, "
            f"precision {pct(s.ingredient_precision)}  (per ingredient)",
            f"  claims caught     {pct(s.claims_recall)}",
            f"  photo kind right  {pct(s.kind_accuracy)}",
        ]
    else:
        lines.append("  (OCR gives a transcript only: no fields to grade)")
        lines.append(f"  claims in text    {pct(s.claims_recall)}")
    lines.append(f"  errors            {s.errors}")
    lines += _cost_lines(results)

    lines += ["", "  Per label part:"]
    header = f"  {'part':15} {'in transcript':>14}"
    if s.field_status:
        header += f" {'accuracy':>9}   " + " ".join(f"{k[:8]:>8}" for k in STATUS_ORDER[:-1])
    lines.append(header)
    for name in FIELDS:
        hit, total = s.transcript_hits.get(name, (0, 0))
        row = f"  {name:15} {f'{hit}/{total}':>14}"
        if s.field_status:
            c = s.field_status.get(name, {})
            row += f" {pct(s.field_accuracy.get(name)):>9}   " + " ".join(
                f"{c.get(k, 0):>8}" for k in STATUS_ORDER[:-1]
            )
        lines.append(row)

    if detail and s.field_status:
        problems = [
            (g.photo_id, n, st)
            for g in grades
            for n, st in g.fields.items()
            if st in ("wrong", "missed", "made_up", "error")
        ]
        if problems:
            lines += ["", "  Reading mistakes (photo: part -> what went wrong)"]
            by_photo: dict[str, list[str]] = {}
            for pid, n, st in problems:
                by_photo.setdefault(pid, []).append(f"{n} {st}")
            for pid, items in by_photo.items():
                lines.append(f"    {pid:6} {', '.join(items)}")

    if rule_grades:
        rs = summarize(rule_grades)
        lines += [
            "",
            f"2. Checking (reader + checker {results.get('checker_model')})",
            f"  recall            {pct(rs.recall)}   caught {rs.tp} of {rs.tp + rs.fn} "
            "expected problems",
            f"  precision         {pct(rs.precision)}   {rs.fp} false alarm(s)",
            f"  drug-risk recall  {pct(rs.drug_risk_recall)}",
            f"  photos with nothing to report that got a false alarm "
            f"{pct(rs.clean_false_alarm_rate)}",
        ]
        if detail:
            for g in rule_grades:
                if g.fn or g.fp or g.error:
                    bits = []
                    if g.fn:
                        bits.append("missed " + ", ".join(sorted(g.fn)))
                    if g.fp:
                        bits.append("false alarm " + ", ".join(sorted(g.fp)))
                    if g.error:
                        bits.append("ERROR")
                    lines.append(f"    {g.case_id:6} {'; '.join(bits)}")
    return "\n".join(lines)


def format_comparison(runs: list[dict], dataset: str | None = None) -> str:
    summaries: list[tuple[dict, ReadingSummary, list]] = []
    for r in runs:
        grades, rule_grades = grade_run(r, dataset)
        summaries.append((r, summarize_readings(grades), rule_grades))
    width = 22
    # Column name: the run id without its date or "claude-", e.g. "haiku-5-5_1568px".
    names = [
        r["run_id"].split("_", 1)[-1].removeprefix("claude-")[-width + 1 :] for r, _, _ in summaries
    ]
    lines = [
        "=== Compare photo runs ===",
        "  " + " " * 24 + "".join(f"{n:>{width}}" for n in names),
    ]

    def row(label, values):
        lines.append(f"  {label:24}" + "".join(f"{v:>{width}}" for v in values))

    row("field accuracy", [pct(s.overall_accuracy) for _, s, _ in summaries])
    for name in FIELDS:
        row(f"  {name}", [pct(s.field_accuracy.get(name)) for _, s, _ in summaries])
    for name in FIELDS:
        cells = []
        for _, s, _ in summaries:
            hit, total = s.transcript_hits.get(name, (0, 0))
            cells.append(f"{hit}/{total}")
        row(f"in transcript: {name[:9]}", cells)
    row("made-up parts", [f"{s.made_up}/{s.absent_parts}" for _, s, _ in summaries])
    row("ingredient recall", [pct(s.ingredient_recall) for _, s, _ in summaries])
    row("claims caught", [pct(s.claims_recall) for _, s, _ in summaries])
    row(
        "cost per photo",
        [
            f"${sum(c) / len(c):.4f}"
            if (c := [x["cost_usd"] for x in r["records"] if x.get("cost_usd") is not None])
            else "n/a"
            for r, _, _ in summaries
        ],
    )
    if any(rg for _, _, rg in summaries):
        row("check recall", [pct(summarize(rg).recall) if rg else "n/a" for _, _, rg in summaries])
        row(
            "check precision",
            [pct(summarize(rg).precision) if rg else "n/a" for _, _, rg in summaries],
        )
    return "\n".join(lines)


def newest() -> Path:
    files = sorted(PHOTO_RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("No photo results yet. Run: uv run python -m evals.run_photos --reader tesseract")
    return files[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="*", help="one result file, or several to compare")
    parser.add_argument("--dataset", help="grade against this answer-key version instead")
    parser.add_argument(
        "--rules",
        choices=["off", "only", "on", "all"],
        help="(--check runs) re-score with the Phase 4 rules engine: off = LLM alone, "
        "only = code alone, on = code + LLM, all = compare the three (free)",
    )
    args = parser.parse_args()
    paths = args.results or [newest()]
    if args.rules:
        from evals.with_rules import MODES, rescore_photo_run

        modes = MODES if args.rules == "all" else (args.rules,)
        runs = [rescore_photo_run(load(p), m) for p in paths for m in modes]
        if len(runs) == 1:
            print(format_photo_report(runs[0], args.dataset))
        else:
            print(format_comparison(runs, args.dataset))
        return 0
    if len(paths) == 1:
        print(format_photo_report(load(paths[0]), args.dataset))
    else:
        print(format_comparison([load(p) for p in paths], args.dataset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
