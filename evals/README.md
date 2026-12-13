# evals/

Phase 2: the golden dataset, the graders and the score report.

```
datasets/labels_v0.jsonl   44 label texts with the answers we expect (the "golden dataset")
datasets/CHANGELOG.md      what changed in each dataset version
dataset.py                 loads the dataset and rejects broken cases
graders.py                 compares reported rule ids with expected ones -> precision, recall, F1
run.py                     runs the checker over the dataset and saves the answers (COSTS MONEY)
report.py                  grades saved answers and prints the report (free)
results/                   one JSON file per run; commit them, they are your score history

Phase 3 (photos):
datasets/photos_v0.jsonl   answer key for the 36 Phase 0 photos: what each photo shows, field by field
photo_dataset.py           loads it; adds NETQ_NOT_VISIBLE / BIZ_NOT_VISIBLE for parts not in a photo
photo_graders.py           field-level grading: correct / missed / wrong / made_up per label part
run_photos.py              reads every photo (Claude or Tesseract OCR), optionally checks it
photo_report.py            grades saved photo runs, compares several runs side by side (free)
results/photos/            one JSON file per photo run
```

## Commands (PowerShell, from the project folder)

```powershell
uv run python -m evals.report evals/results/phase1-replay.json   # free: Phase 1's run, graded
uv run python -m evals.run --limit 3                             # smoke test, about $0.08
uv run python -m evals.run --note baseline                       # whole dataset, about $1.10
uv run python -m evals.run --repeats 3                           # flakiness, about $3.30
uv run python -m evals.report OLD.json NEW.json                  # compare two runs, free
uv run pytest                                                    # tests incl. graders, free
```

Phase 3:

```powershell
uv run python -m evals.run_photos --reader tesseract              # OCR, free
uv run python -m evals.run_photos                                 # 36 photos, Haiku 5.5 (default reader), about $0.04
uv run python -m evals.run_photos --model claude-opus-5-5         # 36 photos, Opus 5.5, about $1.60
uv run python -m evals.run_photos --check                         # Haiku reads + Opus checks, about $1.12
uv run python -m evals.photo_report A.json B.json C.json          # compare runs, free
uv run python -m evals.photo_report A.json --dataset photos_v2    # re-grade on another key version, free
```

`run.py` and `run_photos.py` print their cost estimate (from your recent checks in `logs/checks.jsonl`) and asks
before it spends anything.

## How a case is graded

Each case lists `must_find` (problems a correct check has to report) and `may_find`
(borderline problems that count neither way). For every check:

| | in must_find | in may_find | in neither |
|---|---|---|---|
| reported | true positive | ignored | **false alarm** |
| not reported | **missed violation** | ignored | fine |

The text of each case is treated as the **whole** label, so "no ingredient list" is a real
problem when the text has none.

## Changing the dataset

Never edit `labels_v0.jsonl` silently after you have scores on it: old and new scores
would no longer be comparable. Copy it to `labels_v1.jsonl`, make the change, write a line in
`CHANGELOG.md`, and run with `--dataset labels_v1`.
