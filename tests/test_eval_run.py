"""The eval runner end to end, with the checker faked out: free, no API key."""

import json

import pytest

from app.models import CheckResult
from evals import report, run


def fake_check(text: str) -> CheckResult:
    """Pretends to be the model: flags a drug claim only when it sees 'eczema'."""
    violations = []
    if "eczema" in text.lower():
        violations.append(
            {
                "rule_id": "CLAIM_DRUG",
                "field": "claims",
                "severity": "high",
                "evidence": "eczema",
                "explanation": "x",
                "suggested_fix": "y",
            }
        )
    return CheckResult.model_validate(
        {
            "label": {
                "product_name": None,
                "net_quantity": None,
                "ingredients": [],
                "business_info": None,
                "claims": [],
            },
            "violations": violations,
            "usage": {
                "model": "fake",
                "input_tokens": 1,
                "output_tokens": 1,
                "cost_usd": 0.01,
                "latency_ms": 5,
            },
        }
    )


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "check_label_text", fake_check)
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    return tmp_path


def test_run_saves_results_and_prints_a_report(results_dir, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run", "--cases", "S15,CLEAN01", "--repeats", "2", "--yes"])
    assert run.main() == 0

    saved = json.loads(next(results_dir.glob("*.json")).read_text())
    assert saved["repeats"] == 2 and len(saved["records"]) == 4
    s15 = [r for r in saved["records"] if r["case_id"] == "S15"]
    assert all(r["reported"] == ["CLAIM_DRUG"] for r in s15)

    out = capsys.readouterr().out
    assert "Estimated cost" in out and "recall" in out
    assert "S15" in out  # it missed S15's other rules, so S15 is listed under misses


def test_run_stops_when_you_say_no(results_dir, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", "--limit", "1"])
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert run.main() == 1
    assert not list(results_dir.glob("*.json"))


def test_one_crashing_check_does_not_stop_the_eval(results_dir, monkeypatch):
    def broken(text):
        raise TimeoutError("slow")

    monkeypatch.setattr(run, "check_label_text", broken)
    monkeypatch.setattr("sys.argv", ["run", "--cases", "S15", "--yes"])
    assert run.main() == 0
    saved = json.loads(next(results_dir.glob("*.json")).read_text())
    assert "TimeoutError" in saved["records"][0]["error"]
    grades = report.grade_results(saved)
    assert grades[0].fn  # an error counts as missing everything


@pytest.mark.live
def test_eval_gate_on_real_model():
    """The start of Phase 8's CI gate. Costs about $1.30: run with `uv run pytest -m live`."""
    from evals.dataset import load_dataset
    from evals.graders import summarize

    records = [run.run_one(c, 1) for c in load_dataset()]
    results = {"dataset": "labels_v0", "records": records}
    s = summarize(report.grade_results(results))
    assert s.drug_risk_recall == 1.0, "a drug claim was missed"
    assert s.recall >= 0.85
    assert s.precision >= 0.80
