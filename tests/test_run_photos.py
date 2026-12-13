"""The photo eval runner end to end, with the reader faked out: free."""

import json

import pytest

from app.models import CheckUsage, ImageInfo, PhotoCheckResult, ReadResult
from evals import photo_report, run_photos
from tests.test_vision import READING


def fake_read(path, **_options):
    usage = CheckUsage(model="fake", input_tokens=1, output_tokens=1, cost_usd=0.01, latency_ms=1)
    image = ImageInfo(file=path.name, original_size=(1, 1), sent_size=(1, 1), image_tokens=100)
    return ReadResult(**READING.model_dump(), images=[image], usage=usage)


def fake_check(path, **options):
    reading = fake_read(path, **options)
    return PhotoCheckResult(reading=reading, check=None, violations=[], cost_usd=0.02)


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(run_photos, "read_label", fake_read)
    monkeypatch.setattr(run_photos, "check_label_photo", fake_check)
    monkeypatch.setattr(run_photos, "PHOTO_RESULTS", tmp_path)
    monkeypatch.setattr(run_photos, "estimate_cost", lambda *a: 0.5)
    return tmp_path


def test_run_saves_and_reports(results_dir, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run", "--photos", "S15_1,S09_1", "--check", "--yes"])
    assert run_photos.main() == 0

    saved = json.loads(next(results_dir.glob("*.json")).read_text())
    assert {r["photo_id"] for r in saved["records"]} == {"S15_1", "S09_1"}
    assert saved["checked"] and all(r["reported"] == [] for r in saved["records"])

    out = capsys.readouterr().out
    assert "Estimated cost: $0.50" in out
    assert "field accuracy" in out and "2. Checking" in out
    assert "S09_1  missed LABEL_NOT_SHOWN" in out


def test_saying_no_spends_nothing(results_dir, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", "--limit", "1"])
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert run_photos.main() == 1
    assert not list(results_dir.glob("*.json"))


def test_one_broken_photo_does_not_stop_the_run(results_dir, monkeypatch):
    def broken(path, **_):
        raise TimeoutError("slow")

    monkeypatch.setattr(run_photos, "read_label", broken)
    monkeypatch.setattr("sys.argv", ["run", "--limit", "2", "--yes"])
    assert run_photos.main() == 0
    saved = json.loads(next(results_dir.glob("*.json")).read_text())
    assert all("TimeoutError" in r["error"] for r in saved["records"])


def test_comparison_of_two_runs(results_dir, monkeypatch):
    for n in (1, 2):
        monkeypatch.setattr("sys.argv", ["run", "--limit", "3", "--yes", "--note", str(n)])
        run_photos.main()
    runs = [json.loads(p.read_text()) for p in results_dir.glob("*.json")]
    if len(runs) == 1:  # both runs landed in the same minute: same file name
        runs = runs * 2
    text = photo_report.format_comparison(runs)
    assert "field accuracy" in text and "cost per photo" in text


def test_photo_check_estimate_uses_logged_photo_checks(tmp_path, monkeypatch):
    from app import config

    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(run_photos, "typical_cost_per_check", lambda: 0.02)
    assert run_photos.typical_cost_per_photo_check() == pytest.approx(0.02 * 1.75)
    rows = [
        {"photo": True, "model": config.MODEL, "cost_usd": 0.03},
        {"photo": False, "model": config.MODEL, "cost_usd": 0.01},
        {"photo": True, "model": config.MODEL, "cost_usd": 0.05},
    ]
    (tmp_path / "checks.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert run_photos.typical_cost_per_photo_check() == pytest.approx(0.04)
