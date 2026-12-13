"""Tests for check_label_text with the API mocked out: free, fast, no key needed."""

import json
from types import SimpleNamespace

import pytest

from app import checker, config
from app.models import CheckResult, LabelCheck

GOOD_ANSWER = LabelCheck.model_validate(
    {
        "label": {
            "product_name": "Eczema Balm",
            "net_quantity": "4 fl oz",
            "ingredients": ["Tallow"],
            "business_info": None,
            "claims": ["Eczema"],
        },
        "violations": [
            {
                "rule_id": "CLAIM_DRUG",
                "field": "product_name",
                "severity": "high",
                "evidence": "Eczema Balm",
                "explanation": "Disease word in the name.",
                "suggested_fix": "Soothing Balm",
            }
        ],
    }
)


def fake_response(parsed=GOOD_ANSWER, stop_reason="end_turn"):
    return SimpleNamespace(
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        stop_details=None,
        parsed_output=parsed,
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        _request_id="req_test",
    )


class FakeClient:
    """Returns the queued responses in order, and records each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


@pytest.fixture
def fake_client(monkeypatch, tmp_path):
    """Swap the real client for a fake one, and write logs to a temp folder."""

    def install(*responses):
        client = FakeClient(responses)
        monkeypatch.setattr(checker, "get_client", lambda: client)
        monkeypatch.setattr(config, "LOG_DIR", tmp_path)
        # No real waiting between retries in tests.
        monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)
        return client

    return install


def test_returns_valid_check_result(fake_client):
    client = fake_client(fake_response())
    result = checker.check_label_text("Eczema Balm\n4 fl oz")

    assert isinstance(result, CheckResult)
    assert result.violations[0].rule_id == "CLAIM_DRUG"
    # Phase 4: the rules engine adds what code is sure of (a balm in fl oz) ...
    assert "NETQ_WRONG_UNIT" in {v.rule_id for v in result.violations}
    # ... and the LLM's own answer is kept for evals.
    assert [v.rule_id for v in result.llm_violations] == ["CLAIM_DRUG"]
    assert result.usage.attempts == 1
    # 1000 in x $4/M + 500 out x $20/M = $0.004 + $0.010
    assert result.usage.cost_usd == pytest.approx(0.014)
    assert "<label>" in client.calls[0]["messages"][0]["content"]


def test_writes_one_log_line_per_check(fake_client, tmp_path):
    fake_client(fake_response(), fake_response())
    checker.check_label_text("label one")
    checker.check_label_text("label two")

    lines = (tmp_path / "checks.jsonl").read_text().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert {"cost_usd", "latency_ms", "rule_ids", "request_id"} <= set(record)


@pytest.mark.parametrize(
    "bad",
    [
        fake_response(stop_reason="max_tokens"),
        fake_response(stop_reason="refusal"),
        fake_response(parsed=None),
    ],
)
def test_retries_after_an_unusable_answer(fake_client, bad):
    client = fake_client(bad, fake_response())
    result = checker.check_label_text("some label")

    assert result.usage.attempts == 2
    assert len(client.calls) == 2


def test_gives_up_after_three_bad_answers(fake_client):
    fake_client(*[fake_response(parsed=None)] * 3)
    with pytest.raises(checker.CheckError):
        checker.check_label_text("some label")


def test_empty_text_is_rejected_without_calling_the_api(fake_client):
    client = fake_client()
    with pytest.raises(ValueError):
        checker.check_label_text("   ")
    assert client.calls == []


@pytest.mark.live
def test_live_check_on_a_phase0_label():
    """Real API call (costs ~a few cents). Run with: uv run pytest -m live"""
    result = checker.check_label_text("ECZEMA SOOTHING TALLOW BALM\n4 oz (118.29 ml)")
    rule_ids = {v.rule_id for v in result.violations}
    assert "CLAIM_DRUG" in rule_ids
    assert "NETQ_WRONG_UNIT" in rule_ids
