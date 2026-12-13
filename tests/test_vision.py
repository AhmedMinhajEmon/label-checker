"""read_label / check_label_photo with the API faked out: free, no key needed."""

import json

import pytest
from PIL import Image

from app import vision
from app.models import PhotoKind, PhotoReading, RuleId
from tests.test_checker import GOOD_ANSWER, FakeClient, fake_response

READING = PhotoReading.model_validate(
    {
        "photo_kind": "label",
        "products_in_photo": 1,
        "panels_shown": ["front"],
        "transcript": "ECZEMA BALM\n4 fl oz",
        "label": {
            "product_name": "ECZEMA BALM",
            "net_quantity": "4 fl oz",
            "ingredients": [],
            "business_info": None,
            "claims": [],
        },
        "readability": {
            "product_name": "read",
            "net_quantity": "read",
            "ingredients": "not_visible",
            "business_info": "not_visible",
        },
        "looks_like_mockup": False,
        "notes": "",
    }
)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "S99_1_front.jpg"
    Image.new("RGB", (2000, 1000), "white").save(path)
    return path


@pytest.fixture
def fake(monkeypatch, tmp_path):
    def install(*responses):
        client = FakeClient(responses)
        monkeypatch.setattr("app.checker.get_client", lambda: client)
        monkeypatch.setattr("app.config.LOG_DIR", tmp_path)
        monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)
        return client

    return install


def test_read_label_sends_the_image_and_returns_a_reading(fake, photo, tmp_path):
    client = fake(fake_response(parsed=READING))
    result = vision.read_label(photo, max_side=1000)

    content = client.calls[0]["messages"][0]["content"]
    assert [b["type"] for b in content] == ["text", "image", "text"]
    assert client.calls[0]["output_format"] is PhotoReading
    assert result.label.net_quantity == "4 fl oz"
    assert result.images[0].sent_size == (1000, 500)
    assert result.images[0].image_tokens == 36 * 18
    assert json.loads((tmp_path / "reads.jsonl").read_text())["image_tokens"] == 36 * 18


def test_haiku_reader_gets_no_server_fallback(fake, photo):
    client = fake(fake_response(parsed=READING))
    vision.read_label(photo, model="claude-haiku-5-5")
    assert "fallbacks" not in client.calls[0]


def test_unusable_reading_is_retried(fake, photo):
    client = fake(fake_response(parsed=None), fake_response(parsed=READING))
    assert vision.read_label(photo).usage.attempts == 2
    assert len(client.calls) == 2


def test_photo_context_names_what_was_and_wasnt_shown():
    text = vision.photo_context(READING)
    assert "front" in text
    assert "Not in the photos: an ingredient list, business name and place" in text
    assert "IMAGE_NOT_REAL." in text  # allowed, but not pushed when not a mock-up
    assert "mock-up" not in text
    mock = READING.model_copy(update={"looks_like_mockup": True})
    assert "report IMAGE_NOT_REAL" in vision.photo_context(mock)


def test_check_label_photo_reads_then_checks_with_context(fake, photo):
    client = fake(fake_response(parsed=READING), fake_response(parsed=GOOD_ANSWER))
    result = vision.check_label_photo(photo)

    check_call = client.calls[1]
    assert "ECZEMA BALM" in check_call["messages"][0]["content"]
    assert check_call["messages"][1]["role"] == "system"  # photo instructions, this check only
    assert result.violations[0].rule_id == RuleId.CLAIM_DRUG
    assert result.cost_usd == pytest.approx(0.028)  # two calls at $0.014


def test_no_label_photo_skips_the_checker(fake, photo):
    bare = READING.model_copy(update={"photo_kind": PhotoKind.NO_LABEL, "transcript": ""})
    client = fake(fake_response(parsed=bare))
    result = vision.check_label_photo(photo)

    assert len(client.calls) == 1
    assert result.check is None
    assert [v.rule_id for v in result.violations] == [RuleId.LABEL_NOT_SHOWN]


def test_text_check_without_context_is_unchanged(fake):
    client = fake(fake_response())
    from app.checker import check_label_text

    check_label_text("Eczema Balm")
    assert len(client.calls[0]["messages"]) == 1  # Phase 1/2 requests stay byte-identical


@pytest.mark.live
def test_live_read_of_a_phase0_photo():
    """Real API call with Haiku 5.5 (well under a cent). Run with: uv run pytest -m live"""
    from evals.photo_dataset import PHOTOS

    photo = PHOTOS / "S15_1_front.jpg"
    if not photo.exists():
        pytest.skip("photos not downloaded")
    reading = vision.read_label(photo, model="claude-haiku-5-5")
    assert "118.29" in (reading.label.net_quantity or "")
    assert "eczema" in (reading.label.product_name or "").lower()


def test_pictures_with_claims_reach_the_checker():
    # S37_1 is a wordless before/after photo: the checker only sees it if we describe it.
    assert vision.reading_to_text(READING) == "ECZEMA BALM\n4 fl oz"
    before_after = READING.model_copy(
        update={"pictures_with_claims": ["arm with red patches, then clear skin", "  "]}
    )
    text = vision.reading_to_text(before_after)
    assert text == "ECZEMA BALM\n4 fl oz\n[Picture] arm with red patches, then clear skin"
    assert "CLAIM_BEFORE_AFTER" in vision.photo_context(before_after)


def test_old_saved_readings_still_load():
    old = READING.model_dump(exclude={"pictures_with_claims"})
    assert PhotoReading.model_validate(old).pictures_with_claims == []
