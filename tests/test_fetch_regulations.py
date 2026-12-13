import gzip
import zlib

from scripts.fetch_regulations import HEADERS, decode_body, latest_title_21_date


def test_asks_for_compression():
    # Without this the eCFR full-text endpoint answers 406 Not Acceptable.
    assert "gzip" in HEADERS["Accept-Encoding"]


def test_decode_plain_gzip_and_deflate():
    text = "§ 701.13 Net quantity"
    raw = text.encode("utf-8")
    assert decode_body(raw, None) == text
    assert decode_body(gzip.compress(raw), "gzip") == text
    assert decode_body(gzip.compress(raw), None) == text  # gzip even if the header is missing
    assert decode_body(zlib.compress(raw), "deflate") == text
    raw_deflate = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    assert decode_body(raw_deflate.compress(raw) + raw_deflate.flush(), "deflate") == text


def test_latest_date_uses_issue_date(monkeypatch):
    import json

    import scripts.fetch_regulations as f

    titles = {"titles": [{"number": 20, "latest_issue_date": "2026-01-01"},
                         {"number": 21, "latest_issue_date": "2026-12-09",
                          "up_to_date_as_of": "2026-12-11"}]}  # fmt: skip
    monkeypatch.setattr(f, "get", lambda url: json.dumps(titles))
    assert latest_title_21_date() == "2026-12-09"
