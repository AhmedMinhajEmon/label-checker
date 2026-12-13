"""Download the regulation sources for app/regulations.py, then build the search index.

    uv run python -m scripts.fetch_regulations

Free (public government websites, no API key). Saves the raw files in data/regulations/raw/
so you can open and read them, and builds data/regulations/regulations.sqlite.

If a website refuses the download (FDA's site sometimes blocks scripts), open the page in
your browser, save it as "Webpage, HTML only" under the file name this script prints, and
run the script again: it skips files that are already there.
"""

import gzip
import json
import sys
import urllib.request
import zlib

from app.regulations import ECFR_TITLES_URL, ECFR_URL, RAW_DIR, SOURCES, build_index

# The eCFR "full" endpoint answers 406 Not Acceptable unless the request allows a compressed
# reply, so we ask for gzip and unpack it ourselves (urllib doesn't do that for us).
HEADERS = {
    "User-Agent": "Mozilla/5.0 (label-checker learning project)",
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate",
}


def decode_body(body: bytes, encoding: str | None) -> str:
    """Unpack a gzip/deflate reply (if it is one) and read it as UTF-8."""
    encoding = (encoding or "").lower()
    if "gzip" in encoding or body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    elif "deflate" in encoding:
        try:
            body = zlib.decompress(body)
        except zlib.error:
            body = zlib.decompress(body, -zlib.MAX_WBITS)  # raw deflate, no header
    return body.decode("utf-8")  # eCFR says text/xml with no charset: it is UTF-8


def get(url: str) -> str:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return decode_body(response.read(), response.headers.get("Content-Encoding"))


def latest_title_21_date() -> str:
    """The eCFR API wants a date; use title 21's newest issue (a later date is a 404)."""
    titles = json.loads(get(ECFR_TITLES_URL))["titles"]
    title = next(t for t in titles if t["number"] == 21)
    return title.get("latest_issue_date") or title["up_to_date_as_of"]


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    date = None
    for source in SOURCES:
        path = RAW_DIR / (source.id + (".xml" if source.kind == "ecfr" else ".html"))
        if path.exists() and "--force" not in sys.argv:
            print(f"  have      {path.name}")
            continue
        try:
            if source.kind == "ecfr":
                date = date or latest_title_21_date()
                part = source.id.rsplit("-", 1)[-1]
                text = get(ECFR_URL.format(date=date, part=part))
            else:
                text = get(source.url)
        except Exception as exc:  # noqa: BLE001 - report every failure, then carry on
            failed.append((source, path, exc))
            print(f"  FAILED    {path.name}: {exc}")
            continue
        path.write_text(text, encoding="utf-8")
        print(f"  saved     {path.name} ({len(text) // 1024} KB)" + (f", as of {date}"
              if source.kind == "ecfr" else ""))  # fmt: skip
    print(f"\nIndexed {build_index()} chunks into data/regulations/regulations.sqlite")
    for source, path, _ in failed:
        print(f"\nCouldn't download {source.title}.\n  Open {source.url}\n"
              f"  and save it as: {path}")  # fmt: skip
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
