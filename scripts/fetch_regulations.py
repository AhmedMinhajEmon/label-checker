"""Download the regulation sources for app/regulations.py, then build the search index.

    uv run python -m scripts.fetch_regulations

Free (public government websites, no API key). Saves the raw files in data/regulations/raw/
so you can open and read them, and builds data/regulations/regulations.sqlite.

If a website refuses the download (FDA's site sometimes blocks scripts), open the page in
your browser, save it as "Webpage, HTML only" under the file name this script prints, and
run the script again: it skips files that are already there.
"""

import json
import sys
import urllib.request

from app.regulations import ECFR_TITLES_URL, ECFR_URL, RAW_DIR, SOURCES, build_index

HEADERS = {"User-Agent": "Mozilla/5.0 (label-checker learning project)", "Accept": "*/*"}


def get(url: str) -> str:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def latest_title_21_date() -> str:
    """The eCFR API wants a date; use the newest one it has for title 21."""
    titles = json.loads(get(ECFR_TITLES_URL))["titles"]
    return next(t["up_to_date_as_of"] for t in titles if t["number"] == 21)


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
