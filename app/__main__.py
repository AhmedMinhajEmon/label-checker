"""Check a label from the command line.

uv run python -m app "Eczema Balm\nNet Wt 2 oz"          # label text
uv run python -m app < my_label.txt                      # label text from a file
uv run python -m app photo.jpg [back.jpg ...]           # Phase 3: label photos (2 API calls)
"""

import logging
import sys
from pathlib import Path

from app.checker import check_label_text

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    args = sys.argv[1:]
    if args and all(Path(a).suffix.lower() in IMAGE_SUFFIXES and Path(a).exists() for a in args):
        from app.vision import check_label_photo

        result = check_label_photo([Path(a) for a in args])
        print(result.model_dump_json(indent=2))
        print(f"\nCost: ${result.cost_usd:.4f}", file=sys.stderr)
        return
    text = " ".join(args).replace("\\n", "\n") if args else sys.stdin.read()
    result = check_label_text(text)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
