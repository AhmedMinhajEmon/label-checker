"""Settings, read once from the environment (.env in development)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODEL = os.getenv("LABEL_CHECKER_MODEL", "claude-opus-5-5")
# low | medium | high | xhigh | max. Higher = more thinking = slower and pricier.
EFFORT = os.getenv("LABEL_CHECKER_EFFORT", "medium")
MAX_TOKENS = 16000

# Phase 3: the model that reads label photos. Reading is a simpler job than checking, so it
# runs at low effort. Chosen from the photo eval (2026-12-13, photos_v1): Haiku 5.5 read 99.2%
# of label parts right with 0 made-up parts, Opus 5.5 100%, at about 1/29 of the cost
# ($0.0009 vs $0.026 per photo). Set LABEL_READER_MODEL=claude-opus-5-5 to go back.
READER_MODEL = os.getenv("LABEL_READER_MODEL", "claude-haiku-5-5")
READER_EFFORT = os.getenv("LABEL_READER_EFFORT", "low")

# Phase 4: deterministic rules (app/rules/) next to the LLM. "off" = LLM only, as in Phase 1-3.
USE_RULES = os.getenv("LABEL_CHECKER_RULES", "on").lower() != "off"

LOG_DIR = ROOT / "logs"

# US$ per 1M tokens: (input, output, cache read, cache write).
# Check https://www.anthropic.com/pricing when you change models.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
