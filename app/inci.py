"""INCI dictionary: look up what an ingredient should be called on a US label.

The data lives in data/inci/inci_names.csv (easy to read and edit by hand). On first use we
load it into a small SQLite database (data/inci/inci.sqlite) and query that. SQLite is overkill
for 200 rows, but it is the same pattern you would use for 20,000 rows, and it lets us add an
index and a proper query later without changing callers.

    >>> inci_lookup("Shea Butter")
    InciMatch(query='Shea Butter', name='shea butter', inci_name='Butyrospermum Parkii (Shea)
    Butter', kind='common', score=100.0, ...)

`kind` says what the name is:
    inci          already the correct label name           -> fine
    common        everyday name; use inci_name instead     -> INGR_NON_INCI
    trade         a brand / product name                   -> INGR_TRADE_NAME
    generic       a group word ("essential oils")          -> INGR_GENERIC
    unnamed       a role, not a name ("preservative")      -> INGR_UNNAMED
    raw_material  used up while making the product (lye)   -> INGR_DUPLICATE for soap
    drug_active   an OTC drug active ingredient            -> DRUG_ACTIVE

Misspellings ("Shae Butter") are caught with rapidfuzz, a fast fuzzy string matcher.
"""

import csv
import re
import sqlite3
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from rapidfuzz import fuzz, process

from app.config import ROOT

CSV_PATH = ROOT / "data" / "inci" / "inci_names.csv"
DB_PATH = ROOT / "data" / "inci" / "inci.sqlite"

# Fuzzy matches below this score (0-100) are ignored. 90 lets one or two typos through in a
# normal ingredient name ("shae butter" -> "shea butter" scores 91) without matching two
# different real ingredients ("cetyl alcohol" vs "cetearyl alcohol" scores 88).
FUZZY_MIN_SCORE = 90
# Words that describe an ingredient but aren't part of its name. We strip them before looking
# the name up, so "Organic Italian Olive Oil" is found as "olive oil".
DESCRIPTORS = [
    "100%", "all natural", "natural", "organic", "certified organic", "raw", "unrefined",
    "refined", "extra virgin", "virgin", "cold pressed", "cold-pressed", "pure", "local",
    "grass-fed", "grass fed", "grass finished", "italian", "wild", "fresh", "fair trade",
    "ethically sourced", "pasture raised", "pasture-raised", "botanical", "premium",
]  # fmt: skip
_DESCRIPTOR_RE = re.compile(
    r"\b(" + "|".join(re.escape(d) for d in sorted(DESCRIPTORS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InciMatch:
    query: str  # what the label says
    name: str  # the dictionary entry it matched
    inci_name: str  # what the label should say ("" for generic / unnamed)
    kind: str  # inci | common | trade | generic | unnamed | raw_material | drug_active
    score: float  # 100 = exact match after cleaning, lower = fuzzy
    note: str = ""

    @property
    def fuzzy(self) -> bool:
        return self.score < 100


def normalize(name: str) -> str:
    """Lower case, no marketing words, no stars or extra spaces: the form we look up."""
    text = name.replace("*", " ").replace("’", "'")
    text = _DESCRIPTOR_RE.sub(" ", text)
    text = re.sub(r"^\s*(and|&)\s+", "", text, flags=re.IGNORECASE)  # "..., and optiphen"
    return re.sub(r"\s+", " ", text).strip(" .;:-").lower()


def build_db(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> Path:
    """(Re)create the SQLite database from the CSV. Safe to run any time."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE ingredient_names ("
            " name TEXT PRIMARY KEY,"  # lower case, as normalize() makes it
            " inci_name TEXT NOT NULL,"
            " kind TEXT NOT NULL CHECK (kind IN ('inci','common','trade','generic','unnamed',"
            "  'raw_material','drug_active')),"
            " note TEXT NOT NULL DEFAULT '')"
        )
        db.executemany(
            "INSERT INTO ingredient_names VALUES (?, ?, ?, ?)",
            [(normalize(r["name"]), r["inci_name"], r["kind"], r["note"]) for r in rows],
        )
    return db_path


@cache
def _load() -> dict[str, tuple[str, str, str]]:
    """name -> (inci_name, kind, note). Rebuilds the database when the CSV is newer."""
    if not DB_PATH.exists() or DB_PATH.stat().st_mtime < CSV_PATH.stat().st_mtime:
        build_db()
    with sqlite3.connect(DB_PATH) as db:
        rows = db.execute("SELECT name, inci_name, kind, note FROM ingredient_names").fetchall()
    return {name: (inci, kind, note) for name, inci, kind, note in rows}


def inci_lookup(name: str, fuzzy: bool = True) -> InciMatch | None:
    """Find an ingredient name in the dictionary. None = we don't know it (not = it's wrong)."""
    table = _load()
    key = normalize(name)
    if not key:
        return None
    if key in table:
        inci, kind, note = table[key]
        return InciMatch(name, key, inci, kind, 100.0, note)
    if not fuzzy or len(key) < 6:
        return None
    # Fuzzy only against names that are WRONG on a label. A near-miss of a real INCI name
    # may just be another real INCI name we don't have (cetyl vs cetearyl alcohol).
    choices = [n for n, (_, kind, _) in table.items() if kind != "inci"]
    best = process.extractOne(key, choices, scorer=fuzz.ratio, score_cutoff=FUZZY_MIN_SCORE)
    if best is None:
        return None
    match, score, _ = best
    inci, kind, note = table[match]
    return InciMatch(name, match, inci, kind, round(score, 1), note)


def saponified_inci(name: str) -> str | None:
    """'saponified olive and coconut oils' -> 'Sodium Olivate, Sodium Cocoate' (best effort)."""
    key = normalize(name)
    if not key.startswith("saponified"):
        return None
    salts = {
        "olive": "Sodium Olivate",
        "coconut": "Sodium Cocoate",
        "palm kernel": "Sodium Palm Kernelate",
        "palm": "Sodium Palmate",
        "castor": "Sodium Castorate",
        "shea": "Sodium Shea Butterate",
        "tallow": "Sodium Tallowate",
        "lard": "Sodium Lardate",
        "avocado": "Sodium Avocadoate",
        "sunflower": "Sodium Sunflowerseedate",
    }
    found = []
    for word, salt in salts.items():
        if word in key and salt not in found and not (word == "palm" and "palm kernel" in key):
            found.append(salt)
    return ", ".join(found) or "the sodium salts of each oil (e.g. Sodium Olivate)"
