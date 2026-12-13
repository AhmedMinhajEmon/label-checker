"""Tests for the INCI dictionary (app/inci.py)."""

import sqlite3

from app import inci


def test_exact_lookup_after_cleaning_marketing_words():
    m = inci.inci_lookup("Organic Unrefined Shea Butter*")
    assert m.kind == "common"
    assert m.inci_name == "Butyrospermum Parkii (Shea) Butter"
    assert not m.fuzzy


def test_inci_names_are_recognised():
    assert inci.inci_lookup("Tocopherol").kind == "inci"
    assert inci.inci_lookup("WATER").kind == "inci"


def test_aqua_alone_is_not_a_us_label_name():
    m = inci.inci_lookup("Aqua")
    assert m.kind == "common"
    assert m.inci_name == "Water (Aqua)"


def test_fuzzy_match_for_typos_but_not_for_real_inci_names():
    m = inci.inci_lookup("Shae Butter")
    assert m.fuzzy and m.name == "shea butter"
    # 'Cetearyl Alcohol' is close to 'Cetyl Alcohol' but both are real: never fuzzy to INCI.
    assert inci.inci_lookup("Cetostearyl Alcohol") is None
    assert inci.inci_lookup("Shae Butter", fuzzy=False) is None


def test_unknown_and_empty_names():
    assert inci.inci_lookup("Moonbeam Extract") is None
    assert inci.inci_lookup("  * ") is None
    assert inci.inci_lookup("Oils") is not None  # short names: exact match only
    assert inci.inci_lookup("Oilz") is None


def test_saponified_names():
    assert inci.saponified_inci("Saponified Olive, Coconut & Palm Oils") == (
        "Sodium Olivate, Sodium Cocoate, Sodium Palmate"
    )
    assert inci.saponified_inci("saponified palm kernel oil") == "Sodium Palm Kernelate"
    assert "Sodium Olivate" in inci.saponified_inci("saponified oils")
    assert inci.saponified_inci("Olive Oil") is None


def test_build_db_from_csv(tmp_path):
    csv_path = tmp_path / "names.csv"
    csv_path.write_text("name,inci_name,kind,note\nShea Butter,Butyrospermum Parkii (Shea) "
                        "Butter,common,\n", encoding="utf-8")  # fmt: skip
    db = inci.build_db(csv_path, tmp_path / "x.sqlite")
    with sqlite3.connect(db) as conn:
        row = conn.execute("SELECT kind FROM ingredient_names WHERE name='shea butter'")
        assert row.fetchone() == ("common",)


def test_dictionary_has_no_conflicting_rows():
    table = inci._load()
    assert len(table) > 150
    for name, (inci_name, kind, _) in table.items():
        assert name == name.lower().strip()
        if kind in ("inci", "common", "trade", "drug_active", "raw_material"):
            assert inci_name, name
