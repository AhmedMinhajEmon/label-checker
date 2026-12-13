"""Tests for regulation search (app/regulations.py). Free: small made-up fixtures, no network."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app import checker, regulations
from app.regulations import SOURCES, Chunk, build_index, chunk_ecfr, chunk_fda_page

FIXTURES = Path(__file__).parent / "fixtures"
CFR = next(s for s in SOURCES if s.id == "cfr-21-701")
FDA = next(s for s in SOURCES if s.id == "fda-ingredient-names")


@pytest.fixture
def chunks():
    xml = (FIXTURES / "ecfr_sample.xml").read_text(encoding="utf-8")
    html = (FIXTURES / "fda_sample.html").read_text(encoding="utf-8")
    return chunk_ecfr(xml, CFR) + chunk_fda_page(html, FDA)


@pytest.fixture
def db(tmp_path, chunks):
    path = tmp_path / "regs.sqlite"
    build_index(chunks, db_path=path)
    return path


def test_short_sections_stay_whole(chunks):
    whole = [c for c in chunks if c.citation == "21 CFR 701.12"]
    assert len(whole) == 1
    assert "ZIP Code" in whole[0].text
    assert whole[0].url.endswith("section-701.12")


def test_long_sections_split_by_lettered_paragraph(chunks):
    cites = [c.citation for c in chunks if c.citation.startswith("21 CFR 701.13")]
    cites = list(dict.fromkeys(cites))  # a long paragraph is split in parts with one citation
    assert cites == ["21 CFR 701.13(a)", "21 CFR 701.13(b)", "21 CFR 701.13(f)"]
    b = " ".join(c.text for c in chunks if c.citation == "21 CFR 701.13(b)")
    # (1) and the roman numeral (i) belong to paragraph (b), not to a new "(i)" paragraph
    assert "roman numeral" in b
    assert all(len(c.text) <= regulations.MAX_CHUNK_CHARS for c in chunks)


def test_fda_page_chunks_by_heading_and_skips_menus(chunks):
    fda = [c for c in chunks if c.source == FDA.id]
    assert [c.heading for c in fda] == [
        "FDA: Cosmetic Ingredient Names",  # text before the first h2: the page itself
        "Water and fragrance",
        "Trade names",
    ]
    text = " ".join(c.text for c in fda)
    assert "menu" not in text and "Footer" not in text and "ignore me" not in text
    assert fda[1].citation == "FDA: Cosmetic Ingredient Names: Water and fragrance"


def test_search_finds_the_right_paragraph(db):
    hits = regulations.search_regulations("where on the display panel?", db_path=db)
    assert hits[0].chunk.citation == "21 CFR 701.13(f)"
    hits = regulations.search_regulations("solid or liquid: weight or fluid measure", db_path=db)
    assert hits[0].chunk.citation == "21 CFR 701.13(b)"
    hits = regulations.search_regulations("Is Aqua OK instead of water?", db_path=db)
    assert hits[0].chunk.source == FDA.id
    hits = regulations.search_regulations("street address and ZIP", db_path=db, k=1)
    assert [h.chunk.citation for h in hits] == ["21 CFR 701.12"]


def test_search_handles_odd_input(db):
    assert regulations.search_regulations("the and of", db_path=db) == []  # only stopwords
    assert regulations.search_regulations('"weight" OR -fluid: (701.13)', db_path=db)
    with pytest.raises(FileNotFoundError):
        regulations.search_regulations("x", db_path=db.parent / "missing.sqlite")


def test_rule_citations():
    assert regulations.citation_for_rule("NETQ_WRONG_UNIT") == "21 CFR 701.13"
    assert regulations.citation_for_rule("INGR_NON_INCI") == "21 CFR 701.3"
    assert regulations.citation_for_rule("CLAIM_DRUG") is None


def test_answer_question_returns_citations(monkeypatch, db):
    hit_chunk = Chunk("x", "cfr-21-701", "21 CFR 701.13(f)", "§ 701.13", "https://e/701.13",
                      "within the bottom 30 percent")  # fmt: skip
    monkeypatch.setattr(regulations, "search_regulations",
                        lambda q, k=5: [regulations.Hit(hit_chunk, 1.0)])  # fmt: skip
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        cite = SimpleNamespace(document_index=0, document_title="21 CFR 701.13(f)",
                               cited_text="within the bottom 30 percent")  # fmt: skip
        return SimpleNamespace(
            model="claude-opus-5-5",
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="text", text="Put it ", citations=None),
                SimpleNamespace(type="text", text="in the bottom 30%.", citations=[cite]),
            ],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100,
                                  cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )  # fmt: skip

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(checker, "get_client", lambda: client)
    result = regulations.answer_question("where does net weight go?")
    assert result.answer == "Put it in the bottom 30%."
    assert result.citations == [{"citation": "21 CFR 701.13(f)", "url": "https://e/701.13",
                                 "quote": "within the bottom 30 percent"}]  # fmt: skip
    doc = calls[0]["messages"][0]["content"][0]
    assert doc["citations"] == {"enabled": True} and doc["title"] == "21 CFR 701.13(f)"
    assert "output_format" not in calls[0]  # citations can't be combined with structured output
    assert result.cost_usd > 0


def test_faq_bold_question_becomes_heading():
    from app.regulations import SOURCES, chunk_fda_page

    source = next(s for s in SOURCES if s.id == "fda-soap-faq")
    html = (
        "<main><p><strong>What if my soap is natural?</strong></p>"
        "<p>FDA does not define natural, so the same labeling rules apply to it as to"
        " any other soap.</p><h4>Related Resources</h4>"
        "<p>A list of links to other pages that explain more about soap.</p></main>"
    )
    headings = [c.heading for c in chunk_fda_page(html, source)]
    assert headings == ["What if my soap is natural?", "Related Resources"]


def test_nested_italic_and_roman_paragraphs_stay_in_parent():
    from app.regulations import SOURCES, chunk_ecfr

    source = next(s for s in SOURCES if s.id == "cfr-21-701")
    filler = " Some words about ingredient names on the label." * 30
    xml = (
        '<ECFR><DIV8 N="701.3" TYPE="SECTION"><HEAD>§ 701.3 Designation of ingredients.</HEAD>'
        f"<P>(a) The label shall bear a declaration.{filler}</P>"
        f"<P>(b) The declaration shall be prominent.{filler}</P>"
        "<P>(c) An ingredient shall be identified by:</P>"
        "<P>(i) CTFA Cosmetic Ingredient Dictionary.</P>"
        "<P>(<I>a</I>) The following names are not adopted.</P>"
        "<P>(v) USAN and the USP dictionary of drug names.</P>"
        "<P>(d) Where a cosmetic is also a drug, list the active ingredients first.</P>"
        "</DIV8></ECFR>"
    )
    cites = [c.citation for c in chunk_ecfr(xml, source)]
    assert sorted(set(cites)) == [f"21 CFR 701.3({x})" for x in "abcd"]
    c_text = " ".join(c.text for c in chunk_ecfr(xml, source) if c.citation.endswith("(c)"))
    assert "not adopted" in c_text and "USAN" in c_text
