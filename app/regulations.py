"""Regulation search (Phase 4): find the rule text behind a finding, and answer questions about
the rules with citations to the exact source.

This is RAG (retrieval-augmented generation) in three steps:

    1. CHUNK   split the regulations into small pieces, each with a citation
               ("21 CFR 701.13(f)", "FDA: Cosmetic Ingredient Names")
    2. SEARCH  find the pieces that match a question         -> search_regulations()
    3. ANSWER  give only those pieces to Claude, with citations turned on, so every claim in
               the answer points at the exact words it came from -> answer_question()

The search here is keyword search (BM25, built into SQLite as "FTS5"), not embeddings. For a
few hundred chunks of legal text full of exact terms ("net quantity", "principal display
panel") keywords work well, cost nothing and need no extra service. Embeddings (vector
search) find matches by meaning instead of words; the lesson shows where they would plug in.

    uv run python -m scripts.fetch_regulations     # once: download the sources (free)
    uv run python -m app.regulations "where does the net weight go on a label?"
    uv run python -m app.regulations --answer "is 'Aqua' alone OK in a US ingredient list?"
"""

import argparse
import json
import re
import sqlite3
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

from app import config

REG_DIR = config.ROOT / "data" / "regulations"
RAW_DIR = REG_DIR / "raw"
CHUNKS_PATH = REG_DIR / "chunks.jsonl"  # readable copy of what the index holds
DB_PATH = REG_DIR / "regulations.sqlite"

ECFR_URL = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-21.xml?part={part}"
ECFR_TITLES_URL = "https://www.ecfr.gov/api/versioner/v1/titles.json"


@dataclass(frozen=True)
class Source:
    id: str  # file name in data/regulations/raw/
    kind: str  # "ecfr" (XML from the eCFR API) or "fda" (an FDA web page)
    title: str
    url: str  # where a person can read it


SOURCES = [
    Source("cfr-21-701", "ecfr", "21 CFR Part 701: Cosmetic Labeling",
           "https://www.ecfr.gov/current/title-21/chapter-I/subchapter-G/part-701"),
    Source("cfr-21-740", "ecfr", "21 CFR Part 740: Cosmetic Product Warning Statements",
           "https://www.ecfr.gov/current/title-21/chapter-I/subchapter-G/part-740"),
    Source("fda-labeling-summary", "fda", "FDA: Summary of Cosmetics Labeling Requirements",
           "https://www.fda.gov/cosmetics/labeling-regulations/summary-labeling-requirements"),
    Source("fda-ingredient-names", "fda", "FDA: Cosmetic Ingredient Names",
           "https://www.fda.gov/cosmetics/labeling/ingredient-names"),
    Source("fda-soap-faq", "fda", "FDA: Frequently Asked Questions on Soap",
           "https://www.fda.gov/cosmetics/cosmetic-products/frequently-asked-questions-soap"),
]  # fmt: skip

# Which part of the rules each rule id comes from: lets a finding point at its source.
RULE_CITATIONS = {
    "NETQ_": "21 CFR 701.13",
    "INGR_": "21 CFR 701.3",
    "BIZ_": "21 CFR 701.12",
    "CLAIM_SOAP": "21 CFR 701.20",
    "IDENTITY_": "21 CFR 701.11",
    "LABEL_MINIMAL": "21 CFR 701.10",
}

MAX_CHUNK_CHARS = 1800  # about 400 tokens: small enough to be specific, big enough to read


@dataclass
class Chunk:
    id: str  # unique, e.g. "cfr-21-701#701.13(f)"
    source: str  # Source.id
    citation: str  # what a person writes to point at it: "21 CFR 701.13(f)"
    heading: str  # "§ 701.13 Package form of cosmetic."
    url: str
    text: str


# ================================================================ 1. chunking


def _text(el: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


_PARA_RE = re.compile(r"^\(([a-z])\)")


def chunk_ecfr(xml: str, source: Source) -> list[Chunk]:
    """One chunk per lettered paragraph of each section: 701.13(a), 701.13(b), ...

    Short sections stay whole. A paragraph always keeps its section heading, so a chunk makes
    sense on its own ("§ 701.13 Package form of cosmetic. (f) The declaration shall ...").
    """
    root = ET.fromstring(xml)
    chunks = []
    for section in root.iter():
        if section.tag != "DIV8" or section.get("TYPE") != "SECTION":
            continue
        number = section.get("N", "").replace("§", "").strip()
        head_el = section.find("HEAD")
        heading = _text(head_el) if head_el is not None else f"§ {number}"
        paras = [_text(p) for p in section.iter() if p.tag in ("P", "FP") and _text(p)]
        url = f"https://www.ecfr.gov/current/title-21/section-{number}"
        whole = " ".join(paras)
        if len(whole) <= MAX_CHUNK_CHARS:
            groups = [("", paras)]
        else:
            groups: list[tuple[str, list[str]]] = []
            last = ""
            for p in paras:
                m = _PARA_RE.match(p)
                # A new top-level paragraph has a LATER letter than the last one. That skips the
                # deeper italic (a) eCFR nests inside (c). Letters that are also roman numerals,
                # (i), (v) and (x), only count when they're exactly the next letter.
                expected = chr(ord(last) + 1) if last else "a"
                if m and m[1] > last and (m[1] not in "ivx" or m[1] == expected):
                    last = m[1]
                    groups.append((f"({m[1]})", [p]))
                elif groups:
                    groups[-1][1].append(p)
                else:
                    groups.append(("", [p]))
        for label, ps in groups:
            for i, part in enumerate(_split_long(" ".join(ps))):
                suffix = f" part {i + 1}" if i else ""
                chunks.append(
                    Chunk(
                        id=f"{source.id}#{number}{label}{suffix}",
                        source=source.id,
                        citation=f"21 CFR {number}{label}",
                        heading=heading,
                        url=url,
                        text=part,
                    )
                )
    return chunks


class _PageText(HTMLParser):
    """Collect the headings and paragraphs inside <main> of an FDA page (skips menus)."""

    BLOCKS = {"p", "li", "h2", "h3", "h4", "td", "dd", "dt"}
    SKIP = {"script", "style", "nav", "noscript", "button", "form"}

    def __init__(self):
        super().__init__()
        self.in_main = 0
        self.skip = 0
        self.items: list[tuple[str, str]] = []  # (tag, text)
        self._tag, self._buf, self._bold = None, [], []
        self.in_bold = 0

    def handle_starttag(self, tag, attrs):
        if tag == "main" or (tag == "div" and ("role", "main") in attrs):
            self.in_main += 1
        if tag in self.SKIP:
            self.skip += 1
        if tag in self.BLOCKS and self.in_main and not self.skip:
            self._flush()
            self._tag = tag
        if tag in ("strong", "b"):
            self.in_bold += 1

    def handle_endtag(self, tag):
        if tag in ("strong", "b") and self.in_bold:
            self.in_bold -= 1
        if tag in self.BLOCKS:
            self._flush()
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "main" and self.in_main:
            self.in_main -= 1

    def handle_data(self, data):
        if self._tag and not self.skip:
            self._buf.append(data)
            if self.in_bold:
                self._bold.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        bold = re.sub(r"\s+", " ", "".join(self._bold)).strip()
        tag = self._tag
        # FAQ pages write each question as a bold-only paragraph: treat it as a heading.
        if tag == "p" and text and bold == text and text.endswith("?"):
            tag = "question"
        if tag and text:
            self.items.append((tag, text))
        self._tag, self._buf, self._bold = None, [], []


def chunk_fda_page(html: str, source: Source) -> list[Chunk]:
    """One chunk per heading (h2-h4, or a bold FAQ question) section, split further if long."""
    parser = _PageText()
    parser.feed(html)
    parser._flush()
    sections: list[tuple[str, list[str]]] = [(source.title, [])]
    for tag, text in parser.items:
        if tag in ("h2", "h3", "h4", "question"):
            sections.append((text, []))
        else:
            sections[-1][1].append(text)
    chunks = []
    for n, (heading, texts) in enumerate(sections):
        body = " ".join(texts)
        if len(body) < 40:  # an empty heading, or "Back to top"
            continue
        for i, part in enumerate(_split_long(body)):
            chunks.append(
                Chunk(
                    id=f"{source.id}#{n}" + (f".{i}" if i else ""),
                    source=source.id,
                    citation=f"{source.title}: {heading}" if heading != source.title
                    else source.title,
                    heading=heading,
                    url=source.url,
                    text=part,
                )
            )  # fmt: skip
    return chunks


def _split_long(text: str) -> list[str]:
    """Split text longer than MAX_CHUNK_CHARS at sentence ends."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.;:])\s+", text):
        if current and len(current) + len(sentence) > MAX_CHUNK_CHARS:
            parts.append(current.strip())
            current = ""
        current += sentence + " "
    if current.strip():
        parts.append(current.strip())
    return parts


def build_chunks(raw_dir: Path = RAW_DIR) -> list[Chunk]:
    chunks = []
    for source in SOURCES:
        path = raw_dir / (source.id + (".xml" if source.kind == "ecfr" else ".html"))
        if not path.exists():
            print(f"  missing {path.name}: run `uv run python -m scripts.fetch_regulations`",
                  file=sys.stderr)  # fmt: skip
            continue
        raw = path.read_text(encoding="utf-8")
        chunks += chunk_ecfr(raw, source) if source.kind == "ecfr" else chunk_fda_page(raw, source)
    return chunks


# ================================================================ 2. search


def build_index(chunks: list[Chunk] | None = None, db_path: Path = DB_PATH) -> int:
    """Write the chunks to a SQLite full-text index (and to chunks.jsonl for reading)."""
    chunks = build_chunks() if chunks is None else chunks
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as db:
        # porter = match word stems ("labels" finds "labeling"); citation and heading are
        # indexed too, so "701.13" or "soap" in a question can match them.
        db.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5("
            " id UNINDEXED, source UNINDEXED, url UNINDEXED, citation, heading, text,"
            " tokenize='porter unicode61')"
        )
        db.executemany(
            "INSERT INTO chunks (id, source, url, citation, heading, text) VALUES (?,?,?,?,?,?)",
            [(c.id, c.source, c.url, c.citation, c.heading, c.text) for c in chunks],
        )
    if db_path == DB_PATH:
        with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(asdict(c)) + "\n")
    return len(chunks)


# Words that are in almost every question and chunk: they only add noise to the ranking.
_STOPWORD_TEXT = (
    "a an the and or of to in on for is are be it its this that what which how do does "
    "can i my me we our you your with as at by from if must should may need when where "
    "who label labels labeling product products cosmetic cosmetics"
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def _fts_query(question: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9.]+", question.lower()) if w not in _STOPWORDS]
    # Quote each word so FTS5 doesn't read "or", "-" or ":" as operators; OR them together
    # and let BM25 rank chunks that match more (and rarer) words higher.
    return " OR ".join(f'"{w.strip(".")}"' for w in words if w.strip("."))


@dataclass
class Hit:
    chunk: Chunk
    score: float  # BM25: higher = better match (we flip SQLite's sign)


def search_regulations(question: str, k: int = 5, db_path: Path = DB_PATH) -> list[Hit]:
    """The k chunks that best match the question. Free, no API call."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} not found. Run `uv run python -m scripts.fetch_regulations` first."
        )
    query = _fts_query(question)
    if not query:
        return []
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            # Column weights for bm25(): citation x3, heading x2, text x1.
            "SELECT id, source, citation, heading, url, text, bm25(chunks, 3.0, 2.0, 1.0) "
            "FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks, 3.0, 2.0, 1.0) LIMIT ?",
            (query, k),
        ).fetchall()
    return [
        Hit(Chunk(id=i, source=s, citation=c, heading=h, url=u, text=t), round(-score, 3))
        for i, s, c, h, u, t, score in rows
    ]


def citation_for_rule(rule_id: str) -> str | None:
    """'NETQ_WRONG_UNIT' -> '21 CFR 701.13'."""
    for prefix, citation in RULE_CITATIONS.items():
        if rule_id.startswith(prefix):
            return citation
    return None


# ================================================================ 3. answer, with citations


ANSWER_SYSTEM = """\
You answer questions from small handmade cosmetic and soap makers about US labeling rules. \
Use only the regulation excerpts you are given. If they don't answer the question, say so \
plainly instead of answering from memory. Keep it short and practical (under 150 words), \
in plain language. This is general information, not legal advice."""


@dataclass
class CitedAnswer:
    question: str
    answer: str  # the answer text
    citations: list[dict]  # {"citation", "url", "quote"} for each claim, in order
    retrieved: list[str]  # citations of the chunks we gave the model
    cost_usd: float


def answer_question(question: str, k: int = 5, model: str | None = None) -> CitedAnswer:
    """Search, then ask Claude to answer from the hits only, citing them. COSTS MONEY
    (about $0.01-0.02 per question on Opus 5.5, much less on Haiku 5.5)."""
    from app.checker import FALLBACK_BETA, estimate_cost, get_client

    model = model or config.MODEL
    hits = search_regulations(question, k=k)
    if not hits:
        return CitedAnswer(question, "No matching regulation text found.", [], [], 0.0)
    documents = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": h.chunk.text},
            "title": h.chunk.citation,  # comes back in every citation as document_title
            "context": h.chunk.heading,
            "citations": {"enabled": True},
        }
        for h in hits
    ]
    extra = (
        {}
        if model.startswith("claude-haiku")
        else {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    )  # fmt: skip  (Haiku has no server-side fallback)
    response = get_client().beta.messages.create(
        model=model,
        max_tokens=2000,
        system=ANSWER_SYSTEM,
        messages=[{"role": "user", "content": [*documents, {"type": "text", "text": question}]}],
        output_config={"effort": "low"},
        **extra,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined the question")
    answer, cites = [], []
    for block in response.content:
        if block.type != "text":
            continue
        answer.append(block.text)
        for c in getattr(block, "citations", None) or []:
            hit = hits[c.document_index]
            cites.append({"citation": c.document_title or hit.chunk.citation,
                          "url": hit.chunk.url, "quote": c.cited_text.strip()})  # fmt: skip
    return CitedAnswer(
        question=question,
        answer="".join(answer).strip(),
        citations=cites,
        retrieved=[h.chunk.citation for h in hits],
        cost_usd=estimate_cost(response.model, response.usage),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the labeling regulations.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="how many chunks to return / use")
    parser.add_argument("--answer", action="store_true", help="ask Claude (costs ~$0.02)")
    parser.add_argument("--model", help="e.g. claude-haiku-5-5 for a cheaper answer")
    parser.add_argument("--rebuild", action="store_true", help="re-chunk and re-index first")
    args = parser.parse_args()
    if args.rebuild or not DB_PATH.exists():
        print(f"Indexed {build_index()} chunks.")
    if not args.answer:
        for n, hit in enumerate(search_regulations(args.question, k=args.k), 1):
            print(f"{n}. [{hit.score:5.2f}] {hit.chunk.citation}  {hit.chunk.url}")
            print(f"   {hit.chunk.text[:220]}{'...' if len(hit.chunk.text) > 220 else ''}\n")
        return 0
    result = answer_question(args.question, k=args.k, model=args.model)
    print(result.answer + "\n")
    seen = []
    for c in result.citations:
        if c["citation"] not in seen:
            seen.append(c["citation"])
            print(f'[{len(seen)}] {c["citation"]}  {c["url"]}\n    "{c["quote"][:200]}"')
    print(f"\nCost: ${result.cost_usd:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
