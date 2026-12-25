"""Parse a Master Direction's HTML into paragraphs with their legal reference, then into retrieval chunks.

A paragraph's reference follows the document's own numbering: a section ("3", or "5.2.3" in older directions)
followed by nested clauses, e.g. "3(1)(d)" or "5.2.3(ii)". Chunks group consecutive paragraphs of one section
(about 1,200 characters), so every chunk can be cited as "<direction>, para <first ref>–<last ref>".
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"

SECTION = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,3})\.?\s+(\S.*)$")
CLAUSE_NUM = re.compile(r"^\((\d{1,3})\)\s*(.*)$")
CLAUSE_LET = re.compile(r"^\(([a-z]{1,2})\)\s*(.*)$")
CLAUSE_ROM = re.compile(r"^\(((?:x{0,3})(?:ix|iv|v?i{0,3}))\)\s*(.*)$")
CHAPTER = re.compile(r"^(Chapter|CHAPTER|Part|PART|Annex|ANNEX|Appendix|APPENDIX|Schedule)\b[\s\-–:]*([IVXLC\d]+)?", re.I)
ROMAN = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"}


@dataclass
class Para:
    ref: str
    text: str
    heading: str = ""
    chapter: str = ""


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    department: str
    date: str
    chapter: str
    heading: str
    refs: List[str]
    text: str
    url: str = ""

    @property
    def cite(self) -> str:
        r = self.refs[0] if len(self.refs) == 1 or self.refs[0] == self.refs[-1] else f"{self.refs[0]}–{self.refs[-1]}"
        return f"{short_title(self.title)}, para {r}"


def short_title(title: str) -> str:
    t = re.sub(r"\s*\(Updated as on[^)]*\)", "", title)
    t = re.sub(r"^(Master Directions?\s*[-–]\s*)?Reserve Bank of India\s*", "", t).strip(" -–")
    t = re.sub(r"^[\[(]|[\])]\s*(Directions|Guidelines),?\s*\d{4}$", "", t).strip(" -–[]()")
    return t or title


def _blocks(container) -> List[str]:
    """Text blocks in reading order: paragraphs, list items and table rows (cells joined by ' | ')."""
    def is_data_table(t) -> bool:
        # layout tables wrap whole pages; data tables have no nested tables and short cells
        if t.find("table"):
            return False
        return all(len(c.get_text(" ", strip=True)) < 1500 for c in t.find_all(["td", "th"]))

    data_tables = {id(t) for t in container.find_all("table") if is_data_table(t)}

    def in_data_table(el) -> bool:
        t = el.find_parent("table")
        return t is not None and id(t) in data_tables

    out = []
    for el in container.find_all(["p", "li", "tr", "h1", "h2", "h3", "h4"]):
        if el.name == "tr":
            if not in_data_table(el):
                continue                   # a layout row: its paragraphs are read one by one
        elif in_data_table(el):
            continue                       # taken with its table row
        if el.name == "li" and el.find("p"):
            continue
        if el.name == "tr":
            cells = [c.get_text(" ", strip=True) for c in el.find_all(["td", "th"], recursive=False)]
            text = " | ".join(c for c in cells if c)
        else:
            text = el.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            out.append(text)
    return out


def parse_paragraphs(html: str) -> List[Para]:
    soup = BeautifulSoup(html, "lxml")
    for sup in soup.find_all("sup"):          # footnote markers ("10. ³ Every bank ...")
        sup.decompose()
    body = soup.select_one(".tablecontent2") or soup.body
    paras: List[Para] = []
    section, num, let, rom = "0", None, None, None
    heading, chapter = "Cover letter", ""
    started = False                                    # skip the circular's cover letter refs until section 1
    for text in _blocks(body):
        if len(text) < 3 or text.startswith("Back to Top"):
            continue
        if CHAPTER.match(text) and len(text) < 140:
            chapter, heading = text, text
            continue
        m = SECTION.match(text)
        if m and (started or m.group(1) in ("1", "1.1")) and len(m.group(1)) <= 9:
            started = True
            section, num, let, rom = m.group(1), None, None, None
            if len(m.group(2)) < 90 and not m.group(2).endswith("."):
                heading = m.group(2)               # a short title line: "3. Definitions"
                continue
        else:
            m2 = CLAUSE_NUM.match(text)
            m3 = CLAUSE_LET.match(text)
            m4 = CLAUSE_ROM.match(text)
            if m2:
                num, let, rom = m2.group(1), None, None
            elif m4 and m4.group(1) in ROMAN and not (m3 and let and ord(m3.group(1)[0]) == ord(let[-1]) + 1):
                rom = m4.group(1)
            elif m3:
                let, rom = m3.group(1), None
        ref = section + (f"({num})" if num else "") + (f"({let})" if let else "") + (f"({rom})" if rom else "")
        paras.append(Para(ref=ref if started else "cover", text=text, heading=heading, chapter=chapter))
    return paras


def make_chunks(paras: List[Para], meta: dict, max_chars: int = 1200) -> List[Chunk]:
    chunks, cur = [], []

    def flush():
        if not cur:
            return
        top = cur[0].ref.split("(")[0]
        text = "\n".join(p.text for p in cur)
        chunks.append(Chunk(id=f"{meta['id']}:{len(chunks)}", doc_id=meta["id"], title=meta["title"],
                            department=meta.get("department") or "", date=meta.get("date") or "",
                            chapter=cur[0].chapter, heading=cur[0].heading, refs=[cur[0].ref, cur[-1].ref],
                            text=text, url=f"https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={meta['id']}"))
        cur.clear()

    for p in paras:
        same_section = cur and cur[0].ref.split("(")[0].split(".")[0] == p.ref.split("(")[0].split(".")[0]
        size = sum(len(x.text) for x in cur)
        if cur and (not same_section or size + len(p.text) > max_chars):
            flush()
        cur.append(p)
    flush()
    return chunks


def build(min_chars: int = 200) -> List[Chunk]:
    meta = {r["id"]: r for r in json.loads((ROOT / "data" / "selection.json").read_text())}
    PROC.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    for doc_id, m in meta.items():
        f = RAW / "html" / f"{doc_id}.html"
        if not f.exists():
            continue
        paras = parse_paragraphs(f.read_text(encoding="utf-8"))
        chunks = [c for c in make_chunks(paras, m) if len(c.text) >= min_chars or c.refs[0] != "cover"]
        all_chunks += chunks
    with open(PROC / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return all_chunks


def load_chunks() -> List[Chunk]:
    return [Chunk(**json.loads(l)) for l in (PROC / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    cs = build()
    docs = len({c.doc_id for c in cs})
    print(f"{len(cs)} chunks from {docs} directions; mean {sum(len(c.text) for c in cs) // len(cs)} chars")
