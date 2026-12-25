"""Collect RBI Master Directions from rbi.org.in.

    python -m niyam.collect index            # list all Master Directions (department, date, title, id, PDF)
    python -m niyam.collect fetch --ids ...   # download the HTML text of selected directions

The HTML view of a Master Direction keeps its numbered paragraphs ("4.2", "(iii)"), which lets answers cite the
exact paragraph. Requests are spaced out (1.5 s) and cached on disk, so the site is hit once per document.
Raw documents stay in data/raw/ and are not committed: run the collector to rebuild them.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.rbi.org.in/Scripts/"
INDEX_URL = BASE + "BS_ViewMasterDirections.aspx"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (research project; polite crawler)"}


def _get(url: str, cache: Path, delay: float = 1.5) -> str:
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    time.sleep(delay)
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    r.encoding = r.apparent_encoding or "utf-8"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8")
    return r.text


def parse_index(page: str) -> list[dict]:
    """Rows of the index: each table starts with a department header, then date headers, then links."""
    soup = BeautifulSoup(page, "lxml")
    rows, dept, date = [], None, None
    for table in soup.select("table.tablebg"):
        for tr in table.find_all("tr"):
            head = tr.find("td", class_="tableheader")
            if head:
                text = head.get_text(" ", strip=True)
                if re.match(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}$", text):
                    date = text
                else:
                    dept, date = text, None
                continue
            a = tr.find("a", class_="link2")
            if not a or "id=" not in a.get("href", ""):
                continue
            pdf = tr.find("a", href=re.compile(r"\.pdf$", re.I))
            size = re.search(r"\(([\d.]+\s*[kKmM][bB])\)", tr.get_text(" "))
            rows.append(dict(id=re.search(r"id=(\d+)", a["href"]).group(1), title=a.get_text(" ", strip=True),
                             department=dept, date=date, pdf=pdf["href"] if pdf else None,
                             pdf_size=size.group(1) if size else None))
    # the same direction can be listed twice; keep the first
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def index() -> list[dict]:
    rows = parse_index(_get(INDEX_URL, RAW / "md_index.html", delay=0))
    (RAW / "index.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return rows


def fetch(doc_id: str) -> Path:
    return RAW / "html" / f"{doc_id}.html" if (RAW / "html" / f"{doc_id}.html").exists() else \
        (_get(f"{BASE}BS_ViewMasDirections.aspx?id={doc_id}", RAW / "html" / f"{doc_id}.html") and
         RAW / "html" / f"{doc_id}.html")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    f = sub.add_parser("fetch")
    f.add_argument("--ids", nargs="*", help="direction ids; default: data/selection.json")
    a = p.parse_args(argv)
    if a.cmd == "index":
        rows = index()
        depts = {}
        for r in rows:
            depts[r["department"]] = depts.get(r["department"], 0) + 1
        print(f"{len(rows)} Master Directions")
        for d, n in sorted(depts.items(), key=lambda x: -x[1]):
            print(f"  {n:>3}  {d}")
    else:
        ids = a.ids or [r["id"] for r in json.loads((ROOT / "data" / "selection.json").read_text())]
        for i, d in enumerate(ids, 1):
            fetch(d)
            print(f"  {i}/{len(ids)} {d}", flush=True)


if __name__ == "__main__":
    main()
