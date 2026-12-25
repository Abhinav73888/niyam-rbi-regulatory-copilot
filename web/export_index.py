"""Export the corpus for the in-browser demo (docs/data/chunks.json); web/embed.mjs then adds the vectors.

Each record: id, citation, source URL, heading and text (cut to 1,100 characters, as in the prompt).
"""
from __future__ import annotations

import json
from pathlib import Path

from niyam.parse import load_chunks, short_title
from niyam.retrieve import doc_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [dict(id=c.id, doc=short_title(c.title), ref=c.refs[0], cite=c.cite, url=c.url, heading=c.heading,
                 text=c.text[:1100], embed_text=doc_text(c)[:1600]) for c in load_chunks()]
    docs = {}
    for c in load_chunks():
        docs.setdefault(c.doc_id, dict(title=short_title(c.title), date=c.date, url=c.url))
    (OUT / "chunks.json").write_text(json.dumps(dict(chunks=rows, docs=docs), ensure_ascii=False))
    print(f"{len(rows)} chunks, {len(docs)} directions → {OUT / 'chunks.json'}")


if __name__ == "__main__":
    main()
