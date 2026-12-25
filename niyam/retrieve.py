"""Hybrid retrieval with reranking.

    BM25 (lexical, good at "para 4(11)", "CRR", exact terms)  ─┐
                                                               ├─ reciprocal-rank fusion → top 40 → cross-encoder → top k
    bge-small-en-v1.5 dense vectors (semantic)               ─┘

The index (vectors + BM25) is built once from data/processed/chunks.jsonl and cached in data/index/.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .parse import Chunk, load_chunks

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
STOP = set("the a an of to in and or for with on by is are was were be this that it as at from which what how shall "
           "any such under its their be been has have may can not no".split())


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


def doc_text(c: Chunk) -> str:
    """What gets embedded and indexed: title and heading give context that a paragraph alone lacks."""
    return f"{c.title}\n{c.heading}\n{c.text}"


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="mps")


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="mps", max_length=512)


class Retriever:
    def __init__(self, chunks: Optional[List[Chunk]] = None):
        self.chunks = chunks or load_chunks()
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(doc_text(c)) for c in self.chunks])
        self.vecs = self._vectors()

    def _vectors(self) -> np.ndarray:
        INDEX.mkdir(parents=True, exist_ok=True)
        ids_f, vec_f = INDEX / "ids.json", INDEX / "vectors.npy"
        import hashlib
        key = hashlib.sha256((EMBED_MODEL + "".join(doc_text(c) for c in self.chunks)).encode()).hexdigest()
        ids = {"key": key, "n": len(self.chunks)}
        if vec_f.exists() and ids_f.exists() and json.loads(ids_f.read_text()) == ids:
            return np.load(vec_f)
        vecs = _embedder().encode([doc_text(c) for c in self.chunks], batch_size=64, normalize_embeddings=True,
                                  show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
        np.save(vec_f, vecs)
        ids_f.write_text(json.dumps(ids))
        return vecs

    def _filter(self, doc_ids: Optional[Sequence[str]]) -> np.ndarray:
        if not doc_ids:
            return np.arange(len(self.chunks))
        keep = set(doc_ids)
        return np.array([i for i, c in enumerate(self.chunks) if c.doc_id in keep], dtype=int)

    def search(self, query: str, k: int = 5, mode: str = "hybrid+rerank", doc_ids: Optional[Sequence[str]] = None,
               pool: int = 40) -> List[Chunk]:
        """mode: "bm25" | "dense" | "hybrid" | "hybrid+rerank"."""
        idx = self._filter(doc_ids)
        if len(idx) == 0:
            return []
        lex = dense = None
        if mode != "dense":
            s = np.asarray(self.bm25.get_scores(tokenize(query)))[idx]
            lex = idx[np.argsort(-s)]
        if mode != "bm25":
            q = _embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True)
            s = self.vecs[idx] @ q
            dense = idx[np.argsort(-s)]
        if mode == "bm25":
            ranked = list(lex)
        elif mode == "dense":
            ranked = list(dense)
        else:
            rrf = {}
            for lst in (lex, dense):
                for r, i in enumerate(lst[:100]):
                    rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + r + 1)
            ranked = sorted(rrf, key=lambda i: -rrf[i])
        scores = None
        if mode == "hybrid+rerank":
            cand = ranked[:pool]
            raw = np.asarray(_reranker().predict([(query, doc_text(self.chunks[i])) for i in cand], batch_size=16))
            order = np.argsort(-raw)
            ranked, scores = [cand[j] for j in order], [float(raw[j]) for j in order]
        self.last_scores = scores[:k] if scores else None     # reranker relevance (0-1) of the returned chunks
        return [self.chunks[i] for i in ranked[:k]]

    def titles(self) -> List[tuple]:
        seen = {}
        for c in self.chunks:
            seen.setdefault(c.doc_id, c.title)
        return list(seen.items())


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
