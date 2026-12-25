"""Build the question-answer dataset with a local teacher model (Qwen3-8B via Ollama), then verify it.

    python -m niyam.dataset generate --train 900 --test 160      # resumable; appends to data/qa/raw.jsonl
    python -m niyam.dataset split                                # verify, dedupe, write train/test files

Design
- Test questions come only from HELD-OUT directions (no chunk of them is used for training), so the evaluation
  measures whether the model learned to answer from unseen regulations, not whether it memorised them.
- The teacher writes 2 questions per chunk: specific, standalone (they name the topic, since a user would not see
  the passage), with a short answer taken from the passage, and a question type.
- Test pairs are checked by a separate LLM verification call (answerable from the passage alone, answer fully
  supported); training pairs by a free lexical check (numbers and 70 % of content words in the passage). About 12 % of items are "unanswerable" questions (out of scope: SEBI, insurance, tax, or details the
  corpus does not cover) so the model learns to refuse instead of inventing rules.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import List, Literal

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from .parse import Chunk, load_chunks, short_title

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "data" / "qa"
TEACHER = "qwen3:8b"
HELDOUT_FRACTION = 0.18
SEED = 7


class QAPair(BaseModel):
    question: str = Field(description="A specific, standalone question a bank employee or customer might ask")
    answer: str = Field(description="A short answer (1-3 sentences) using only facts in the passage")
    qtype: Literal["factual", "numeric", "procedural", "definition", "eligibility"]


class QASet(BaseModel):
    pairs: List[QAPair]


class Check(BaseModel):
    answerable_from_passage: bool
    answer_fully_supported: bool
    standalone: bool = Field(description="Understandable without seeing the passage")


class Unanswerable(BaseModel):
    questions: List[str]


GEN_SYS = (
    "You write evaluation questions for an assistant that answers questions about Reserve Bank of India (RBI) "
    "Master Directions. Given one passage, write {n} different questions that the passage answers. Rules: "
    "(1) each question must make sense on its own, so name the topic or the direction (e.g. 'Under RBI's KYC "
    "directions for commercial banks, ...'); never say 'the passage' or 'this paragraph'; "
    "(2) prefer questions with a precise answer: numbers, limits, timelines, conditions, definitions, who must do what; "
    "(3) the answer is 1-3 sentences, uses only the passage, and copies numbers and terms exactly. /no_think"
)
CHECK_SYS = (
    "You verify question-answer pairs against a passage from an RBI Master Direction. Answer strictly: is the "
    "question answerable from the passage alone, is every fact in the answer supported by the passage, and is the "
    "question understandable without seeing the passage? /no_think"
)
UNANS_SYS = (
    "Write {n} realistic questions that a bank customer or employee in India might ask, which RBI Master Directions "
    "on banking regulation would NOT answer: e.g. about SEBI mutual fund rules, income-tax slabs, insurance "
    "claims, a specific bank's internal policy or current interest rate, stock tips, or GST. Make them varied and "
    "specific. /no_think"
)


def teacher(temperature: float = 0.3) -> ChatOllama:
    return ChatOllama(model=TEACHER, temperature=temperature, num_ctx=4096, reasoning=False)


def doc_split(chunks: List[Chunk]):
    docs = sorted({c.doc_id for c in chunks})
    rng = random.Random(SEED)
    rng.shuffle(docs)
    n = max(1, round(len(docs) * HELDOUT_FRACTION))
    return set(docs[n:]), set(docs[:n])


def usable(c: Chunk) -> bool:
    if c.refs[0] == "cover" or len(c.text) < 350:
        return False
    pipes = c.text.count(" | ")
    return pipes < len(c.text) / 120          # skip chunks that are mostly table cells


def sample_chunks(chunks: List[Chunk], doc_ids: set, n_chunks: int, rng: random.Random) -> List[Chunk]:
    """Round-robin across documents so large directions do not dominate."""
    by_doc = {}
    for c in chunks:
        if c.doc_id in doc_ids and usable(c):
            by_doc.setdefault(c.doc_id, []).append(c)
    pools = [rng.sample(v, len(v)) for v in by_doc.values()]
    out = []
    while len(out) < n_chunks and any(pools):
        for p in pools:
            if p and len(out) < n_chunks:
                out.append(p.pop())
    return out


def passage(c: Chunk) -> str:
    return f"Direction: {short_title(c.title)}\nSection: {c.heading}\nPara {c.refs[0]}\n\n{c.text}"


def lexical_check(question: str, answer: str, text: str) -> bool:
    """Every number in the answer is in the passage, and at least 70 % of its content words are."""
    from .prompts import numbers
    if not numbers(answer) <= numbers(text):
        return False
    words = [w for w in re.findall(r"[a-z]{4,}", answer.lower())]
    if not words:
        return False
    body = text.lower()
    return sum(w in body for w in words) / len(words) >= 0.7 and len(question.split()) >= 6


def generate(n_train: int, n_test: int, log=print):
    QA.mkdir(parents=True, exist_ok=True)
    raw_f = QA / "raw.jsonl"
    done = {json.loads(l)["chunk_id"] for l in raw_f.read_text().splitlines()} if raw_f.exists() else set()
    chunks = load_chunks()
    train_docs, test_docs = doc_split(chunks)
    (QA / "split_docs.json").write_text(json.dumps(dict(train=sorted(train_docs), test=sorted(test_docs)), indent=1))
    rng = random.Random(SEED)
    train_plan = [(c, "train") for c in sample_chunks(chunks, train_docs, n_train // 2, rng)]
    test_plan = [(c, "test") for c in sample_chunks(chunks, test_docs, n_test // 2, rng)]
    plan = test_plan + train_plan          # test first, so stopping early still leaves a complete test set
    gen = teacher().with_structured_output(QASet)
    check = teacher(0.0).with_structured_output(Check)
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()
    todo = [(c, split) for c, split in plan if c.id not in done]
    counter = {"n": 0}

    def work(item):
        c, split = item
        try:
            qs = gen.invoke([("system", GEN_SYS.format(n=2)), ("human", passage(c))]).pairs[:2]
        except Exception as e:
            log(f"  ! gen {c.id}: {type(e).__name__}")
            return
        rows = []
        for q in qs:
            if split == "train":            # free lexical check; the test set gets the LLM verifier
                ok = lexical_check(q.question, q.answer, c.text)
            else:
                try:
                    v = check.invoke([("system", CHECK_SYS),
                                      ("human", f"{passage(c)}\n\nQuestion: {q.question}\nAnswer: {q.answer}")])
                    ok = v.answerable_from_passage and v.answer_fully_supported and v.standalone
                except Exception:
                    ok = False
            rows.append(dict(chunk_id=c.id, doc_id=c.doc_id, split=split, question=q.question, answer=q.answer,
                             qtype=q.qtype, verified=ok, refs=c.refs, cite=c.cite))
        with lock:
            with open(raw_f, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            counter["n"] += 1
            if counter["n"] % 10 == 0:
                log(f"  {counter['n']}/{len(todo)} chunks", flush=True) if False else print(f"  {counter['n']}/{len(todo)} chunks", flush=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(work, todo))
    # unanswerable questions, once
    un_f = QA / "unanswerable.jsonl"
    if not un_f.exists():
        gen_u = teacher(0.8).with_structured_output(Unanswerable)
        qs = []
        for _ in range(12):
            try:
                qs += gen_u.invoke([("system", UNANS_SYS.format(n=12)), ("human", "Write them.")]).questions
            except Exception:
                pass
        qs = list(dict.fromkeys(q.strip() for q in qs if len(q.split()) >= 5))
        rng.shuffle(qs)
        with open(un_f, "w", encoding="utf-8") as fh:
            for j, q in enumerate(qs):
                fh.write(json.dumps(dict(question=q, split="test" if j % 4 == 0 else "train"), ensure_ascii=False) + "\n")
        log(f"  {len(qs)} unanswerable questions")


def _norm(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower())


def split(log=print):
    rows = [json.loads(l) for l in (QA / "raw.jsonl").read_text().splitlines()]
    kept, seen = [], set()
    for r in rows:
        k = _norm(r["question"])
        if r["verified"] and k not in seen and not re.search(r"\b(the|this) (passage|paragraph|text)\b", r["question"], re.I):
            seen.add(k)
            kept.append(r)
    un = [json.loads(l) for l in (QA / "unanswerable.jsonl").read_text().splitlines()]
    for s in ("train", "test"):
        items = [r for r in kept if r["split"] == s] + \
                [dict(question=u["question"], answer=None, qtype="unanswerable", chunk_id=None, doc_id=None,
                      split=s, refs=None, cite=None) for u in un if u["split"] == s]
        random.Random(SEED).shuffle(items)
        with open(QA / f"{s}.jsonl", "w", encoding="utf-8") as fh:
            for r in items:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"  {s}: {len(items)} items ({sum(r['qtype'] == 'unanswerable' for r in items)} unanswerable)")
    log(f"  verification kept {len(kept)}/{len(rows)} generated pairs")


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--train", type=int, default=900)
    g.add_argument("--test", type=int, default=160)
    sub.add_parser("split")
    a = p.parse_args(argv)
    generate(a.train, a.test) if a.cmd == "generate" else split()


if __name__ == "__main__":
    main()
