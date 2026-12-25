"""Agentic RAG pipeline (LangGraph): corrective retrieval, grounded generation and a self-check.

    retrieve ──► grade ──(weak evidence)──► rewrite ──► retrieve again ──► grade ──(still weak)──► refuse
                   │                                                         │
                   └──(strong)──► generate ──► self-check ──(fail, once)──► generate with feedback
                                                   │
                                                   └──(pass)──► answer with citations

- grade: the cross-encoder's relevance score of the best passage (calibrated 0-1). Below TAU the question is
  probably outside the corpus or phrased in other words, so the query is rewritten once into RBI terminology.
- self-check (no LLM call, so it costs nothing): the answer must cite at least one passage, every cited number
  must exist in the passages it cites, and an answer may not be both a claim and a refusal.
"""
from __future__ import annotations

import re
import time
from typing import List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from .llm import Student
from .parse import Chunk
from .prompts import REFUSAL, citations, is_refusal, messages, numbers
from .retrieve import get_retriever

TAU = 0.35            # minimum reranker score of the best passage to attempt an answer
K = 5

REWRITE = ("Rewrite the user's question as a short search query in the formal terminology of RBI Master "
           "Directions (e.g. 'periodic updation of KYC', 'penal interest', 'Internal Ombudsman'). Reply with the "
           "query only.")


class State(TypedDict, total=False):
    question: str
    query: str
    passages: List[Chunk]
    top_score: float
    rewrites: int
    answer: str
    cited: List[int]
    feedback: Optional[str]
    attempts: int
    trace: List[str]
    refused: bool


def build_graph(student: Student, tau: float = TAU):
    r = get_retriever()

    def retrieve(s: State) -> State:
        q = s.get("query") or s["question"]
        passages = r.search(q, k=K)
        top = r.last_scores[0] if r.last_scores else 0.0
        return {"passages": passages, "top_score": top,
                "trace": s.get("trace", []) + [f"retrieve({q[:60]!r}) → top score {top:.2f}"]}

    def grade(s: State) -> str:
        if s["top_score"] >= tau:
            return "generate"
        return "rewrite" if s.get("rewrites", 0) == 0 else "refuse"

    def rewrite(s: State) -> State:
        q = student.chat([{"role": "system", "content": REWRITE}, {"role": "user", "content": s["question"]}],
                         max_tokens=40).split("\n")[0].strip(' "')
        return {"query": q, "rewrites": s.get("rewrites", 0) + 1, "trace": s["trace"] + [f"rewrite → {q!r}"]}

    def refuse(s: State) -> State:
        return {"answer": REFUSAL, "cited": [], "refused": True, "trace": s["trace"] + ["refuse: weak evidence"]}

    def generate(s: State) -> State:
        msgs = messages(s["question"], s["passages"])
        if s.get("feedback"):
            msgs.append({"role": "assistant", "content": s["answer"]})
            msgs.append({"role": "user", "content": s["feedback"]})
        a = student.chat(msgs)
        return {"answer": a, "cited": citations(a, len(s["passages"])), "attempts": s.get("attempts", 0) + 1,
                "trace": s["trace"] + [f"generate (attempt {s.get('attempts', 0) + 1})"]}

    def check(s: State) -> State:
        a, cited, ps = s["answer"], s["cited"], s["passages"]
        problems = []
        mixed = REFUSAL.lower() in a.lower() and len(a) > len(REFUSAL) + 5
        if mixed:
            problems.append("Give either an answer or the refusal sentence, not both.")
        elif not is_refusal(a):
            if not cited:
                problems.append("Cite the passage number after each claim, like [2].")
            support = " ".join(ps[i - 1].text for i in cited) if cited else ""
            missing = sorted(n for n in numbers(a) if n not in numbers(support) and n not in {str(i) for i in cited})
            if missing and cited:
                problems.append(f"These numbers are not in the passages you cited: {', '.join(missing)}. "
                                "Use only numbers that appear in the passages.")
        if problems and s["attempts"] < 2:
            return {"feedback": "Revise your answer. " + " ".join(problems),
                    "trace": s["trace"] + ["self-check failed: " + " ".join(problems)]}
        if mixed and cited:           # still both after the retry: keep the cited answer, drop the refusal line
            a = re.sub(r"\s*" + re.escape(REFUSAL) + r"\s*", " ", a).strip()
        elif mixed:
            a = REFUSAL
        return {"answer": a, "feedback": None, "refused": is_refusal(a),
                "trace": s["trace"] + ["self-check passed" if not problems else "self-check: kept after retry"]}

    def after_check(s: State) -> str:
        return "generate" if s.get("feedback") else END

    g = StateGraph(State)
    for name, fn in (("retrieve", retrieve), ("rewrite", rewrite), ("refuse", refuse), ("generate", generate),
                     ("check", check)):
        g.add_node(name, fn)
    g.set_entry_point("retrieve")
    g.add_conditional_edges("retrieve", grade, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("refuse", END)
    g.add_edge("generate", "check")
    g.add_conditional_edges("check", after_check, {"generate": "generate", END: END})
    return g.compile()


def ask(question: str, student: Student, graph=None) -> dict:
    graph = graph or build_graph(student)
    t = time.perf_counter()
    s = graph.invoke({"question": question, "trace": []})
    ps = s.get("passages", [])
    return dict(question=question, answer=s["answer"], refused=s.get("refused", False),
                sources=[dict(n=i, cite=ps[i - 1].cite, url=ps[i - 1].url, chunk_id=ps[i - 1].id)
                         for i in s.get("cited", [])],
                passages=[dict(cite=p.cite, chunk_id=p.id) for p in ps], top_score=s.get("top_score"),
                trace=s["trace"], seconds=time.perf_counter() - t)
