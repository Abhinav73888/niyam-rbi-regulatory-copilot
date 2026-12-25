"""Evaluation on the held-out test set (questions from directions never used in training).

    python -m niyam.evaluate retrieval
    python -m niyam.evaluate run --systems closed-book rag-base rag-ft rag-ft-4bit agent-ft
    python -m niyam.evaluate report

Every system answers the same questions with the same retrieved passages (cached), so differences come from the
model or the pipeline only. Metrics:
- correctness: a blind judge (Qwen3-8B) compares the answer with the reference answer and the gold passage:
  correct = 1, partly correct = 0.5, wrong = 0.
- faithfulness: the judge checks that every claim is supported by the passages the answer cites.
- citation accuracy: the answer cites the gold passage (exact, no judge).
- number exactness: every number in the reference answer appears in the answer (exact, no judge).
- abstention: refusal rate on unanswerable questions, and false-refusal rate on answerable ones.
- latency (median seconds per question) on this Mac (Apple M5, 17 GB).
Caveat, stated in the README: the reference answers and the judge come from the same teacher model family.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .llm import Student, teacher
from .parse import load_chunks
from .prompts import REFUSAL, citations, is_refusal, messages, numbers
from .retrieve import get_retriever

ROOT = Path(__file__).resolve().parent.parent
QA, RES = ROOT / "data" / "qa", ROOT / "results"
K = 5
CLOSED_BOOK_SYS = ("You are an assistant for Reserve Bank of India (RBI) Master Directions. Answer the question "
                   "from your knowledge in under 100 words. If you do not know, reply exactly: \"" + REFUSAL + "\"")


class Verdict(BaseModel):
    correctness: Literal["correct", "partly correct", "wrong"]
    faithful: bool = Field(description="Every claim in the answer is supported by the cited passages")


JUDGE_SYS = ("You grade answers from an assistant for RBI Master Directions. Compare the answer with the reference "
             "answer and the source passage. 'correct': states the key facts of the reference (wording may differ). "
             "'partly correct': some key facts right, some missing or vague. 'wrong': contradicts the source, misses "
             "the point, or refuses although the source answers it. 'faithful': every claim in the answer is "
             "supported by the passages it cites (judge only against those passages). /no_think")


def test_items():
    return [json.loads(l) for l in (QA / "test.jsonl").read_text().splitlines()]


def cached_passages(items):
    f = RES / "test_passages.json"
    if f.exists():
        return json.loads(f.read_text())
    r = get_retriever()
    out = {}
    for it in items:
        out[it["question"]] = [c.id for c in r.search(it["question"], k=K)]
    RES.mkdir(exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def retrieval(log=print):
    items = [it for it in test_items() if it["qtype"] != "unanswerable"]
    r = get_retriever()
    res = {}
    for mode in ("bm25", "dense", "hybrid", "hybrid+rerank"):
        hits1 = hits5 = mrr = doc5 = 0
        t = time.perf_counter()
        for it in items:
            got = r.search(it["question"], k=K, mode=mode)
            ids = [c.id for c in got]
            if it["chunk_id"] in ids:
                rank = ids.index(it["chunk_id"]) + 1
                hits5 += 1
                hits1 += rank == 1
                mrr += 1 / rank
            doc5 += any(c.doc_id == it["doc_id"] for c in got)
        n = len(items)
        res[mode] = dict(hit1=hits1 / n, hit5=hits5 / n, mrr5=mrr / n, doc_hit5=doc5 / n,
                         ms=1000 * (time.perf_counter() - t) / n, n=n)
        log(f"  {mode:<14} Hit@1 {hits1 / n:.3f}  Hit@5 {hits5 / n:.3f}  MRR@5 {mrr / n:.3f}  doc-Hit@5 {doc5 / n:.3f}"
            f"  {res[mode]['ms']:.0f} ms/q")
    RES.mkdir(exist_ok=True)
    (RES / "retrieval.json").write_text(json.dumps(res, indent=2))
    return res


def run_system(name: str, log=print):
    items = test_items()
    chunks = {c.id: c for c in load_chunks()}
    pas = cached_passages(items)
    out_f = RES / f"answers_{name}.jsonl"
    done = {json.loads(l)["question"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    student = graph = None
    if name in ("closed-book", "rag-base"):
        student = Student("base")
    elif name in ("rag-ft", "agent-ft"):
        student = Student("ft")
    elif name == "rag-ft-4bit":
        student = Student("ft-4bit")
    if name == "agent-ft":
        from .agent import ask, build_graph
        graph = build_graph(student)
    tch = teacher() if name == "rag-teacher" else None
    with open(out_f, "a", encoding="utf-8") as fh:
        for i, it in enumerate(items, 1):
            q = it["question"]
            if q in done:
                continue
            ps = [chunks[c] for c in pas[q]]
            t = time.perf_counter()
            if name == "closed-book":
                a = student.chat([{"role": "system", "content": CLOSED_BOOK_SYS}, {"role": "user", "content": q}])
                ps = []
            elif name == "agent-ft":
                res = ask(q, student, graph)
                a = res["answer"]
                ps = [chunks[p["chunk_id"]] for p in res["passages"]]
            elif tch is not None:
                a = tch.invoke(messages(q, ps)).content.strip()
            else:
                a = student.chat(messages(q, ps))
            dt = time.perf_counter() - t
            fh.write(json.dumps(dict(question=q, answer=a, passages=[p.id for p in ps], seconds=dt,
                                     tokens=(student.last.get("tokens") if student else None)),
                                ensure_ascii=False) + "\n")
            fh.flush()
            if i % 20 == 0:
                log(f"  {name}: {i}/{len(items)}")


def judge(name: str, log=print, reuse_from: str | None = None, limit: int | None = None):
    """reuse_from: copy the verdict of another system wherever the answer text is identical (same input to a
    temperature-0 judge gives the same verdict). limit: judge only the first N answerable questions."""
    items = {it["question"]: it for it in test_items()}
    reuse = {}
    if reuse_from and (RES / f"judged_{reuse_from}.jsonl").exists():
        src_ans = {json.loads(l)["question"]: json.loads(l)["answer"] for l in
                   (RES / f"answers_{reuse_from}.jsonl").read_text().splitlines()}
        for l in (RES / f"judged_{reuse_from}.jsonl").read_text().splitlines():
            v = json.loads(l)
            reuse[(v["question"], src_ans.get(v["question"], "").strip())] = v
    answerable_seen = 0
    chunks = {c.id: c for c in load_chunks()}
    ans_f, out_f = RES / f"answers_{name}.jsonl", RES / f"judged_{name}.jsonl"
    done = {json.loads(l)["question"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    j = teacher().with_structured_output(Verdict)
    with open(out_f, "a", encoding="utf-8") as fh:
        for row in map(json.loads, ans_f.read_text().splitlines()):
            q, a = row["question"], row["answer"]
            if q in done:
                continue
            it = items[q]
            if it["qtype"] != "unanswerable":
                answerable_seen += 1
                if limit and answerable_seen > limit:
                    continue
            if (q, a.strip()) in reuse:
                v = dict(reuse[(q, a.strip())]); v["seconds"] = row["seconds"]; v["reused_from"] = reuse_from
                fh.write(json.dumps(v, ensure_ascii=False) + "\n")
                continue
            ps = [chunks[c] for c in row["passages"]]
            cited = citations(a, len(ps))
            rec = dict(question=q, qtype=it["qtype"], refused=is_refusal(a), cited=cited, seconds=row["seconds"])
            if it["qtype"] == "unanswerable":
                rec.update(correct=1.0 if is_refusal(a) else 0.0, faithful=None)
            else:
                gold = chunks[it["chunk_id"]]
                gold_pos = [p.id for p in ps].index(gold.id) + 1 if gold.id in [p.id for p in ps] else None
                rec["cites_gold"] = bool(gold_pos and gold_pos in cited)
                ref_nums = numbers(it["answer"])
                rec["numbers_exact"] = (ref_nums <= numbers(a)) if ref_nums else None
                if is_refusal(a):
                    rec.update(correct=0.0, faithful=True)
                else:
                    cited_text = "\n\n".join(f"[{n}] {ps[n - 1].text}" for n in cited) or "(no passage cited)"
                    try:
                        v = j.invoke([("system", JUDGE_SYS), ("human",
                                      f"Question: {q}\n\nReference answer: {it['answer']}\n\nSource passage:\n"
                                      f"{gold.text}\n\nAnswer to grade:\n{a}\n\nPassages the answer cites:\n{cited_text}")])
                        rec.update(correct={"correct": 1.0, "partly correct": 0.5, "wrong": 0.0}[v.correctness],
                                   faithful=v.faithful if cited else False)
                    except Exception as e:
                        log(f"  ! judge failed: {type(e).__name__}")
                        continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def summarise(name: str) -> dict:
    rows = [json.loads(l) for l in (RES / f"judged_{name}.jsonl").read_text().splitlines()]
    ans = [r for r in rows if r["qtype"] != "unanswerable"]
    una = [r for r in rows if r["qtype"] == "unanswerable"]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None
    nums = [r["numbers_exact"] for r in ans if r.get("numbers_exact") is not None]
    return dict(
        n_answerable=len(ans), n_unanswerable=len(una),
        correctness=mean([r["correct"] for r in ans]),
        faithfulness=mean([1.0 if r["faithful"] else 0.0 for r in ans if not r["refused"]]),
        citation_accuracy=mean([1.0 if r.get("cites_gold") else 0.0 for r in ans]),
        numbers_exact=mean([1.0 if x else 0.0 for x in nums]),
        false_refusal=mean([1.0 if r["refused"] else 0.0 for r in ans]),
        abstention=mean([r["correct"] for r in una]),
        median_seconds=statistics.median(r["seconds"] for r in rows))


def report(systems, log=print):
    rows = {s: summarise(s) for s in systems if (RES / f"judged_{s}.jsonl").exists()}
    (RES / "summary.json").write_text(json.dumps(rows, indent=2))
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}"
    lines = ["| System | Correct | Faithful | Cites gold | Numbers exact | Refuses unanswerable | False refusals | s / q |",
             "|---|---|---|---|---|---|---|---|"]
    for s, m in rows.items():
        lines.append(f"| {s} | {pct(m['correctness'])} | {pct(m['faithfulness'])} | {pct(m['citation_accuracy'])} | "
                     f"{pct(m['numbers_exact'])} | {pct(m['abstention'])} | {pct(m['false_refusal'])} | "
                     f"{m['median_seconds']:.1f} |")
    md = "\n".join(lines)
    (RES / "summary.md").write_text(md + "\n")
    log(md)
    return rows


ALL = ["closed-book", "rag-base", "rag-ft", "rag-ft-4bit", "agent-ft", "rag-teacher"]


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrieval")
    r = sub.add_parser("run")
    r.add_argument("--systems", nargs="+", default=ALL[:-1])
    r.add_argument("--no-judge", action="store_true")
    sub.add_parser("report")
    a = p.parse_args(argv)
    if a.cmd == "retrieval":
        retrieval()
    elif a.cmd == "run":
        for s in a.systems:
            run_system(s)
        if not a.no_judge:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as ex:
                list(ex.map(judge, a.systems))
        report(a.systems)
    else:
        report(ALL)


if __name__ == "__main__":
    main()
