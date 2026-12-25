"""Turn the verified QA pairs into supervised fine-tuning examples (MLX chat format).

    python -m niyam.sft        # writes data/sft/{train,valid}.jsonl

Each example is what the model will see at inference time: the question with the top-5 passages from the real
retriever (hybrid + rerank), so the model learns to find the right passage among plausible distractors.
- Answerable: the gold passage is always among the 5 (inserted at a random position if retrieval missed it), and
  the target is the teacher's answer with a [n] citation of the gold passage after each sentence.
- Abstention: unanswerable questions, and 8 % of answerable ones with the gold passage removed, get the exact
  refusal sentence, so the model learns to refuse when the evidence is missing instead of inventing a rule.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .parse import load_chunks
from .prompts import REFUSAL, SYSTEM, user_message
from .retrieve import get_retriever

ROOT = Path(__file__).resolve().parent.parent
QA, SFT = ROOT / "data" / "qa", ROOT / "data" / "sft"
SEED, DROP_GOLD, K = 11, 0.08, 5


def cite_sentences(answer: str, n: int) -> str:
    """Append [n] to each sentence of a reference answer that does not cite yet."""
    answer = re.sub(r"^Under RBI'?s [^,]+,\s*", "", answer.strip())
    answer = answer[0].upper() + answer[1:] if answer else answer
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", answer)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        p = re.sub(r"[.!?]$", "", p)
        out.append(f"{p} [{n}].")
    return " ".join(out)


def build(log=print):
    rng = random.Random(SEED)
    chunks = {c.id: c for c in load_chunks()}
    r = get_retriever()
    rows = [json.loads(l) for l in (QA / "train.jsonl").read_text().splitlines()]
    examples = []
    for i, row in enumerate(rows, 1):
        q = row["question"]
        passages = r.search(q, k=K)
        if row["qtype"] == "unanswerable":
            target = REFUSAL
        else:
            gold = chunks[row["chunk_id"]]
            ids = [c.id for c in passages]
            if rng.random() < DROP_GOLD:
                passages = [c for c in passages if c.id != gold.id][:K - 1]
                target = REFUSAL
            else:
                if gold.id not in ids:
                    passages = passages[:K - 1]
                    passages.insert(rng.randrange(K), gold)
                pos = [c.id for c in passages].index(gold.id) + 1
                target = cite_sentences(row["answer"], pos)
        examples.append({"messages": [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": user_message(q, passages)},
                                      {"role": "assistant", "content": target}]})
        if i % 100 == 0:
            log(f"  {i}/{len(rows)}")
    rng.shuffle(examples)
    n_val = max(20, len(examples) // 12)
    SFT.mkdir(parents=True, exist_ok=True)
    for name, part in (("valid", examples[:n_val]), ("train", examples[n_val:])):
        with open(SFT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for e in part:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    refusals = sum(e["messages"][-1]["content"] == REFUSAL for e in examples)
    log(f"  {len(examples) - n_val} train / {n_val} valid examples, {refusals} refusal targets")


if __name__ == "__main__":
    build()
