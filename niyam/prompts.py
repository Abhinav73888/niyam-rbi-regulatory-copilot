"""The one prompt format shared by training, inference and evaluation, plus citation helpers."""
from __future__ import annotations

import re
from typing import List

from .parse import Chunk, short_title

REFUSAL = "Not found in the provided RBI directions."

SYSTEM = (
    "You are Niyam, an assistant for Reserve Bank of India (RBI) Master Directions. Answer ONLY from the numbered "
    "passages. Cite the passage after every claim as [1], [2]. Copy numbers, limits, timelines and defined terms "
    "exactly. If the passages do not contain the answer, reply exactly: \"" + REFUSAL + "\" Keep the answer under "
    "100 words."
)


def format_passages(chunks: List[Chunk], max_chars: int = 1100) -> str:
    return "\n\n".join(f"[{i}] ({short_title(c.title)}, para {c.refs[0]})\n{c.text[:max_chars]}"
                       for i, c in enumerate(chunks, 1))


def user_message(question: str, chunks: List[Chunk]) -> str:
    return f"Passages:\n{format_passages(chunks)}\n\nQuestion: {question}"


def messages(question: str, chunks: List[Chunk]) -> list:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(question, chunks)}]


def citations(answer: str, n: int) -> List[int]:
    nums = []
    for g in re.findall(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]", answer):
        for part in re.split(r"\s*[,;]\s*", g):
            if re.search(r"[–-]", part):
                a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
                nums += range(a, b + 1)
            else:
                nums.append(int(part))
    return sorted({x for x in nums if 1 <= x <= n})


def is_refusal(answer: str) -> bool:
    a = answer.strip().lower()
    return a.startswith("not found in the provided") or a.startswith("i could not find")


NUM = re.compile(r"(?<![\w.(])(\d+(?:[.,]\d+)*)\s*(%|per cent|percent|days?|months?|years?|lakh|crore)?", re.I)


def numbers(text: str) -> set:
    """Numbers that carry meaning (amounts, limits, timelines); paragraph refs like 4(11) and years are skipped."""
    out = set()
    for m in NUM.finditer(text):
        v = m.group(1).replace(",", "")
        if re.fullmatch(r"(19|20)\d\d", v) and not m.group(2):
            continue
        if text[m.end():m.end() + 1] == "(":     # a paragraph reference such as 13(1)
            continue
        out.add(v.rstrip(".0") if "." in v else v)
    return out
