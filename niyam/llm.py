"""Model wrappers: the student (Qwen3-1.7B, base or LoRA-fine-tuned, via MLX) and the teacher/judge (Qwen3-8B via
Ollama)."""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
STUDENTS = {
    "base": (MODELS / "qwen3-1.7b", None),
    "ft": (MODELS / "qwen3-1.7b", MODELS / "adapters"),
    "ft-4bit": (MODELS / "niyam-1.7b-4bit", None),
}


@lru_cache(maxsize=2)
def _load(name: str):
    from mlx_lm import load
    path, adapter = STUDENTS[name]
    return load(str(path), adapter_path=str(adapter) if adapter else None)


class Student:
    def __init__(self, name: str = "ft", max_tokens: int = 220):
        self.name, self.max_tokens = name, max_tokens
        self.model, self.tok = _load(name)
        self.last = {}

    def chat(self, messages: list, max_tokens: Optional[int] = None) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
        t = time.perf_counter()
        out = generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens or self.max_tokens,
                       sampler=make_sampler(temp=0.0), verbose=False)
        dt = time.perf_counter() - t
        n = len(self.tok.encode(out))
        self.last = dict(seconds=dt, tokens=n, prompt_tokens=len(self.tok.encode(prompt)))
        return out.replace("<think>", "").replace("</think>", "").strip()


def teacher(temperature: float = 0.0, model: str = "qwen3:8b"):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=temperature, num_ctx=6144, reasoning=False)
