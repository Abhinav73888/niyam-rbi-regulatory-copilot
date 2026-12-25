"""Fine-tune, fuse and quantize.

    python -m niyam.train lora        # LoRA on Qwen3-1.7B (MLX), iterations sized to ~3 epochs of data/sft
    python -m niyam.train fuse        # merge the adapter into the weights → models/niyam-1.7b (bf16)
    python -m niyam.train quantize    # 4-bit MLX weights → models/niyam-1.7b-4bit
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "configs" / "lora.yaml"


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def lora(epochs: float = 3.0):
    cfg = yaml.safe_load(CFG.read_text())
    n = sum(1 for _ in open(ROOT / cfg["data"] / "train.jsonl"))
    eff = cfg["batch_size"] * cfg.get("grad_accumulation_steps", 1)
    # mlx-lm counts an iteration per micro-batch
    iters = int(epochs * n / cfg["batch_size"])
    cfg["iters"] = iters
    cfg["lr_schedule"]["arguments"] = [cfg["learning_rate"], iters, 1.0e-6]
    out = ROOT / "configs" / "lora.run.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"{n} training examples, effective batch {eff}, {iters} iterations ({epochs} epochs)")
    run([sys.executable, "-m", "mlx_lm", "lora", "--config", str(out)])


def fuse():
    run([sys.executable, "-m", "mlx_lm", "fuse", "--model", "models/qwen3-1.7b", "--adapter-path", "models/adapters",
         "--save-path", "models/niyam-1.7b"])


def quantize():
    run([sys.executable, "-m", "mlx_lm", "convert", "--hf-path", "models/niyam-1.7b", "--mlx-path",
         "models/niyam-1.7b-4bit", "-q", "--q-bits", "4", "--q-group-size", "64"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["lora", "fuse", "quantize"])
    p.add_argument("--epochs", type=float, default=3.0)
    a = p.parse_args()
    lora(a.epochs) if a.step == "lora" else fuse() if a.step == "fuse" else quantize()
