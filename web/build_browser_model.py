"""Build the browser (transformers.js, WebGPU) version of the fine-tuned model.

    python web/build_browser_model.py <onnx-community Qwen3-1.7B model_fp16.onnx graph> models/niyam-1.7b models/niyam-tjs

Our own ONNX exports did not run in transformers.js (Optimum has no Qwen3 exporter, and the onnxruntime-genai graph
rejects transformers.js's empty KV cache), so this reuses the graph of onnx-community/Qwen3-1.7B-ONNX, which is the
same architecture and is known to work, and replaces every weight with ours:
  model.layers.i.attn.{q,k,v,o}_proj.MatMul.weight  ←  model.layers.i.self_attn.{q,k,v,o}_proj.weight (transposed)
  model.layers.i.mlp.{gate,up,down}_proj.MatMul.weight ← model.layers.i.mlp.*.weight (transposed)
  norms, q/k norms, embeddings (tied with the LM head) ← the same tensors; RoPE cos/sin tables are recomputed from rope_theta.
Then every MatMul is quantized to 4-bit blocks of 32 (MatMulNBits), activations stay fp16 ("q4f16").
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from safetensors.torch import load_file


def hf_name(onnx_name: str, n_layers: int) -> tuple[str, bool]:
    """Our tensor name for a graph initializer, and whether it must be transposed."""
    m = re.match(r"model\.layers\.(\d+)\.attn\.([qkvo])_proj\.MatMul\.weight", onnx_name)
    if m:
        return f"model.layers.{m[1]}.self_attn.{m[2]}_proj.weight", True
    m = re.match(r"model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.MatMul\.weight", onnx_name)
    if m:
        return f"model.layers.{m[1]}.mlp.{m[2]}_proj.weight", True
    m = re.match(r"model\.layers\.(\d+)\.attn\.([qk])_norm\.layernorm\.weight", onnx_name)
    if m:
        return f"model.layers.{m[1]}.self_attn.{m[2]}_norm.weight", False
    m = re.match(r"model\.layers\.(\d+)\.final_norm_layernorm\.weight", onnx_name)
    if m:
        return "model.norm.weight", False
    return onnx_name, False                         # embed_tokens, input/post-attention layernorms


def main(graph_path: str, weights_dir: str, out_dir: str):
    out = Path(out_dir)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    ours = {}
    for f in sorted(Path(weights_dir).glob("*.safetensors")):
        ours.update(load_file(str(f)))
    model = onnx.load(graph_path, load_external_data=False)
    n_layers = sum(1 for t in model.graph.initializer if t.name.endswith("input_layernorm.weight"))
    rope_theta = float(json.loads((Path(weights_dir) / "config.json").read_text()).get("rope_theta", 1e6))
    replaced, kept = 0, []
    for i, t in enumerate(model.graph.initializer):
        if t.name in ("cos_cache", "sin_cache"):
            # RoPE tables, fully determined by the config: angle = position × theta^(-2i/head_dim)
            max_pos, half = t.dims
            inv = 1.0 / (rope_theta ** (np.arange(0, 2 * half, 2, dtype=np.float64) / (2 * half)))
            ang = np.outer(np.arange(max_pos, dtype=np.float64), inv)
            arr = (np.cos(ang) if t.name == "cos_cache" else np.sin(ang)).astype(np.float16)
            model.graph.initializer[i].CopyFrom(numpy_helper.from_array(arr, t.name))
            kept.append(t.name + " (computed)")
            continue
        name, transpose = hf_name(t.name, n_layers)
        w = ours[name].to(torch.float16)
        if transpose:
            w = w.t()
        w = w.contiguous().numpy()
        assert list(w.shape) == list(t.dims), (t.name, w.shape, t.dims)
        model.graph.initializer[i].CopyFrom(numpy_helper.from_array(w, t.name))
        replaced += 1
    print(f"replaced {replaced} tensors; kept {kept}")
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    q = MatMulNBitsQuantizer(model, block_size=32, is_symmetric=True, accuracy_level=4)
    q.process()
    onnx.save(q.model.model, str(out / "onnx" / "model_q4f16.onnx"), save_as_external_data=True,
              all_tensors_to_one_file=True, location="model_q4f16.onnx_data", size_threshold=1024)
    print("wrote", out / "onnx" / "model_q4f16.onnx")


if __name__ == "__main__":
    main(*sys.argv[1:4])
