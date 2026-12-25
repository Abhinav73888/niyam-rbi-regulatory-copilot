# Niyam: a fine-tuned, evaluated RAG copilot for RBI regulations

Ask a question about Reserve Bank of India **Master Directions** (KYC, cards, digital payments, CRR/SLR, NPAs,
fraud, outsourcing, ombudsman…) and get a short answer that **cites the exact paragraph** it comes from, or an
explicit refusal when the directions do not cover it.

Everything runs on a laptop (Apple M5, 17 GB) with open models and no paid API: data collection → structure-aware
parsing → hybrid retrieval with reranking → teacher-generated and verified training data → **LoRA fine-tuning of
Qwen3-1.7B with MLX** → 4-bit quantization → a **LangGraph agent** with corrective retrieval and a self-check →
an evaluation on **directions held out of training**.

**Live demo (runs in your browser, nothing to install):** [abhinav73888.github.io/niyam-rbi-regulatory-copilot](https://abhinav73888.github.io/niyam-rbi-regulatory-copilot/)
— the fine-tuned model runs on your GPU with transformers.js (WebGPU), and retrieval runs in the page.
Models on the Hugging Face Hub: [ONNX q4f16 (browser)](https://huggingface.co/Abhi2129/niyam-qwen3-1.7b-onnx) ·
[MLX 4-bit](https://huggingface.co/Abhi2129/niyam-qwen3-1.7b-mlx-4bit) · [LoRA adapter](https://huggingface.co/Abhi2129/niyam-qwen3-1.7b-lora)

## Evaluation

Test set: 174 questions, of which 154 are about **18 % of the directions that were never used for training** (so the
model must answer from unseen regulations) and 20 are out of scope (tax, GST, SEBI, insurance), which should be
refused. Every system gets the same retrieved passages.

| System | Correct | Faithful | Cites gold paragraph | Numbers exact | Refuses out-of-scope | False refusals | s / question |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B, no retrieval (closed book)¹ | 22.5 | – | 0.0 | 11.8 | 35.0 | 18.8 | 1.4 |
| Qwen3-1.7B + RAG | 79.9 | 83.0 | 85.7 | 86.2 | 85.0 | **0.6** | 2.7 |
| **Niyam: LoRA-fine-tuned + RAG** | **84.7** | **94.5** | 85.1 | **89.7** | **100.0** | 5.8 | 1.9 |
| Niyam, 4-bit MLX + RAG | 86.4 | 95.3 | 85.1 | 75.9 | 100.0 | 3.9 | **1.0** |
| Niyam + LangGraph agent | 84.7 | 94.5 | 85.1 | 89.7 | 100.0 | 5.8 | 3.5 |

Percentages. Correct and faithful are judged by Qwen3-8B (blind to the system); the other columns are exact checks.
"Faithful" is over non-refused answers. Latency is the median on an Apple M5 (17 GB). ¹ Closed book judged on 80 of
the 154 answerable questions.

**What the numbers say**

- **Fine-tuning mainly buys trustworthiness.** With the same retrieved passages, the fine-tuned model is far more
  faithful to them (94.5 % vs 83.0 %), refuses every out-of-scope question (vs 85 %), copies more numbers exactly, and
  is still more often correct overall (84.7 % vs 79.9 %), with answers about a third faster because they are shorter.
- **The cost is caution:** it refuses 5.8 % of answerable questions (base: 0.6 %), all with the right paragraph
  retrieved. That traces back to the 8 % of training examples whose gold passage was removed; lowering that share is
  the obvious next experiment.
- **Retrieval does the heavy lifting.** Without it the model gets 22.5 % right; with it, 80–85 %.
- **4-bit is nearly free except for numbers:** same judged quality at half the latency, but exact numbers drop to
  75.9 %, with real errors as well as formatting ("ten" for "10"). For a regulatory tool, the bf16 model is safer.
- **The agent changes nothing on this test set**, because retrieval is already strong (Hit@5 0.97): the
  weak-evidence gate never fired and the self-check never failed, so every answer equals the plain fine-tuned one.
  It is a safeguard for off-topic or badly phrased questions (it rewrote and refused the SEBI question in testing,
  and caught a model that answered and refused at once), not a source of accuracy here.

### Retrieval (154 answerable test questions, gold = the exact paragraph-chunk)

| Retriever | Hit@1 | Hit@5 | MRR@5 | ms / query |
|---|---|---|---|---|
| BM25 | 0.688 | 0.857 | 0.757 | 19 |
| Dense (bge-small-en-v1.5) | 0.584 | 0.812 | 0.677 | 86 |
| Hybrid (reciprocal-rank fusion) | 0.643 | 0.877 | 0.743 | 39 |
| **Hybrid + cross-encoder rerank (bge-reranker-base)** | **0.844** | **0.968** | **0.897** | 2,243 |

Reranking the top 40 fused candidates puts the exact gold paragraph first 84 % of the time (BM25 alone: 69 %).

## How it works

```
rbi.org.in ──► collect (70 Master Directions, polite + cached)
          ──► parse: numbered paragraphs keep their legal reference, e.g. "para 13(1)(d)"; footnotes and layout
              tables removed, data tables kept as rows → 7,986 paragraph-chunks (median ≈ 500 chars)
          ──► index: BM25 + bge-small dense vectors, fused by reciprocal rank, reranked by bge-reranker-base
          ──► dataset: Qwen3-8B (teacher) writes 2 questions per sampled chunk; test pairs are verified by a
              second LLM call, training pairs by a lexical check; out-of-scope questions kept only if the
              reranker finds nothing relevant (< 0.15)
          ──► SFT examples = question + the real top-5 passages (gold always included for answerable ones) →
              target: the answer with [n] citations, or the exact refusal (unanswerable, and 8 % with the gold
              passage removed)
          ──► LoRA (rank 16, all attention + MLP projections, prompt masked) on Qwen3-1.7B with MLX;
              best checkpoint by validation loss; fuse; 4-bit quantize
          ──► LangGraph agent: retrieve → grade (reranker score) → rewrite & retry or refuse → generate →
              self-check (citations present, every number in the answer exists in the cited passages, no
              claim-plus-refusal) → retry once with feedback
```

| Piece | Choice and why |
|---|---|
| Corpus | 70 current Master Directions (commercial banks, payments, consumer protection, financial inclusion, credit information), HTML not PDF, because the HTML keeps paragraph numbering |
| Chunking | By the document's own numbering, so a citation is a real paragraph reference a compliance officer can check |
| Retrieval | BM25 catches exact terms ("CRR", "para 4(11)"), dense catches paraphrases; the cross-encoder fixes the ranking |
| Training data | Generated from the corpus by a larger local model; test questions only from held-out directions |
| Fine-tuning | LoRA on a 1.7B model so it trains on a laptop and runs in a browser; the gain sought is behaviour (concise, cited, refuses when unsupported), not memorised facts |
| Agent | Corrective RAG with a cheap deterministic self-check rather than an LLM-as-critic, so it adds almost no latency |

### Training

336 training and 30 validation examples (91 with a refusal target), mean 1,069 tokens. LoRA rank 16, scale 20,
dropout 0.05 on all q/k/v/o and gate/up/down projections of all 28 layers (17.4 M trainable parameters, 1.0 %),
effective batch 8, cosine LR 1e-4, prompt tokens masked. Validation loss fell from 2.80 to **0.211 at iteration 300**
and then rose (0.268 at 400, 0.302 at 450) as the model began to overfit, so the iteration-300 checkpoint is used.
Training took about 65 minutes on the M5.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[app,dev]"
python -m niyam.collect index && python -m niyam.collect fetch     # ~2 min, cached in data/raw/
python -m niyam.parse                                             # → data/processed/chunks.jsonl
ollama pull qwen3:8b                                              # teacher and judge
python -m niyam.dataset generate --train 700 --test 160 && python -m niyam.dataset split
python -m niyam.sft
hf download Qwen/Qwen3-1.7B --local-dir models/qwen3-1.7b
python -m niyam.train lora && python -m niyam.train fuse && python -m niyam.train quantize
python -m niyam.evaluate retrieval
python -m niyam.evaluate run --systems closed-book rag-base rag-ft rag-ft-4bit agent-ft
python app.py                                                     # local Gradio app with the agent trace
python web/export_index.py && (cd web && npm install && node embed.mjs)   # browser search index
python web/build_browser_model.py <onnx-community model_fp16.onnx> models/niyam-1.7b-export models/niyam-tjs
pytest                                                            # offline tests (parser, citations, agent control flow)
```

## Limitations

- **Teacher noise.** Questions and reference answers come from an 8B local model; a few name the wrong direction or
  expand an acronym wrongly (e.g. "CI" as credit information company where RBI means credit institution). The judge
  is the same model family, which can favour answers phrased like its own.
- **Small, synthetic test set.** 154 answerable questions from 12 held-out directions; differences of a few points
  are within noise.
- **Not legal advice.** Directions change; answers link to the RBI page so they can be checked.

## Layout

```
niyam/   collect.py  parse.py  retrieve.py  dataset.py  sft.py  prompts.py  llm.py  train.py  agent.py  evaluate.py
configs/ lora.yaml               tests/ test_core.py            app.py (Gradio)
data/qa/ train/test questions    data/sft/ fine-tuning examples   results/ answers, verdicts, summaries
docs/    in-browser demo (GitHub Pages)   web/ export of the index and the browser model
```
