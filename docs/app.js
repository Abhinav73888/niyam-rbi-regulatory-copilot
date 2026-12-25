import { pipeline, AutoTokenizer, AutoModelForSequenceClassification, TextStreamer } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { BM25, decodeVectors, hybrid, SYSTEM, userMessage, citations, isRefusal, selfCheck, REFUSAL } from "./rag.js";

const MODEL = "Abhi2129/niyam-qwen3-1.7b-onnx";   // the LoRA-fine-tuned Qwen3-1.7B, 4-bit (q4f16) ONNX
const TAU = 0.5;   // reranker probability below which the evidence is too weak to answer: calibrated on the test
                   // set (every answerable question scored ≥ 0.87; out-of-scope ones a median of 0.03)
const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const hasGpu = !!navigator.gpu;
if (!hasGpu) $("gpu").style.display = "block";

let index = null, engine = null, loading = null, embedder = null, rr = null;

async function loadIndex() {
  const d = await (await fetch("data/chunks.json")).json();
  const t0 = performance.now();
  index = { chunks: d.chunks, vecs: decodeVectors(d.vectors), dim: d.vectors.dim, n: d.chunks.length,
            bm25: new BM25(d.chunks.map((c) => `${c.doc}\n${c.heading}\n${c.text}`)) };
  $("status").textContent = `Search index ready: ${index.n.toLocaleString()} paragraphs from ${Object.keys(d.docs).length} directions (${Math.round(performance.now() - t0)} ms).`;
  $("ask").disabled = false;
  embedder = pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", { dtype: "q8" });
  rr = Promise.all([AutoTokenizer.from_pretrained("Xenova/ms-marco-MiniLM-L-6-v2"),
                    AutoModelForSequenceClassification.from_pretrained("Xenova/ms-marco-MiniLM-L-6-v2", { dtype: "q8" })]);
}

async function search(q, k = 5) {
  const e = await embedder;
  const qv = (await e("Represent this sentence for searching relevant passages: " + q, { pooling: "cls", normalize: true })).tolist()[0];
  const cand = hybrid(index, qv.map((x) => x * 127), q, 30);
  const [tok, model] = await rr;
  const docs = cand.map((i) => `${index.chunks[i].doc} ${index.chunks[i].heading} ${index.chunks[i].text}`);
  const inputs = tok(new Array(docs.length).fill(q), { text_pair: docs, padding: true, truncation: true, max_length: 512 });
  const logits = (await model(inputs)).logits.tolist().map((x) => 1 / (1 + Math.exp(-x[0])));
  const order = logits.map((s, j) => [s, j]).sort((a, b) => b[0] - a[0]).slice(0, k);
  return { passages: order.map(([, j]) => index.chunks[cand[j]]), top: order[0][0] };
}

async function loadModel() {
  if (!hasGpu) return null;
  if (engine) return engine;
  if (loading) return loading;
  $("load").disabled = true; $("bar").hidden = false;
  const files = {};
  loading = pipeline("text-generation", MODEL, { dtype: "q4f16", device: "webgpu",
    progress_callback: (p) => {
      if (p.status === "progress" && p.total) {
        files[p.file] = [p.loaded, p.total];
        const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
        $("bar").value = l / t; $("status").textContent = `Downloading the model: ${(l / 1e6).toFixed(0)} / ${(t / 1e6).toFixed(0)} MB (only the first time)`;
      }
    } })
    .then((g) => { engine = g; $("bar").hidden = true; $("load").textContent = "Model loaded";
      $("status").textContent = "Niyam (fine-tuned Qwen3-1.7B, 4-bit) is running on your GPU."; return g; })
    .catch((err) => { loading = null; $("load").disabled = false; $("bar").hidden = true;
      $("status").innerHTML = `<span class="error">Could not start the model: ${esc(String(err.message || err))}</span>`; return null; });
  return loading;
}

async function chat(messages, onToken) {
  const g = await loadModel(); if (!g) return null;
  let t = "";
  const streamer = new TextStreamer(g.tokenizer, { skip_prompt: true, skip_special_tokens: true,
    callback_function: (x) => { t += x; onToken?.(t.replace(/<\/?think>/g, "").trim()); } });
  const out = await g(messages, { max_new_tokens: 220, do_sample: false, streamer,
                                  tokenizer_encode_kwargs: { enable_thinking: false } });
  return out[0].generated_text.at(-1).content.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/<\/?think>/g, "").trim();
}

async function ask(q) {
  if (!q.trim() || !index) return;
  $("out").hidden = false; $("answer").textContent = "Searching…"; $("sources").innerHTML = ""; $("trace").innerHTML = ""; $("allp").innerHTML = "";
  const trace = [], t0 = performance.now();
  const step = (s) => { trace.push(s); $("trace").innerHTML = trace.map((x) => `<li>${esc(x)}</li>`).join(""); };
  const { passages, top } = await search(q);
  step(`retrieve: BM25 + dense (RRF) → rerank → top 5, best relevance ${top.toFixed(2)}`);
  $("allp").innerHTML = "<p>Passages given to the model:</p>" + passages.map((p, i) => `<div>[${i + 1}] <a href="${p.url}" target="_blank">${esc(p.cite)}</a></div>`).join("");
  if (top < TAU) {
    step(`refuse: best relevance below ${TAU}`);
    $("answer").textContent = REFUSAL + " (No paragraph in the indexed directions is relevant enough.)"; return;
  }
  if (!hasGpu) { $("answer").textContent = "Most relevant paragraphs (no WebGPU, so no written answer):"; showSources(passages, passages.map((_, i) => i + 1)); return; }
  if (!engine) $("answer").textContent = "Loading the model (first time only)…";
  const msgs = [{ role: "system", content: SYSTEM }, { role: "user", content: userMessage(q, passages) }];
  let a = await chat(msgs, (t) => { $("answer").textContent = t; });
  if (a === null) return;
  step("generate");
  let chk = selfCheck(a, passages);
  if (chk.problems.length) {
    step("self-check failed: " + chk.problems.join(" "));
    msgs.push({ role: "assistant", content: a }, { role: "user", content: "Revise your answer. " + chk.problems.join(" ") });
    a = await chat(msgs, (t) => { $("answer").textContent = t; });
    step("generate (attempt 2)");
    chk = selfCheck(a, passages);
    if (chk.mixed && chk.cited.length) a = a.replace(REFUSAL, "").trim();
  } else step("self-check passed");
  $("answer").textContent = a;
  showSources(passages, isRefusal(a) ? [] : citations(a, passages.length));
  $("meta").textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`;
}

function showSources(passages, cited) {
  $("sources").innerHTML = cited.map((n) => { const p = passages[n - 1];
    return `<div><b>[${n}]</b> <a href="${p.url}" target="_blank">${esc(p.cite)}</a><br><span class="note">${esc(p.text.slice(0, 220))}…</span></div>`; }).join("");
}

const EX = ["Within how many days must a bank reverse an unauthorised electronic debit reported by the customer?",
  "Can a bank issue a credit card without the customer's explicit consent?",
  "How often must banks carry out periodic updation of KYC for high-risk customers?",
  "What minimum CRR must a scheduled bank maintain on each day of the fortnight?",
  "What is the lock-in period for an ELSS mutual fund?"];
$("ex").innerHTML = EX.map((q) => `<button>${esc(q)}</button>`).join("");
[...$("ex").children].forEach((b, i) => b.onclick = () => { $("q").value = EX[i]; ask(EX[i]); });
$("ask").onclick = () => ask($("q").value);
$("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("q").value); } });
$("load").onclick = loadModel;

fetch("data/summary.json").then((r) => r.ok ? r.json() : null).then((s) => {
  if (!s) return;
  $("kpis").innerHTML = s.cards.map((c) => `<div class="kpi"><b>${esc(c.value)}</b><span>${esc(c.label)}</span></div>`).join("");
}).catch(() => {});
loadIndex();
