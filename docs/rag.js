// Niyam in the browser: retrieval, prompt, citation parsing and the self-check, ported from the Python package.
// BM25 + dense (bge-small, int8 vectors) fused by reciprocal rank → cross-encoder rerank (ms-marco-MiniLM) → top 5.

const TOKEN = /[a-z0-9]+(?:\.[0-9]+)*/g;
const STOP = new Set("the a an of to in and or for with on by is are was were be this that it as at from which what how shall any such under its their be been has have may can not no".split(" "));
export const tokenize = (t) => (t.toLowerCase().match(TOKEN) || []).filter((w) => !STOP.has(w));

export class BM25 {
  constructor(docs, k1 = 1.5, b = 0.75) {
    this.k1 = k1; this.b = b; this.N = docs.length;
    this.tf = docs.map((d) => { const m = new Map(); for (const w of tokenize(d)) m.set(w, (m.get(w) || 0) + 1); return m; });
    this.len = this.tf.map((m) => [...m.values()].reduce((a, x) => a + x, 0));
    this.avg = this.len.reduce((a, x) => a + x, 0) / this.N;
    this.df = new Map();
    for (const m of this.tf) for (const w of m.keys()) this.df.set(w, (this.df.get(w) || 0) + 1);
  }
  scores(q) {
    const terms = [...new Set(tokenize(q))], out = new Float32Array(this.N);
    for (const w of terms) {
      const df = this.df.get(w); if (!df) continue;
      const idf = Math.log(1 + (this.N - df + 0.5) / (df + 0.5));
      for (let i = 0; i < this.N; i++) {
        const f = this.tf[i].get(w); if (!f) continue;
        out[i] += idf * (f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + this.b * this.len[i] / this.avg));
      }
    }
    return out;
  }
}

export function decodeVectors(v) {
  const bin = atob(v.int8_base64), arr = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i) << 24 >> 24;
  return arr;
}

const argsortDesc = (s) => Array.from(s.keys()).sort((a, b) => s[b] - s[a]);

/** Hybrid candidates: indices ranked by reciprocal-rank fusion of BM25 and dense. */
export function hybrid(index, qvec, query, pool = 30) {
  const { bm25, vecs, dim, n } = index;
  const lex = argsortDesc(bm25.scores(query)).slice(0, 100);
  const dense = new Float32Array(n);
  for (let i = 0; i < n; i++) { let s = 0; const o = i * dim; for (let k = 0; k < dim; k++) s += vecs[o + k] * qvec[k]; dense[i] = s; }
  const den = argsortDesc(dense).slice(0, 100);
  const rrf = new Map();
  [lex, den].forEach((list) => list.forEach((i, r) => rrf.set(i, (rrf.get(i) || 0) + 1 / (60 + r + 1))));
  return [...rrf.entries()].sort((a, b) => b[1] - a[1]).slice(0, pool).map(([i]) => i);
}

// ---- prompt (same wording as niyam/prompts.py)
export const REFUSAL = "Not found in the provided RBI directions.";
export const SYSTEM = "You are Niyam, an assistant for Reserve Bank of India (RBI) Master Directions. Answer ONLY from the numbered " +
  "passages. Cite the passage after every claim as [1], [2]. Copy numbers, limits, timelines and defined terms " +
  "exactly. If the passages do not contain the answer, reply exactly: \"" + REFUSAL + "\" Keep the answer under 100 words.";
export const userMessage = (q, chunks) =>
  "Passages:\n" + chunks.map((c, i) => `[${i + 1}] (${c.doc}, para ${c.ref})\n${c.text}`).join("\n\n") + `\n\nQuestion: ${q}`;

export function citations(answer, n) {
  const nums = [];
  for (const m of answer.matchAll(/\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g))
    for (const part of m[1].split(/\s*[,;]\s*/)) {
      if (/[–-]/.test(part)) { const [a, b] = part.split(/\s*[–-]\s*/).map(Number); for (let i = a; i <= b; i++) nums.push(i); }
      else nums.push(Number(part));
    }
  return [...new Set(nums)].filter((x) => x >= 1 && x <= n).sort((a, b) => a - b);
}
export const isRefusal = (a) => /^(not found in the provided|i could not find)/i.test(a.trim());

const NUM = /(?<![\w.(])(\d+(?:[.,]\d+)*)\s*(%|per cent|percent|days?|months?|years?|lakh|crore)?/gi;
export function numbers(text) {
  const out = new Set();
  for (const m of text.matchAll(NUM)) {
    let v = m[1].replace(/,/g, "");
    if (/^(19|20)\d\d$/.test(v) && !m[2]) continue;
    if (text[m.index + m[0].length] === "(") continue;
    if (v.includes(".")) v = v.replace(/\.?0+$/, "");
    out.add(v);
  }
  return out;
}

/** The self-check of niyam/agent.py: problems to send back to the model, or [] if the answer passes. */
export function selfCheck(answer, passages) {
  const problems = [], cited = citations(answer, passages.length);
  const mixed = answer.toLowerCase().includes(REFUSAL.toLowerCase()) && answer.length > REFUSAL.length + 5;
  if (mixed) problems.push("Give either an answer or the refusal sentence, not both.");
  else if (!isRefusal(answer)) {
    if (!cited.length) problems.push("Cite the passage number after each claim, like [2].");
    const support = numbers(cited.map((i) => passages[i - 1].text).join(" "));
    const missing = [...numbers(answer)].filter((x) => !support.has(x) && !cited.map(String).includes(x));
    if (missing.length && cited.length) problems.push(`These numbers are not in the passages you cited: ${missing.join(", ")}. Use only numbers that appear in the passages.`);
  }
  return { problems, cited, mixed };
}
