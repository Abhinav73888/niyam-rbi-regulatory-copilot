// Adds bge-small-en-v1.5 vectors (transformers.js, 8-bit, CLS pooling, normalised: the same settings the page uses
// for queries) to docs/data/chunks.json, stored as base64 Int8 (scaled by 127) to keep the file small.
//   cd web && npm install && node embed.mjs
import { pipeline } from "@huggingface/transformers";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const F = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "docs", "data", "chunks.json");
const d = JSON.parse(fs.readFileSync(F, "utf-8"));
const embed = await pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", { dtype: "q8" });
const dim = 384, n = d.chunks.length, all = new Int8Array(n * dim);
for (let i = 0; i < n; i += 32) {
  const batch = d.chunks.slice(i, i + 32).map((c) => c.embed_text);
  const t = (await embed(batch, { pooling: "cls", normalize: true })).tolist();
  t.forEach((v, j) => v.forEach((x, k) => { all[(i + j) * dim + k] = Math.max(-127, Math.min(127, Math.round(x * 127))); }));
  if (i % 640 === 0) console.log(`${i}/${n}`);
}
d.chunks.forEach((c) => delete c.embed_text);
d.vectors = { dim, scale: 127, int8_base64: Buffer.from(all.buffer).toString("base64") };
d.embedding_model = "Xenova/bge-small-en-v1.5";
fs.writeFileSync(F, JSON.stringify(d));
console.log(`done: ${n} vectors, file ${(fs.statSync(F).size / 1e6).toFixed(1)} MB`);
