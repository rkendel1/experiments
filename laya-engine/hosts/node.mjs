// node node.mjs <laya.wasm> <image> [ram|stream] < requests.jsonl      ram: image held by the host; stream: read from disk on demand
import { readFileSync, openSync, readSync } from "node:fs";
import { open } from "./laya.mjs";
const [wasm, image, mode = "ram"] = process.argv.slice(2);
const t0 = performance.now(); let read;
if (mode === "ram") { const b = readFileSync(image); read = (o, n) => b.subarray(o, o + n); }
else { const fd = openSync(image, "r"); const b = Buffer.alloc(64 << 20); read = (o, n) => { for (let g = 0; g < n;) g += readSync(fd, b, g, n - g, o + g); return b.subarray(0, n); }; }
const laya = await open(readFileSync(wasm), read); const t1 = performance.now(); const ms = [];
for (const line of readFileSync(0, "utf8").trimEnd().split("\n")) { const t = performance.now(); console.log(await laya.decide(line)); ms.push(performance.now() - t); }
console.error(JSON.stringify({ open_ms: +(t1 - t0).toFixed(1), first_ms: +ms[0].toFixed(1), median_ms: +ms.sort((a, b) => a - b)[ms.length >> 1].toFixed(1), wasm_memory_mb: laya.memoryBytes() / 1048576, rss_mb: +(process.memoryUsage().rss / 1048576).toFixed(0) }));
