// The same module and host code in Chromium, streaming weights with HTTP range requests.
const { chromium } = require("playwright"); const http = require("http"), fs = require("fs");
const files = { "/laya.mjs": ["hosts/laya.mjs", "text/javascript"], "/laya.wasm": [process.argv[2], "application/wasm"], "/": [null, "text/html"] }; const img = "/home/user/models/laya-f16.img"; let ranges = 0;
const s = http.createServer((q, r) => { if (q.url === "/img") { const [a, b] = q.headers.range.slice(6).split("-").map(Number); ranges++; r.writeHead(206, { "content-length": b - a + 1 }); return fs.createReadStream(img, { start: a, end: b }).pipe(r); }
  const f = files[q.url]; if (!f) { r.writeHead(404); return r.end(); } r.writeHead(200, { "content-type": f[1] }); r.end(f[0] ? fs.readFileSync(f[0]) : "<!doctype html>"); }).listen(0, async () => {
  const b = await chromium.launch(); const p = await b.newPage(); await p.goto(`http://127.0.0.1:${s.address().port}/`);
  const out = await p.evaluate(async (req) => { const { open } = await import("/laya.mjs"); const t = performance.now();
    const l = await open(await (await fetch("/laya.wasm")).arrayBuffer(), async (o, n) => new Uint8Array(await (await fetch("/img", { headers: { range: `bytes=${o}-${o + n - 1}` } })).arrayBuffer()));
    const r = await l.decide(req); return [r, l.memoryBytes() / 1048576, performance.now() - t]; }, fs.readFileSync("/home/user/lab/out/requests.jsonl", "utf8").split("\n")[20]);
  console.log("BROWSER", await b.version(), out[0], `memory ${out[1]} MiB, ${out[2].toFixed(0)} ms incl. ${ranges} range requests`); console.log("ORACLE ", fs.readFileSync("/home/user/lab/out/cases.oracle", "utf8").split("\n")[20].slice(0, 330)); await b.close(); s.close(); });
