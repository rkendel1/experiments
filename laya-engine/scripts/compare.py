"""compare.py <oracle.jsonl> <candidate.jsonl> [cases.jsonl]: behavioural equivalence of recorded decisions."""
import json, sys
o = [json.loads(l) for l in open(sys.argv[1])]; c = [json.loads(l) for l in open(sys.argv[2])]
assert len(o) == len(c), (len(o), len(c))
flips = []; errs = []; tok = 0; n = 0; mp = ma = mc = ms = 0.0; exact = 0; dev = []; margins = []
for a, b in zip(o, c):
    if ("error" in a) != ("error" in b): errs.append((a["id"], a.get("error"), b.get("error"))); continue
    if "error" in a:
        if a["error"].split(":")[0].replace("ONNX ", "") != b["error"].split(":")[0].replace("ONNX ", ""): errs.append((a["id"], a["error"], b["error"]))
        elif not a["error"].startswith("execution") and a["error"] != b["error"]: errs.append((a["id"], a["error"], b["error"]))
        continue
    tok += a["input_tokens"] != b["input_tokens"]
    for x, y in zip(a["decisions"], b["decisions"], strict=True):
        n += 1
        assert (x["name"], x["kind"], x["value"]["type"], list(x["probabilities"])) == (y["name"], y["kind"], y["value"]["type"], list(y["probabilities"])), a["id"]
        d = max(abs(x["probabilities"][k] - y["probabilities"][k]) for k in x["probabilities"]); mp = max(mp, d); dev.append(d)
        ma = max(ma, abs(x["action_probability"] - y["action_probability"])); mc = max(mc, abs(x["confidence"] - y["confidence"]))
        if x["kind"] == "score":
            ms = max(ms, abs(x["value"]["value"] - y["value"]["value"])); p, q = x["probabilities"], y["probabilities"]
            same = max(p, key=p.get) == max(q, key=q.get)
        else: same = x["value"] == y["value"]
        if not same:
            s = sorted(x["probabilities"].values()); flips.append((a["id"], x["name"], x["value"]["value"], y["value"]["value"], round(s[-1] - s[-2], 4)))
dev.sort()
print(f"decisions {n}  outcome changes {len(flips)}  error mismatches {len(errs)}  token-count mismatches {tok}")
print(f"max |dp| {mp:.2e}  median {dev[n//2]:.2e}  p99 {dev[int(n*.99)]:.2e}  max |d action| {ma:.2e}  max |d confidence| {mc:.2e}  max |d score| {ms:.2e}")
for f in flips[:40]: print("  FLIP (id, question, oracle, candidate, oracle margin)", *f)
for e in errs: print("  ERR", *e)
sys.exit(bool(flips or errs or tok) )
