"""Deterministic corpus: representative decisions, boundaries, malformed requests, and tokenizer/number fuzz."""
import json, random, sys, os
R = random.Random(20261225); out = sys.argv[1]
def ch(n, i, *o): return {"name": n, "instructions": i, "kind": {"type": "choice", "options": [({"label": x} if isinstance(x, str) else {"label": x[0], "description": x[1]}) for x in o]}}
def sc(n, i, *l): return {"name": n, "instructions": i, "kind": {"type": "score", "levels": list(l)}}
def no(n, i, f=None, t=None):
    k = {"type": "noul"}
    if f is not None: k["false_description"] = f
    if t is not None: k["true_description"] = t
    return {"name": n, "instructions": i, "kind": k}
cases = []
def add(group, state, *d): cases.append({"id": f"{group}-{len(cases):04d}", "group": group, "request": {"state": state, "decisions": list(d)}})
DEPT = ch("department", "Which department should handle this?", ("billing", "refunds and invoices"), ("technical", "product failures"), ("sales", "upgrades and new purchases"), ("legal", "contracts and compliance"))
URG = sc("urgency", "How urgent is the request?", "routine", "should be handled this week", "urgent", "emergency")
REF = no("refund", "Does the customer request a refund?")
msgs = ["The customer asks for a refund.", "Please refund the duplicate invoice today.", "The app crashes whenever I open settings.", "How much is the enterprise plan for 200 seats?",
 "Our lawyer needs a signed DPA before Friday.", "Everything works great, thank you!", "I was charged twice in November and nobody answers. Fix this NOW.", "Production is down for all users in the EU region.",
 "Can you change the email address on my account?", "I do not want a refund, I just want the item to be replaced.", "Cancel my subscription and return the money for this month.", "The invoice PDF shows the wrong VAT number.",
 "Where can I find the API documentation?", "We would like to renew for three more years.", "Someone logged into my account from another country.", "The package arrived broken, but keep the money, no worries.",
 "Is there a discount for non-profits?", "Your terms of service changed; does this affect our contract?", "I forgot my password.", "The export has been stuck at 99% since yesterday evening."]
for m in msgs: add("support", {"message": m}, DEPT, URG, REF)
for m in msgs[:8]: add("text-state", m, REF)
CONT = ch("verdict", "Given the structured operational state, should the existing state be used as is? Choose CONTINUE only when the facts clearly support proceeding. Choose ESCALATE when information is missing, conflicting or ambiguous, or when a more capable reasoner is needed.", ("CONTINUE", "the existing state is sufficient; proceed"), ("ESCALATE", "a more capable reasoner must decide"))
for ev in ("valid", "stale", "unknown"):
    for cap, inp in (("deploy.release", {"version": 3, "approved": True}), ("invoice.pay", {"amount": 1200, "currency": "EUR", "duplicate": False}), ("file.delete", {"path": "/srv/data", "backup": False}), ("report.send", {})):
        add("chip", {"schema": "chip.reasoning.v1", "capability": cap, "inputs": inp, "evidence_state": ev}, CONT)
docs = ["Invoice INV-2041 from Northwind Ltd. Total due: EUR 1,482.50 by 14 March.", "LEASE AGREEMENT between Alpha Property and J. Doe, monthly rent $2,100.", "Purchase order 88-17: 40 x steel bracket, deliver to dock 4.", "Meeting notes: discussed roadmap; no decisions were made."]
for d in docs: add("documents", {"text": d, "pages": 1}, no("is_invoice", "Is this document an invoice?"), no("has_total", "Does the document state a total amount?", "no total is given", "a total amount is given"), ch("type", "What type of document is this?", "invoice", "lease", "purchase order", "notes", "resume", "certificate"), sc("quality", "How complete is the document?", 0, 1, 2, 3, 4, 5))
facts = ["temperature", "humidity", "door", "motion", "battery", "signal", "load", "queue"]
for i in range(24):
    s = {f: R.choice([R.randint(-20, 120), round(R.random() * 100, 3), R.random() < .5, None, "ok", "critical", ["a", 1]]) for f in R.sample(facts, R.randint(1, 8))}
    add("structured", s, ch("action", "What should the controller do next?", ("ignore", "all readings are normal"), ("log", "slightly unusual"), ("alert", "a person must look")), no("critical", "Is any reading critical?"), sc("risk", "How risky is the situation?", "none", "low", "medium", "high"))
# boundaries
for n in (2, 3, 5, 6, 10, 11, 20, 45, 60, 100): add("boundary-options", "The parcel for apartment 7 is at the depot.", ch("pick", "Which number is mentioned?", *[f"option {i}" for i in range(n)]))
add("boundary-options", "x", ch("pick", "Which?", *[f"o{i}" for i in range(101)])); add("boundary-options", "x", ch("pick", "Which?", *[f"o{i}" for i in range(130)]))
add("boundary-options", "x", sc("lv", "How many?", *list(range(12))))
add("boundary-single", "x", ch("only", "Pick", "a")); add("boundary-single", "x", sc("only", "Pick", "a")); add("boundary-single", {"a": 1}, ch("only", "Pick", "a"), no("b", "Is a one?"))
for n in (1, 50, 90, 200, 400, 480, 500, 2000, 20000): add("boundary-length", " ".join(R.choice(["alpha", "refund", "42", "the", "invoice", "never", "paid"]) for _ in range(n)), REF)
add("boundary-length", "state", no("long", "Is this long? " + "really " * 400, "f " * 100, "t " * 100)); add("boundary-length", "state", ch("long", "word " * 170, ("a", "b " * 60), ("c", "d " * 60), ("e", "f " * 60), ("g", "h " * 60)))
for s in ("", None, True, 0, -0.0, [], {}, [[]], 1e300, 18446744073709551615, "[MASK] [SEP] [CLS] <|endoftext|>", "\u0000\u0001", "Ünïcödé 退款请求 🎉 إرجاع", "e\u0301 cafe\u0301", "a" * 3000, " " * 100, "\n\n\t  x", {"b": 1, "a": {"z": [1.5, 1e-7, 1e21], "y": None}, "é": "\"q\"\\\n"}): add("boundary-state", s, REF, ch("c", "Is it empty?", "yes", "no"))
add("boundary-desc", "m", ch("c", "Pick", ("a", ""), ("b", None), ("c", {"k": [1, "x"]}), ("d", 5))); add("boundary-desc", "m", no("n", "Is it?", "", {"why": True})); add("boundary-desc", "[MASK]", ch("c", "What about [MASK]?", ("a", "[MASK]"), "b[MASK]")); add("boundary-desc", "m", ch("c", "Pick", " a", "a", "A"))
add("batch", {"message": msgs[6]}, *[no(f"q{i}", f"Does the message mention {w}?") for i, w in enumerate(["money", "a date", "anger", "a product", "a person", "support", "shipping", "a refund", "November", "two charges", "praise", "a question", "law", "security", "a deadline", "a plan"])])
# invalid
add("invalid", "x"); add("invalid", "x", no("", "q")); add("invalid", "x", no("n", "")); add("invalid", "x", ch("c", "q")); add("invalid", "x", sc("c", "q")); add("invalid", "x", ch("c", "q", "a", "a")); add("invalid", "x", ch("c", "q", "a", "")); add("invalid", "x", REF, ch("c", "q", "a", "a"))
with open(f"{out}/cases.jsonl", "w") as f:
    for c in cases: f.write(json.dumps(c, ensure_ascii=False) + "\n")
# tokenizer fuzz: the text the engine can see (scrubbed of [MASK]); one JSON string per line
frag = ["'s", "'re", "'ll", "'t ", " ", "  ", "   ", "\n", "\t", "\r\n", "\u00a0", "\u3000", "\u0085", "\u200b", "<|endoftext|>", "[SEP]", "[UNK]", "<|padding|>", "|||IP_ADDRESS|||", "[unused12]", "[unused", "|||", "e\u0301", "a\u0327\u0301", "\u0344", "\u1100\u1161\u11a8", "\uac00\u11a8", "\u212b", "\u0958", "½", "²", "Ⅳ", "٣", "ǅ", "ﬁ", "🎉", "👩‍🚀", "退款", "é", "ß", "İ", "\U0001d15e", "\u0f73", "{\"a\": [1, 2.5]}", "refund", "THE", "x" * 40, "0123", "$1,482.50", "=>", "...", "--", "_", "\\", "\u0000", "\u007f"]
lines = []
for i in range(30000):
    if i % 3: s = "".join(R.choice(frag) if R.random() < .7 else chr(R.choice([R.randint(32, 126), R.randint(0xa0, 0x24ff), R.randint(0x2e80, 0xd7ff), R.randint(0xe000, 0x1ffff)])) for _ in range(R.randint(1, 24)))
    else: s = "".join(R.choice("abcdefghijklmnopqrstuvwxyz    ''..,ETAOIN0123456789") for _ in range(R.randint(1, 120)))
    lines.append(s)
# every assigned-or-not scalar value, in context, alone and next to a combining mark
cps = [c for c in range(1, 0x110000) if not 0xd800 <= c < 0xe000]
for i in range(0, 0x32000, 16): lines.append("".join("a" + chr(c) + " " + chr(c) for c in cps[i:i + 16]))
for i in range(0, 0x30000, 24): lines.append("".join(chr(c) + "\u0301\u0327" for c in cps[i:i + 24]))
for i in range(0, 0x32000, 24): lines.append("".join("  " + chr(c) + "9" for c in cps[i:i + 24]))
for i in range(0xe0000, 0xe0200, 16): lines.append("".join("a" + chr(c) for c in range(i, i + 16)))
with open(f"{out}/tokens.jsonl", "w") as f:
    for s in lines: f.write(json.dumps(s.replace("[MASK]", " ")) + "\n")
import struct
with open(f"{out}/render.jsonl", "w") as f:
    for x in ["0", "-0", "-0.0", "1.0", "1e3", "1e15", "1e16", "1e17", "123456789012345680000", "1e-4", "1e-5", "1e-6", "0.00001234", "18446744073709551615", "18446744073709551616", "-9223372036854775808", "-9223372036854775809", "1e400", "5e-324", "1.7976931348623157e308", "01", "1.", ".5", "+1", "\"\\u00e9\\ud83c\\udf89\"", "\"\\ud83c\"", "\"\\u0000\\u001f\\u007f\\/\\b\\f\"", "{\"b\":1,\"a\":2,\"b\":3}", "[1,]", "nul", "[" * 127 + "]" * 127, "[" * 128 + "]" * 128, "  [ 1 , {\"a\" : null } ]  ", "1 2", ""]: f.write(x + "\n")
    for _ in range(100000):
        v = struct.unpack("d", struct.pack("Q", R.getrandbits(64)))[0]
        if v == v and abs(v) != float("inf"): f.write(repr(v) + "\n")
        f.write(repr(round(R.uniform(-1e4, 1e4), R.randint(0, 8))) + "\n"); f.write(f"{R.randint(0, 10**R.randint(1, 22))}.{R.getrandbits(R.randint(1, 80))}e{R.randint(-30, 30)}\n")
print(len(cases), "cases,", sum(len(c["request"]["decisions"]) for c in cases), "decisions,", len(lines), "token lines")
