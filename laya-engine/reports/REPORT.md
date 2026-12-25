# How little software does Laya need?

**Answer: 1,100 lines of code and 843 MB of numbers.** A 585 KB native program, or a 225 KB WebAssembly module that imports nothing, makes the same decisions as the current 47.7 MB runtime. It needs no ONNX Runtime, tokenizer library, async runtime or package ecosystem. All 250 test decisions had the same outcome, and probabilities differed by at most 0.00001.

The rest is the model itself. Laya is a 421-million-parameter neural network (ModernBERT-large plus a decision head), not a set of rules, so it cannot become a small decision table. Its weights are now over 99.9% of what must be shipped.

Measured on 4 vCPUs (Intel Xeon, AVX-512), Linux x86-64, 25 December 2026. Production source: `rust-ml-runtime` at `ccb8146`, model bundle `receptron/laya-onnx` at `68f27df`.

## Comparison

"Current" is the production `ml-runtime` command and library. "Minimized" is production's own `laya.rs` over ONNX Runtime with the framework removed. Ranges are two runs; differences under about 20% are noise on this machine.

| Metric | Current | Minimized | WASM (in Node) | Native | Native, 8-bit |
|---|---|---|---|---|---|
| Same outcomes as current | reference | 250/250 | 250/250 | 250/250 | **246/250** |
| Program size | 47.7 MB (37.1 stripped) | 24.4 MB | 0.225 MB | 0.585 MB | 0.585 MB |
| Model files | 1,693 MB | 1,693 MB | 843 MB | 843 MB | 449 MB |
| Program, gzip -9 | 15.4 MB | 9.0 MB | 0.096 MB | 0.299 MB | 0.299 MB |
| Weights, gzip -1 | 1,056 MB | 1,056 MB | 780 MB | 780 MB | not measured |
| Cold start to first decision, files cached | 4.5–4.6 s | 2.7 s | 1.8 s | **0.20–0.23 s** | 0.16 s |
| Same, disk cache dropped | 5.2–5.4 s | 4.4 s | 2.1–2.2 s | 0.67–0.89 s | 0.43 s |
| Warm: 1 question, 40 tokens | 159–169 ms | 144 ms | 1.5 s | 163–171 ms | 142 ms |
| Warm: 3 questions | 480–594 ms | 429 ms | 6.8–7.8 s | 558–562 ms | 454 ms |
| Warm: 1 question, 512 tokens | 1.9–2.2 s | 2.2 s | 19–20 s | 1.5–1.7 s | 1.5 s |
| Throughput, 3-question requests | 5.3–6.7 /s | not measured | not measured | 5.0–5.1 /s | not measured |
| Peak private memory | 1,669 MB | 1,605 MB | 90 MB module; 136 MB whole Node process when streaming | **26 MB** | 28 MB |
| Peak resident memory | 1,694 MB | 1,631 MB | 136 MB streaming, 916 MB holding weights | 739 MB (shared, reclaimable) | 410 MB |
| Third-party crates linked | 223 | 90 | 0 | 0 | 0 |
| Runtime required | glibc, libstdc++, libgcc | same | any WebAssembly host with SIMD | glibc, or none (static build, 0.705 MB) | same |
| Clean build | 153 s | about 90 s | 4 s | 13 s | 13 s |
| Deployment | install program, install model, model directory | copy program and 5 files | module, host script, image | copy 2 files | copy 2 files |

Three things to read correctly:

- **Warm speed is a draw, not a win.** Both do the same arithmetic. Production runs several questions as one batch, so it has 5–30% more throughput there. The engine runs questions one at a time.
- **Part of the cold-start gap is policy.** Production hashes all 1.69 GB on every load. "Minimized" does not, and still takes 2.7 s, because ONNX Runtime reads and repacks the weights. The engine maps them.
- **WASM is about 9 times slower than native** here: one thread, 128-bit vectors.

## Baseline

A decision in production goes through: request → text rendering → tokenizer → ONNX graph → temperature calibration → typed answer. All of that logic is one 762-line file, `backends/onnx/src/laya.rs`. Around it sit a planner, model catalog, HTTP server and client, text generation, tool calling, and backends for other hardware. None of those affects a Laya decision's outcome.

No external service is needed to decide. The network is used only to install the model.

Two findings about production, independent of this experiment:

1. **`action_probability` is always exactly 1.0.** It was for all 250 decisions. The raw scores behind it differ by at least 450 in the 117 I inspected, far past what the output can express. Nothing should rely on that field.
2. **A question with only one option fails** with an internal ONNX `TopK` error, unless another question in the same batch has two or more. The engine keeps this as an explicit error.

## Dependencies

[dependencies.md](dependencies.md) classifies all 239 crates. In summary:

| Class | Crates | What |
|---|---|---|
| A. Essential | 0 | |
| B. Replaceable, exercised | 83 | ONNX Runtime binding (14), tokenizer and JSON (69) |
| C. Redundant | 0 | |
| D. Unused by a decision | 113 | HTTP server, HTTP client and TLS, tool-call schemas, streaming |
| F. Architectural baggage | 43 | command line, async, manifests, load-time hashing, 16 in-house crates |

Class E (build-only) overlaps these: procedural macros are marked in the full table.

Replacing class B was only reasonable because Laya uses a sliver of each library: one fixed graph out of all of ONNX, one tokenizer configuration out of many. The cost is that a new Laya architecture needs engine work, where ONNX Runtime would only need a new file. New weights for the same architecture need only repacking (and an updated hash in the packer).

## What is needed to run Laya

| Needed | Size |
|---|---|
| Tokenizer tables, configuration, calibration | 0.46 MB, inside the image |
| Weights | 843 MB |
| Text rendering, tokenizer, decision rules, matrix arithmetic | 1,100 lines |
| A host that supplies bytes | 56 lines native, about 20 in JavaScript or C |

**The largest saving was hidden in the data.** Every learned weight is stored in 32 bits but is exactly a 16-bit value. Halving the file loses nothing, and the packer refuses to write a 16-bit image if any weight would change.

The static build ran in an empty directory containing only itself and the image. A system-call trace shows no sockets.

## Compilation options

| Option | Result |
|---|---|
| Standalone WASM | Works in Node 22 and Chromium 159. No imports, no WASI. Weights are streamed, so memory stays at 90 MB |
| Native | Works. Byte-identical builds from two directories; byte-identical answers at 1, 2 and 4 threads |
| Embedded library | Works. The same small ABI, called from a C program |
| Specialized representation | This is what the image is: tables and weights laid out in execution order, for one fixed program. A rule table or state machine cannot represent this model |
| Rewriting everything in Rust | Not a factor: production already is Rust. The weight was C++ ONNX Runtime and framework crates |
| Trimmed custom ONNX Runtime build | Not tried. It might shrink "minimized" several-fold, but not its memory use or load time |
| ARM, macOS, Windows | Not tested. ARM should use the portable path; Windows needs a file-mapping host |

## Proof of behaviour

The unmodified production crates were the reference. Raw outputs are in [evidence/](evidence/).

| Test | Result |
|---|---|
| 126 requests, 250 decisions plus 10 error cases | Same outcomes and errors: native (AVX-512, AVX2, portable) and WASM |
| Largest probability difference | 0.0000079 native, 0.0000104 WASM |
| Tokenizer: 59,558 texts covering Unicode up to U+32000 | Identical token ids |
| JSON number and string rendering: 299,995 values | Identical text |
| Raw scores against ONNX Runtime, 117 questions | Within 0.0004 (options) and 0.005 (action, on values in the hundreds to thousands) |
| 200,000 corrupted requests, 6,000 corrupted image headers, 4 MB single-word inputs | Errors, no crashes |

The tests caught four real mistakes of mine on the way: exponent format, half-way rounding of long decimals, bytes the vocabulary lacks, and a crash on a corrupt image header.

**Limits of this evidence.** I wrote the corpus; it is not your production traffic. A decision within 0.00001 of a tie could still differ. Laya has no state between requests, so there were no state transitions to test.

### Smaller weights change decisions

| Image | Size | Outcomes changed | Largest probability change |
|---|---|---|---|
| 16-bit | 843 MB | 0 | 0.00001 |
| 8-bit | 449 MB | 4 of 250, all score questions within 0.013 of a tie | 0.05 |
| 4-bit | 240 MB | 29 of 250 | 0.36 |

For score questions "changed" means the most likely level moved. No choice or yes/no answer changed at 8 bits. 4-bit is not acceptable.

## Security and operations

- **Better:** no third-party code, no prebuilt C++ binary, no network code, reproducible builds. WASM is sandboxed by construction.
- **`unsafe` code** is confined to the matrix kernels, the thread partitioning in `model.rs`, and one file mapping. It has bounds assertions and tests, but no independent review.
- **A control you must keep:** the engine checks the image's structure, not its hash. Verify the SHA-256 at install. An image file must not be truncated while in use.
- **Not included:** request size and concurrency limits. A request may hold any number of questions, as in production's backend, so the host must cap them.

## Recommendation

- **Smallest viable:** the WASM module with the 16-bit image: 225 KB plus 843 MB.
- **Best overall:** the native engine with the 16-bit image.
- **Long term:** one engine and one image, native by default, and WASM where isolation or a browser matters more than speed.

**Worth doing now, in production, without adopting the engine:**

1. Ship 16-bit weights: saves about 843 MB per install with no loss. Not yet tried inside ONNX Runtime; confirm it there.
2. Hash the model at install and on `doctor`, not on every load.
3. Put the HTTP server, HTTP client and tool-call schemas behind Cargo features: up to 113 crates no decision uses.
4. Stop exposing `action_probability`, or document that it is constant.

**Before the engine could replace production:** replay real requests through both, add question batching if throughput matters, test on ARM, and have the `unsafe` code reviewed.

**Not worth it:** 4-bit weights and relaxed-SIMD WASM (about 1.2 times faster, but results then depend on the CPU). 8-bit is worth it only if you accept that near-ties can move.
