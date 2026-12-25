# laya-engine (experiment)

Laya as a self-contained decision engine: 1,100 lines of Rust, no dependencies, one source for native and WebAssembly. It is separate from production. Results: [reports/REPORT.md](reports/REPORT.md).

| Path | What |
|---|---|
| `engine/` | the engine, the `laya` command and the C/WebAssembly ABI |
| `hosts/` | hosts for Node, browsers and C |
| `minimized/` | production's `laya.rs` over ONNX Runtime without the framework |
| `tools/` | build and test only: `pack` (ONNX bundle to image) and `oracle` (unmodified production crates) |
| `corpus/`, `scripts/`, `reports/` | test corpus, differentials, benchmarks, recorded results |

Paths are fixed to the experiment machine: sources in `/home/user/rkendel1/rust-ml-runtime` (commit `ccb8146`), the pinned bundle in `/home/user/models/laya`, outputs in `/home/user/lab`.

Compile the model once, then run it:

```bash
cargo run --release --manifest-path tools/Cargo.toml --bin pack -- /home/user/models/laya laya-f16.img f16
```
```bash
cargo build --release --manifest-path engine/Cargo.toml
```
```bash
echo '{"state":"The customer asks for a refund.","decisions":[{"name":"refund","instructions":"Does the customer request a refund?","kind":{"type":"noul"}}]}' | engine/target/release/laya laya-f16.img
```

WebAssembly:

```bash
RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-zstack-size=1048576" cargo build --release --lib --target wasm32-unknown-unknown --manifest-path engine/Cargo.toml
```

Robustness tests (`panic` must unwind under test):

```bash
LAYA_IMAGE=/home/user/models/laya-f16.img cargo --config 'profile.release.panic="unwind"' test --release --manifest-path engine/Cargo.toml
```
