//! Ahead-of-time "compiler": the pinned ONNX bundle -> one Laya image (build-time only).
//!   pack <bundle dir> <out.laya> <f16|q8|q4>
//! It refuses any graph but the one the engine's fixed tensor program was derived from. f16 is
//! refused unless every weight is exactly representable, so an f16 image is lossless by construction.
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use unicode_normalization_alignments::char::{canonical_combining_class, compose, decompose_canonical};

const GRAPH_SHA: &str = "a874eb254b58b0fcb1e7ad56fbb188c29d64e08c9a46b689433e1f52c66dba1e";
const DATA_SHA: &str = "487746363a8da57bcadb4345352997d22a0fb90d70aa22c6856668d023242aba";
const TOK_SHA: &str = "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30";
const NR: usize = 32;

// --- just enough protobuf to read ONNX initializers and MatMul operands ---
struct Pb<'a>(&'a [u8]);
enum F<'a> { Var(u64), Len(&'a [u8]), Fix }
impl<'a> Pb<'a> {
    fn varint(&mut self) -> u64 {
        let (mut v, mut s) = (0u64, 0);
        loop { let b = self.0[0]; self.0 = &self.0[1..]; v |= ((b & 127) as u64) << s; if b < 128 { return v } s += 7; }
    }
}
impl<'a> Iterator for Pb<'a> {
    type Item = (u64, F<'a>);
    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() { return None }
        let key = self.varint();
        Some((key >> 3, match key & 7 {
            0 => F::Var(self.varint()),
            1 => { self.0 = &self.0[8..]; F::Fix }
            2 => { let n = self.varint() as usize; let (a, b) = self.0.split_at(n); self.0 = b; F::Len(a) }
            5 => { self.0 = &self.0[4..]; F::Fix }
            w => panic!("wire type {w}"),
        }))
    }
}
fn s(b: &[u8]) -> String { String::from_utf8(b.to_vec()).unwrap() }

struct Tensor { dims: Vec<usize>, v: Vec<f32> }

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits(); let sign = ((b >> 16) & 0x8000) as u16; let a = b & 0x7fff_ffff;
    if a >= 0x477f_f000 { return sign | 0x7c00 }
    if a < 0x3880_0000 {
        // subnormal: scale so the f16 ulp is 1.0, round to even
        return sign | (f32::from_bits(a) as f64 * 16777216.0).round_ties_even() as u16;
    }
    let r = (a - 0x3800_0000) + 0xfff + ((a >> 13) & 1);
    sign | (r >> 13) as u16
}
fn f16_to_f32(h: u16) -> f32 {
    f32::from_bits((((h & 0x7fff) as u32) << 13)) * f32::from_bits(0x7780_0000) * if h & 0x8000 != 0 { -1.0 } else { 1.0 }
}

#[derive(Clone, Copy, PartialEq)]
enum Q { F16, Q8, Q4 }
struct Out { b: Vec<u8>, exact: bool }
impl Out {
    fn u32(&mut self, v: u32) { self.b.extend(v.to_le_bytes()) }
    fn half(&mut self, v: f32) {
        let h = f32_to_f16(v);
        if f16_to_f32(h).to_bits() != v.to_bits() { self.exact = false }
        self.b.extend(h.to_le_bytes());
    }
    fn align(&mut self, n: usize) { while self.b.len() % n != 0 { self.b.push(0) } }
    /// `rows` groups of NR values: [scales f16 x rows][values]
    fn groups(&mut self, q: Q, rows: usize, get: impl Fn(usize, usize) -> f32) {
        match q {
            Q::F16 => for r in 0..rows { for c in 0..NR { self.half(get(r, c)) } },
            Q::Q8 | Q::Q4 => {
                let lim = if q == Q::Q8 { 127.0f32 } else { 7.0 };
                let scale: Vec<f32> = (0..rows).map(|r| {
                    let g: Vec<f32> = (0..NR).map(|c| get(r, c)).collect();
                    let m = g.iter().fold(0f32, |m, v| m.max(v.abs()));
                    if m == 0.0 { return 0.0 }
                    if q == Q::Q8 { return f16_to_f32(f32_to_f16(m / lim)).max(6e-8) }
                    // q4: least-squares search over a few clipping points
                    let mut best = (f32::MAX, 0.0);
                    for i in 0..24 {
                        let s = f16_to_f32(f32_to_f16(m * (1.0 - i as f32 * 0.02) / lim)).max(6e-8);
                        let e: f32 = g.iter().map(|v| { let d = v - (v / s).round().clamp(-lim, lim) * s; d * d }).sum();
                        if e < best.0 { best = (e, s) }
                    }
                    best.1
                }).collect();
                for v in &scale { self.b.extend(f32_to_f16(*v).to_le_bytes()) }
                let code = |r: usize, c: usize| if scale[r] == 0.0 { 0 } else { (get(r, c) / scale[r]).round().clamp(-lim, lim) as i32 };
                for r in 0..rows {
                    if q == Q::Q8 { for c in 0..NR { self.b.push(code(r, c) as i8 as u8) } }
                    // low nibble: column c, high nibble: column c+16
                    else { for c in 0..16 { self.b.push(((code(r, c) + 8) | ((code(r, c + 16) + 8) << 4)) as u8) } }
                }
            }
        }
    }
    fn vec(&mut self, t: &Tensor) { for v in &t.v { self.half(*v) } self.align(64) }
    fn mat(&mut self, q: Q, k: usize, o: usize, get: impl Fn(usize, usize) -> f32) {
        for p in 0..o.div_ceil(NR) { self.groups(q, k, |r, c| if p * NR + c < o { get(r, p * NR + c) } else { 0.0 }) }
        self.align(64);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[1];
    let q = match a[3].as_str() { "f16" => Q::F16, "q8" => Q::Q8, "q4" => Q::Q4, _ => panic!("f16|q8|q4") };
    let sha = |p: &str, want: &str| { let b = fs::read(format!("{dir}/{p}")).unwrap(); assert_eq!(format!("{:x}", Sha256::digest(&b)), want, "{p} is not the pinned file"); b };
    let graph = sha("laya.onnx", GRAPH_SHA);
    let data = sha("laya.onnx.data", DATA_SHA);
    let tokjson = sha("tokenizer/tokenizer.json", TOK_SHA);

    // initializers, and the constant right operands of MatMul in execution order
    let mut init: HashMap<String, Tensor> = HashMap::new();
    let mut muls: Vec<String> = vec![];
    let g = Pb(&graph).find_map(|(f, v)| if let (7, F::Len(b)) = (f, v) { Some(b) } else { None }).unwrap();
    for (f, v) in Pb(g) {
        let F::Len(b) = v else { continue };
        if f == 1 {
            let (mut op, mut inputs) = (String::new(), vec![]);
            for (f, v) in Pb(b) { if let F::Len(x) = v { if f == 1 { inputs.push(s(x)) } else if f == 4 { op = s(x) } } }
            if op == "MatMul" { muls.push(inputs[1].clone()) }
        } else if f == 5 {
            let (mut dims, mut ty, mut name, mut raw, mut ext) = (vec![], 0, String::new(), None, BTreeMap::new());
            for (f, v) in Pb(b) { match (f, v) {
                (1, F::Var(d)) => dims.push(d as usize),
                (1, F::Len(x)) => { let mut p = Pb(x); while !p.0.is_empty() { dims.push(p.varint() as usize) } }
                (2, F::Var(t)) => ty = t,
                (8, F::Len(x)) => name = s(x),
                (9, F::Len(x)) => raw = Some(x),
                (13, F::Len(x)) => { let (mut k, mut w) = (String::new(), String::new());
                    for (f, v) in Pb(x) { if let F::Len(y) = v { if f == 1 { k = s(y) } else { w = s(y) } } } ext.insert(k, w); }
                _ => {}
            } }
            if ty != 1 { continue }
            let n: usize = dims.iter().product();
            let bytes = match raw { Some(r) => r, None if !ext.is_empty() => {
                let o: usize = ext.get("offset").map_or(0, |o| o.parse().unwrap()); &data[o..o + n * 4] } None => continue };
            assert_eq!(bytes.len(), n * 4, "{name}");
            init.insert(name, Tensor { dims, v: bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() });
        }
    }
    let t = |n: &str| init.get(n).unwrap_or_else(|| panic!("no tensor {n}"));
    let mut w = muls.iter().filter_map(|m| init.get(m)).filter(|t| t.dims.len() == 2);
    let mut next = |k: usize, o: usize| { let t = w.next().unwrap(); assert_eq!(t.dims, [k, o]); t };

    let mut out = Out { b: vec![], exact: true };
    // ---- head: configuration and tokenizer tables ----
    let cfg: serde_json::Value = serde_json::from_slice(&fs::read(format!("{dir}/laya_config.json")).unwrap()).unwrap();
    let tj: serde_json::Value = serde_json::from_slice(&tokjson).unwrap();
    out.b.extend(b"LAYAIMG1"); out.u32(0); out.u32(q as u32); out.b.extend([0; 8 + 32]);
    out.b.extend((0..32).map(|i| u8::from_str_radix(&DATA_SHA[i * 2..i * 2 + 2], 16).unwrap()));
    out.u32(cfg["max_len"].as_u64().unwrap() as u32); out.u32(cfg["head_max_len"].as_u64().unwrap() as u32);
    for i in 0..3 { out.b.extend(cfg["temperature"][i].as_f64().unwrap().to_le_bytes()) }
    for (i, k) in ["choice", "score", "noul"].iter().enumerate() { for b in ["2", "3-5", "6-10", "11+"] {
        let v = cfg["temperature_by_options"].get(format!("{k}:{b}")).unwrap_or(&cfg["temperature"][i]);
        out.b.extend(v.as_f64().unwrap().to_le_bytes()) } }
    for id in [50281, 50282, 50283, 50284] { out.u32(id) }
    for n in ["expand_2", "expand_3"] { for v in &t(n).v { out.b.extend(v.to_le_bytes()) } } // RoPE frequencies: local, global
    let vocab: HashMap<String, u32> = serde_json::from_value(tj["model"]["vocab"].clone()).unwrap();
    // GPT-2 byte alphabet
    let mut extra = 256;
    for b in 0..256u32 {
        let c = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) { b } else { extra += 1; extra - 1 };
        let id = vocab.get(&char::from_u32(c).unwrap().to_string()).copied().unwrap_or(0xffff);
        out.b.extend((id as u16).to_le_bytes());
    }
    let mut merges: Vec<(u32, u16, u16)> = tj["model"]["merges"].as_array().unwrap().iter().enumerate().map(|(rank, m)| {
        let (x, y) = (m[0].as_str().unwrap(), m[1].as_str().unwrap());
        ((vocab[x] << 16) | vocab[y], rank as u16, vocab[&format!("{x}{y}")] as u16)
    }).collect();
    merges.sort();
    assert!(merges.len() < 65536 && merges.windows(2).all(|w| w[0].0 != w[1].0));
    // character classes, taken from the regex engine production uses (onig), not from a Unicode table of our own
    let cls = |re: &str| { let r = onig::Regex::new(re).unwrap(); move |c: char| r.is_match(c.encode_utf8(&mut [0; 4])) };
    let (l, n, sp) = (cls(r"\A\p{L}\z"), cls(r"\A\p{N}\z"), cls(r"\A\s\z"));
    let (mut classes, mut ccc, mut dec, mut comp, mut pool) = (vec![], vec![], vec![], vec![], vec![]);
    let mut last = 9;
    for cp in 0..0x110000u32 {
        let c = char::from_u32(cp);
        let k = c.map_or(0, |c| if l(c) { 1 } else if n(c) { 2 } else if sp(c) { 3 } else { 0 });
        if k != last { classes.push(cp << 2 | k); last = k }
        let Some(c) = c else { continue };
        let cc = canonical_combining_class(c); if cc != 0 { ccc.push(cp << 8 | cc as u32) }
        if (0xAC00..0xD7A4).contains(&cp) { continue } // Hangul is algorithmic
        let mut d = vec![]; decompose_canonical(c, |x| d.push(x as u32));
        if d != [cp] { dec.push(cp); dec.push((pool.len() as u32) << 8 | d.len() as u32); pool.extend(&d) }
    }
    // Primary composites: x composes from (first, second) if some canonical pair maps to it.
    let firsts: std::collections::BTreeSet<u32> = dec.chunks(2).flat_map(|d| {
        let ds = &pool[(d[1] >> 8) as usize..][..(d[1] & 255) as usize];
        let mut acc = ds[0]; let mut v = vec![acc];
        for x in &ds[1..] { if let Some(c) = compose(char::from_u32(acc).unwrap(), char::from_u32(*x).unwrap()) { acc = c as u32; v.push(acc) } }
        v }).collect();
    let seconds: std::collections::BTreeSet<u32> = pool.iter().copied().collect();
    for &x in &firsts { for &y in &seconds {
        if (0x1100..0x1200).contains(&x) && (0x1100..0x1200).contains(&y) { continue }
        if let Some(c) = compose(char::from_u32(x).unwrap(), char::from_u32(y).unwrap()) { comp.extend([x, y, c as u32]) } } }
    let added = tj["added_tokens"].as_array().unwrap();
    let mut ab = vec![];
    for t in added {
        let c = t["content"].as_str().unwrap().as_bytes();
        assert!(t["single_word"] == false && t["rstrip"] == false && (t["lstrip"] == false || t["content"] == "[MASK]"));
        ab.extend((t["id"].as_u64().unwrap() as u16).to_le_bytes()); ab.push(t["normalized"].as_bool().unwrap() as u8); ab.push(c.len() as u8); ab.extend(c);
    }
    for n in [merges.len(), classes.len(), ccc.len(), dec.len(), pool.len(), comp.len(), added.len(), ab.len()] { out.u32(n as u32) }
    for m in &merges { out.u32(m.0) }
    for m in &merges { out.b.extend(m.1.to_le_bytes()) }
    for m in &merges { out.b.extend(m.2.to_le_bytes()) }
    for v in classes.iter().chain(&ccc).chain(&dec).chain(&pool).chain(&comp) { out.u32(*v) }
    out.b.extend(&ab); out.align(64);
    out.vec(t("m.encoder.embeddings.norm.weight"));
    out.align(4096);
    let head = out.b.len();
    out.b[8..12].copy_from_slice(&(head as u32).to_le_bytes());
    // ---- weights, in execution order ----
    let e = t("m.encoder.embeddings.tok_embeddings.weight"); assert_eq!(e.dims, [50368, 1024]);
    for r in 0..50368 { out.groups(q, 32, |g, c| e.v[r * 1024 + g * NR + c]) }
    out.align(4096);
    for l in 0..28 {
        if l > 0 { out.vec(t(&format!("m.encoder.layers.{l}.attn_norm.weight"))) }
        out.vec(t(&format!("m.encoder.layers.{l}.mlp_norm.weight")));
        for (k, o) in [(1024, 3072), (1024, 1024), (1024, 5248), (2624, 1024)] { let w = next(k, o); out.mat(q, k, o, |r, c| w.v[r * o + c]) }
        out.align(4096);
    }
    out.vec(t("m.encoder.final_norm.weight")); out.vec(t("m.type_emb.weight"));
    let gemm = |out: &mut Out, n: &str, k: usize, o: usize| { let w = t(n); assert_eq!(w.dims, [o, k]); out.mat(q, k, o, |r, c| w.v[c * k + r]) }; // transB=1
    for l in 0..2 {
        let p = format!("m.head.layers.{l}.");
        for n in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "self_attn.in_proj_bias", "self_attn.out_proj.bias", "linear1.bias", "linear2.bias"] { out.vec(t(&(p.clone() + n))) }
        let w = next(1024, 3072); out.mat(q, 1024, 3072, |r, c| w.v[r * 3072 + c]);
        gemm(&mut out, &(p.clone() + "self_attn.out_proj.weight"), 1024, 1024);
        for (k, o) in [(1024, 4096), (4096, 1024)] { let w = next(k, o); out.mat(q, k, o, |r, c| w.v[r * o + c]) }
        out.align(4096);
    }
    for n in ["m.scorer.0.weight", "m.scorer.0.bias", "m.scorer.1.bias", "m.scorer.3.bias", "m.act_head.0.bias", "m.act_head.2.bias"] { out.vec(t(n)) }
    // the last, tiny matrices stay f16 in every image
    let w = next(1024, 1024); out.mat(Q::F16, 1024, 1024, |r, c| w.v[r * 1024 + c]);
    let w = next(1024, 1); out.mat(Q::F16, 1024, 1, |r, _| w.v[r]);
    for (n, k, o) in [("m.act_head.0.weight", 1028, 256), ("m.act_head.2.weight", 256, 2)] { let w = t(n); out.mat(Q::F16, k, o, |r, c| w.v[c * k + r]) }
    out.align(4096);
    assert!(next_done(w_rest(&muls, &init)), "unconsumed matrices");
    assert!(out.exact, "a weight stored as f16 is not exactly representable");
    let total = out.b.len() as u64; out.b[16..24].copy_from_slice(&total.to_le_bytes());
    let digest = Sha256::digest(&out.b[56..]); out.b[24..56].copy_from_slice(&digest);
    fs::write(&a[2], &out.b).unwrap();
    println!("{} bytes, head {} bytes, merges {}, classes {}, ccc {}, decompositions {}, compositions {}, lossless {}", total, head, merges.len(), classes.len(), ccc.len(), dec.len() / 2, comp.len() / 3, q == Q::F16);
}
fn w_rest(m: &[String], i: &HashMap<String, Tensor>) -> usize { m.iter().filter_map(|m| i.get(m)).filter(|t| t.dims.len() == 2).count() }
fn next_done(n: usize) -> bool { n == 28 * 4 + 2 * 3 + 2 }
