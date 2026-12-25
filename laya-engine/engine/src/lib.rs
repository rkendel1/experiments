//! Laya as a decision engine: JSON request in, JSON decisions out. No dependencies, no I/O, no clock, no threads
//! unless asked. The host supplies the bytes of the compiled image; see `Engine` and, for C and WebAssembly hosts, `abi`.
pub mod json;
pub mod kernel;
pub mod model;
pub mod tokenizer;
pub mod abi;

use json::{fmt_f64, quote, Value};
use kernel::{Isa, Quant};
use model::*;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use tokenizer::Tokenizer;

/// The image head: configuration and tokenizer. Weights are read separately, by range.
pub struct Engine {
    max_len: usize, head_max_len: usize, temperature: [[f64; 4]; 3], special: [u32; 4],
    freq: [Vec<f32>; 2], pub tokenizer: Tokenizer, embed_norm: Vec<u8>, quant: Quant,
    pub head_len: usize, pub total_len: usize, segments: Vec<Range<usize>>,
    pub isa: Isa, pub threads: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind { Choice(Vec<(String, Option<Value>)>), Score(Vec<Value>), Noul(Option<Value>, Option<Value>) }
#[derive(Debug, Clone, PartialEq)]
pub struct Question { pub name: String, pub instructions: String, pub kind: Kind }
#[derive(Debug, Clone, PartialEq)]
pub struct Request { pub state: Value, pub decisions: Vec<Question> }
#[derive(Debug, Clone, PartialEq)]
pub enum Answer { Choice(String), Score(f64), Noul(bool) }
#[derive(Debug, Clone, PartialEq)]
pub struct Decision { pub name: String, pub kind: &'static str, pub value: Answer, pub probabilities: BTreeMap<String, f64>, pub confidence: f64, pub action_probability: f64 }

struct Prepared { ids: Vec<u32>, markers: Vec<usize>, qtype: usize }
/// Anything that can produce a range of the image.
pub trait Weights { fn with<R>(&mut self, range: Range<usize>, f: impl FnOnce(&[u8]) -> R) -> R; }
impl Weights for &[u8] { fn with<R>(&mut self, range: Range<usize>, f: impl FnOnce(&[u8]) -> R) -> R { f(&self[range]) } }

fn input(m: impl std::fmt::Display) -> String { format!("invalid input: {m}") }

struct Read<'a>(&'a [u8]);
impl<'a> Read<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> { if n > self.0.len() { return Err("truncated image".into()) } let (a, b) = self.0.split_at(n); self.0 = b; Ok(a) }
    fn many<const N: usize, T>(&mut self, n: usize, f: fn([u8; N]) -> T) -> Result<Vec<T>, String> { Ok(self.take(n.checked_mul(N).ok_or("bad image")?)?.chunks_exact(N).map(|c| f(c.try_into().unwrap())).collect()) }
    fn u32(&mut self) -> Result<usize, String> { Ok(self.many(1, u32::from_le_bytes)?[0] as usize) }
}

impl Engine {
    /// `head` is at least the first `head_len` bytes of the image (u32 at byte 8).
    pub fn open(head: &[u8]) -> Result<Engine, String> {
        let mut r = Read(head);
        if r.take(8)? != b"LAYAIMG1" { return Err("not a Laya image".into()) }
        let head_len = r.u32()?;
        if head.len() < head_len { return Err("truncated image".into()) }
        let quant = match r.u32()? { 0 => Quant::F16, 1 => Quant::Q8, 2 => Quant::Q4, _ => return Err("unknown weight format".into()) };
        let total_len = r.many(1, u64::from_le_bytes)?[0] as usize;
        r.take(64)?;
        let (max_len, head_max_len) = (r.u32()?, r.u32()?);
        r.take(24)?;
        let t = r.many(12, f64::from_le_bytes)?;
        if !(32..=4096).contains(&max_len) || head_max_len < 16 || head_max_len >= max_len || t.iter().any(|t| !t.is_finite() || *t <= 0.0) { return Err("invalid sequence or calibration configuration".into()) }
        let temperature = std::array::from_fn(|i| std::array::from_fn(|j| t[i * 4 + j]));
        let special: [u32; 4] = r.many(4, u32::from_le_bytes)?.try_into().unwrap();
        let freq = [r.many(32, f32::from_le_bytes)?, r.many(32, f32::from_le_bytes)?];
        let bytes = r.many(256, u16::from_le_bytes)?;
        let n = r.many(8, u32::from_le_bytes)?.into_iter().map(|v| v as usize).collect::<Vec<_>>();
        let merge_key = r.many(n[0], u32::from_le_bytes)?;
        let (merge_rank, merge_new) = (r.many(n[0], u16::from_le_bytes)?, r.many(n[0], u16::from_le_bytes)?);
        let mut table = |n: usize| r.many(n, u32::from_le_bytes);
        let (classes, ccc, decomp, pool, comp) = (table(n[1])?, table(n[2])?, table(n[3])?, table(n[4])?, table(n[5])?);
        if decomp.len() % 2 != 0 || comp.len() % 3 != 0 || classes.first().is_none_or(|c| c >> 2 != 0) || decomp.chunks(2).any(|d| (d[1] >> 8) as usize + (d[1] & 255) as usize > pool.len()) { return Err("bad tokenizer tables".into()) }
        let mut a = Read(r.take(n[7])?);
        let mut added = vec![];
        for _ in 0..n[6] { let h = a.take(4)?; added.push((u16::from_le_bytes([h[0], h[1]]), h[2] != 0, a.take(h[3] as usize)?.to_vec())) }
        if special.iter().chain(&bytes.iter().map(|b| *b as u32).collect::<Vec<_>>()).any(|i| *i as usize >= VOCAB && *i != tokenizer::NO_TOKEN) || special.contains(&tokenizer::NO_TOKEN) || merge_new.iter().any(|i| *i as usize >= VOCAB) || added.iter().any(|a| a.0 as usize >= VOCAB || a.2.is_empty()) { return Err("bad token id".into()) }
        let pad = (head.len() - r.0.len()).div_ceil(64) * 64 - (head.len() - r.0.len());
        r.take(pad)?;
        let embed_norm = r.take(2048)?.to_vec();
        let mut at = head_len + embedding_len(quant);
        let segments = (0..SEGMENTS).map(|s| { let a = at; at += segment_len(quant, s); a..at }).collect();
        if at != total_len { return Err("image length does not match its format".into()) }
        Ok(Engine { max_len, head_max_len, temperature, special, freq, tokenizer: Tokenizer { bytes, merge_key, merge_rank, merge_new, classes, ccc, decomp, pool, comp, added },
            embed_norm, quant, head_len, total_len, segments, isa: Isa::detect(), threads: 1 })
    }

    pub fn embedding(&self, id: u32) -> Range<usize> { let n = row_len(self.quant); let a = self.head_len + id as usize * n; a..a + n }
    pub fn weights(&self, segment: usize) -> Range<usize> { self.segments[segment].clone() }

    /// Render, tokenize and lay out one question exactly as production's `LayaModel::prepare`.
    fn prepare(&self, state: &str, q: &Question) -> Result<Prepared, String> {
        let present = |v: &Option<Value>| v.as_ref().filter(|v| **v != Value::Null && !matches!(v, Value::Str(s) if s.is_empty())).map(Value::text);
        let (kind, qtype, options): (_, _, Vec<String>) = match &q.kind {
            Kind::Choice(o) => {
                if o.is_empty() || o.iter().any(|o| o.0.is_empty()) { return Err(input(format!("choice {:?} needs nonempty labels and options", q.name))) }
                let mut seen = BTreeSet::new();
                if o.iter().any(|o| !seen.insert(&o.0)) { return Err(input(format!("choice {:?} labels must be unique", q.name))) }
                ("choice", 0, o.iter().map(|(l, d)| present(d).map_or_else(|| l.clone(), |d| format!("{l}: {d}"))).collect())
            }
            Kind::Score(l) => {
                if l.is_empty() { return Err(input(format!("score {:?} needs at least one level", q.name))) }
                ("score", 1, l.iter().enumerate().map(|(i, v)| format!("level {i}: {}", v.text())).collect())
            }
            Kind::Noul(f, t) => ("noul", 2, vec![format!("false: {}", present(f).unwrap_or_else(|| "no, the statement does not hold".into())), format!("true: {}", present(t).unwrap_or_else(|| "yes, the statement holds".into()))]),
        };
        let [cls, sep, _, mask] = self.special;
        let encode = |s: &str, limit| self.tokenizer.encode(&s.replace("[MASK]", " "), limit);
        let mut options: Vec<Vec<u32>> = options.iter().map(|o| { let mut v = vec![mask]; v.extend(encode(&format!(" {o}"), 48)); v }).collect();
        let used = |o: &[Vec<u32>]| self.head_max_len.saturating_sub(o.iter().map(Vec::len).sum());
        let mut budget = used(&options);
        if budget < 16 { let per = ((self.head_max_len - 16) / options.len()).max(4); options.iter_mut().for_each(|o| o.truncate(per)); budget = used(&options) }
        let mut ids = vec![cls];
        ids.extend(encode(&format!("{kind} question: {}", q.instructions.replace("[MASK]", " ")), budget.max(8)));
        ids.push(sep);
        let mut markers = vec![];
        for o in options { markers.push(ids.len()); ids.extend(o) }
        ids.push(sep);
        let room = self.max_len.saturating_sub(ids.len() + 1);
        ids.extend(encode(state, room));
        ids.push(sep);
        if ids.len() > self.max_len { return Err(input(format!("decision {:?} exceeds the Laya token budget", q.name))) }
        Ok(Prepared { ids, markers, qtype })
    }

    fn prepare_all(&self, r: &Request) -> Result<Vec<Prepared>, String> {
        if r.decisions.is_empty() { return Err("invalid request: at least one typed decision is required".into()) }
        let state = r.state.text();
        let p = r.decisions.iter().map(|q| if q.name.is_empty() || q.instructions.is_empty() { Err(input("decision name and instructions must not be empty")) } else { self.prepare(&state, q) }).collect::<Result<Vec<_>, _>>()?;
        // The graph takes the two best options of the padded batch, so production fails when no question has two.
        if p.iter().all(|p| p.markers.len() < 2) { return Err("execution error in Laya inference: the model needs at least one question with two options".into()) }
        Ok(p)
    }
    fn forward(&self, p: &Prepared) -> Forward { Forward::new(&p.ids, p.markers.clone(), p.qtype, self.quant, self.isa, self.threads, [&self.freq[0], &self.freq[1]]) }

    fn run(&self, p: &Prepared, w: &mut impl Weights) -> (Vec<f32>, [f32; 2]) {
        let mut f = self.forward(p);
        for (i, id) in p.ids.iter().enumerate() { w.with(self.embedding(*id), |b| f.embed(i, b, &self.embed_norm)) }
        (0..SEGMENTS).filter_map(|s| w.with(self.weights(s), |b| f.segment(s, b))).last().unwrap()
    }
    /// Model inputs and uncalibrated outputs, for differential tests: (ids, markers, type, option logits, action logits).
    #[allow(clippy::type_complexity)]
    pub fn raw(&self, r: &Request, w: &mut impl Weights) -> Result<Vec<(Vec<u32>, Vec<usize>, usize, Vec<f32>, [f32; 2])>, String> {
        Ok(self.prepare_all(r)?.into_iter().map(|p| { let (l, a) = self.run(&p, w); (p.ids, p.markers, p.qtype, l, a) }).collect())
    }

    pub fn decide(&self, r: &Request, w: &mut impl Weights) -> Result<(Vec<Decision>, usize), String> {
        let prepared = self.prepare_all(r)?;
        let mut out = vec![];
        for (q, p) in r.decisions.iter().zip(&prepared) {
            out.push(self.decode(q, p.qtype, self.run(p, w))?);
        }
        Ok((out, prepared.iter().map(|p| p.ids.len()).sum()))
    }

    fn decode(&self, q: &Question, qtype: usize, (logits, act): (Vec<f32>, [f32; 2])) -> Result<Decision, String> {
        let act = 1.0 / (1.0 + (act[1] - act[0]).exp());
        if logits.iter().chain([&act]).any(|v| !v.is_finite()) { return Err("invalid output: Laya returned non-finite values".into()) }
        let n = logits.len();
        let temp = self.temperature[qtype][match n { 0..=2 => 0, 3..=5 => 1, 6..=10 => 2, _ => 3 }];
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let e: Vec<f64> = logits.iter().map(|v| ((*v as f64 - max) / temp).exp()).collect();
        let total: f64 = e.iter().sum();
        let p: Vec<f32> = e.iter().map(|v| (v / total) as f32).collect();
        let entropy: f64 = p.iter().map(|p| { let p = (*p as f64).clamp(1e-12, 1.0); -p * p.ln() }).sum();
        let mut confidence = if n < 2 { 1.0 } else { (1.0 - entropy / (n as f64).ln()).clamp(0.0, 1.0) };
        let keyed = |k: &mut dyn Iterator<Item = String>| k.zip(&p).map(|(k, p)| (k, *p as f64)).collect::<BTreeMap<_, _>>();
        let (kind, value, probabilities) = match &q.kind {
            Kind::Choice(o) => { let best = (0..n).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap(); ("choice", Answer::Choice(o[best].0.clone()), keyed(&mut o.iter().map(|o| o.0.clone()))) }
            Kind::Score(_) => ("score", Answer::Score(p.iter().enumerate().map(|(i, p)| i as f64 * *p as f64).sum()), keyed(&mut (0..n).map(|i| i.to_string()))),
            Kind::Noul(..) => { confidence = p[0].max(p[1]) as f64; ("noul", Answer::Noul(p[1] >= 0.5), keyed(&mut ["false", "true"].map(String::from).into_iter())) }
        };
        Ok(Decision { name: q.name.clone(), kind, value, probabilities, confidence, action_probability: act as f64 })
    }

    pub fn decide_json(&self, request: &[u8], w: &mut impl Weights) -> String {
        match parse_request(request).and_then(|r| self.decide(&r, w)) { Ok((d, n)) => render(&d, n), Err(e) => render_error(&e) }
    }
}

/// A resumable decision for hosts that hand over weights piece by piece: `need` a range, `feed` it, until `need` is empty.
pub struct Session { request: Request, prepared: Vec<Prepared>, at: usize, step: usize, forward: Option<Forward>, done: Vec<Decision> }
impl Session {
    pub fn new(e: &Engine, request: &[u8]) -> Result<Session, String> {
        let request = parse_request(request)?;
        let prepared = e.prepare_all(&request)?;
        Ok(Session { forward: Some(e.forward(&prepared[0])), request, prepared, at: 0, step: 0, done: vec![] })
    }
    pub fn need(&self, e: &Engine) -> Option<Range<usize>> {
        let p = self.prepared.get(self.at)?;
        Some(if self.step < p.ids.len() { e.embedding(p.ids[self.step]) } else { e.weights(self.step - p.ids.len()) })
    }
    pub fn feed(&mut self, e: &Engine, bytes: &[u8]) -> Result<(), String> {
        if self.need(e).is_none_or(|r| r.len() != bytes.len()) { return Err("fed a range that was not needed".into()) }
        let p = &self.prepared[self.at];
        let f = self.forward.as_mut().unwrap();
        if self.step < p.ids.len() { f.embed(self.step, bytes, &e.embed_norm) }
        else if let Some(r) = f.segment(self.step - p.ids.len(), bytes) {
            self.done.push(e.decode(&self.request.decisions[self.at], p.qtype, r)?);
            self.at += 1; self.step = 0;
            self.forward = None; // release before allocating the next
            self.forward = self.prepared.get(self.at).map(|p| e.forward(p));
            return Ok(());
        }
        self.step += 1;
        Ok(())
    }
    pub fn result(&self) -> String { render(&self.done, self.prepared.iter().map(|p| p.ids.len()).sum()) }
}

pub fn parse_request(bytes: &[u8]) -> Result<Request, String> {
    let bad = |m: String| format!("parse: {m}");
    let v = json::parse(bytes).map_err(bad)?;
    let field = |v: &Value, k: &str| v.get(k).cloned().ok_or_else(|| bad(format!("missing field `{k}`")));
    let text = |v: &Value, k: &str| match field(v, k)? { Value::Str(s) => Ok(s), _ => Err(bad(format!("`{k}` must be a string"))) };
    let list = |v: &Value, k: &str| match field(v, k)? { Value::Arr(a) => Ok(a), _ => Err(bad(format!("`{k}` must be an array"))) };
    let optional = |v: &Value, k: &str| v.get(k).filter(|v| **v != Value::Null).cloned();
    let decisions = list(&v, "decisions")?.iter().map(|d| {
        let k = field(d, "kind")?;
        let kind = match text(&k, "type")?.as_str() {
            "choice" => Kind::Choice(list(&k, "options")?.iter().map(|o| Ok((text(o, "label")?, optional(o, "description")))).collect::<Result<_, String>>()?),
            "score" => Kind::Score(list(&k, "levels")?),
            "noul" => Kind::Noul(optional(&k, "false_description"), optional(&k, "true_description")),
            t => return Err(bad(format!("unknown decision type {t:?}"))),
        };
        Ok(Question { name: text(d, "name")?, instructions: text(d, "instructions")?, kind })
    }).collect::<Result<_, String>>()?;
    Ok(Request { state: field(&v, "state")?, decisions })
}

pub fn render_error(e: &str) -> String { let mut o = String::from("{\"error\":"); quote(e, &mut o); o.push('}'); o }
/// The same field names and shapes as production's `TypedDecision`.
pub fn render(d: &[Decision], input_tokens: usize) -> String {
    let mut o = String::from("{\"decisions\":[");
    for (i, d) in d.iter().enumerate() {
        if i > 0 { o.push(',') }
        o.push_str("{\"name\":"); quote(&d.name, &mut o);
        o.push_str(&format!(",\"kind\":\"{0}\",\"value\":{{\"type\":\"{0}\",\"value\":", d.kind));
        match &d.value { Answer::Choice(s) => quote(s, &mut o), Answer::Score(v) => o.push_str(&fmt_f64(*v)), Answer::Noul(b) => o.push_str(if *b { "true" } else { "false" }) }
        o.push_str("},\"probabilities\":{");
        for (i, (k, p)) in d.probabilities.iter().enumerate() { if i > 0 { o.push(',') } quote(k, &mut o); o.push(':'); o.push_str(&fmt_f64(*p)) }
        o.push_str(&format!("}},\"confidence\":{},\"action_probability\":{}}}", fmt_f64(d.confidence), fmt_f64(d.action_probability)));
    }
    o.push_str(&format!("],\"input_tokens\":{input_tokens}}}"));
    o
}
