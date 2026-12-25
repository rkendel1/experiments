//! Laya's fixed tensor program: ModernBERT-large, two decision layers, an option scorer and an action head.
//! Weights are asked for one segment at a time, so a host may map the whole image or stream it.
use crate::kernel::*;
use std::sync::atomic::{AtomicUsize, Ordering::*};

const D: usize = 1024;
const HEADS: usize = 16;
const HD: usize = 64;
const FF: usize = 2624;
const LAYERS: usize = 28;
const WINDOW: usize = 64;
pub const VOCAB: usize = 50368;
/// 28 encoder layers, 2 head layers, scorers.
pub const SEGMENTS: usize = LAYERS + 3;

const fn up(n: usize, a: usize) -> usize { n.div_ceil(a) * a }
const fn vec_len(n: usize) -> usize { up(n * 2, 64) }
const fn mat_len(q: Quant, k: usize, o: usize) -> usize { up(o.div_ceil(NR) * q.bytes(k), 64) }
pub const fn row_len(q: Quant) -> usize { q.bytes(D / NR) }
pub const fn embedding_len(q: Quant) -> usize { up(VOCAB * row_len(q), 4096) }
pub fn segment_len(q: Quant, s: usize) -> usize {
    let v = vec_len(D);
    up(match s {
        0..LAYERS => v * (1 + (s > 0) as usize) + mat_len(q, D, 3 * D) + mat_len(q, D, D) + mat_len(q, D, 2 * FF) + mat_len(q, FF, D),
        28 | 29 => (if s == 28 { v + vec_len(3 * D) } else { 0 }) + 4 * v + vec_len(3 * D) + v + vec_len(4 * D) + v
            + mat_len(q, D, 3 * D) + mat_len(q, D, D) + mat_len(q, D, 4 * D) + mat_len(q, 4 * D, D),
        _ => 3 * v + 64 + vec_len(256) + 64 + mat_len(Quant::F16, D, D) + mat_len(Quant::F16, D, 1) + mat_len(Quant::F16, D + 4, 256) + mat_len(Quant::F16, 256, 2),
    }, 4096)
}

#[derive(Clone, Copy)]
struct Mat<'a> { b: &'a [u8], q: Quant, k: usize, o: usize }
struct Cut<'a>(&'a [u8]);
impl<'a> Cut<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] { let (a, b) = self.0.split_at(n); self.0 = b; a }
    fn vec(&mut self, n: usize) -> &'a [u8] { &self.take(vec_len(n))[..n * 2] }
    fn mat(&mut self, q: Quant, k: usize, o: usize) -> Mat<'a> { Mat { b: self.take(mat_len(q, k, o)), q, k, o } }
}

/// Threads running the same program over shared buffers; work is claimed in chunks.
struct Team { n: usize, arrived: AtomicUsize, epoch: AtomicUsize, next: [AtomicUsize; 24] }
struct Member<'a> { team: &'a Team, op: usize }
impl Team {
    fn run(n: usize, f: impl Fn(&mut Member) + Sync) {
        let team = Team { n, arrived: AtomicUsize::new(0), epoch: AtomicUsize::new(0), next: [const { AtomicUsize::new(0) }; 24] };
        if n == 1 { return f(&mut Member { team: &team, op: 0 }) }
        std::thread::scope(|s| {
            for _ in 1..n { s.spawn(|| f(&mut Member { team: &team, op: 0 })); }
            f(&mut Member { team: &team, op: 0 })
        })
    }
}
impl Member<'_> {
    /// Run `f` for every `i < n`, each exactly once across the team, then wait for all of them.
    fn each(&mut self, n: usize, mut f: impl FnMut(usize)) {
        let next = &self.team.next[self.op];
        self.op += 1;
        loop { let i = next.fetch_add(1, Relaxed); if i >= n { break } f(i) }
        let e = self.team.epoch.load(Acquire);
        if self.team.arrived.fetch_add(1, AcqRel) + 1 == self.team.n { self.team.arrived.store(0, Relaxed); self.team.epoch.store(e + 1, Release); return }
        let mut spins = 0u32;
        while self.team.epoch.load(Acquire) == e { spins += 1; if spins < 4000 { std::hint::spin_loop() } else { std::thread::yield_now() } }
    }
}

/// A buffer written by the team at disjoint positions.
struct Buf { v: Vec<f32>, p: *mut f32 }
// SAFETY: every parallel step partitions its writes by row, panel or head, and `Member::each` ends in a barrier.
unsafe impl Sync for Buf {}
impl Buf {
    fn new(n: usize) -> Buf { let mut v = vec![0.0; n]; Buf { p: v.as_mut_ptr(), v } }
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, at: usize, n: usize) -> &mut [f32] { debug_assert!(at + n <= self.v.len()); std::slice::from_raw_parts_mut(self.p.add(at), n) }
}

pub struct Forward { t: usize, q: Quant, isa: Isa, threads: usize, qtype: usize, markers: Vec<usize>, h: Buf, n: Buf, wide: Buf, out: Buf, rope: [Vec<f32>; 2] }

impl Forward {
    pub fn new(ids: &[u32], markers: Vec<usize>, qtype: usize, q: Quant, isa: Isa, threads: usize, freq: [&[f32]; 2]) -> Forward {
        let t = ids.len();
        let rope = freq.map(|f| (0..t).flat_map(|p| f.iter().map(move |f| *f * p as f32)).flat_map(|a| [(a as f64).cos() as f32, (a as f64).sin() as f32]).collect());
        Forward { t, q, isa, threads, qtype, markers, h: Buf::new(t * D), n: Buf::new(t * D), wide: Buf::new(t * 2 * FF), out: Buf::new(t * D), rope }
    }
    /// Token `i`'s packed embedding row.
    pub fn embed(&mut self, i: usize, row: &[u8], norm: &[u8]) {
        let y = unsafe { self.h.row(i * D, D) };
        let mut x = [0f32; D];
        widen(self.isa, self.q, row, D / NR, 0, &mut x);
        layer_norm(self.isa, &x, y, norm, None);
    }

    /// `y (+)= x * m`, one packed panel per work item.
    fn mul(&self, w: &mut Member, m: Mat, x: &Buf, xs: usize, y: &Buf, ys: usize, add: bool) {
        assert!(x.v.len() >= self.t * xs && xs >= m.k && y.v.len() >= self.t * ys && ys >= up(m.o, NR));
        let mut block = Block([0.0; KC * NR]);
        w.each(m.o.div_ceil(NR), |p| {
            let panel = &m.b[p * m.q.bytes(m.k)..];
            if !add { for t in 0..self.t { unsafe { y.row(t * ys + p * NR, NR) }.fill(0.0) } }
            for k in (0..m.k).step_by(KC) {
                let kc = KC.min(m.k - k);
                widen(self.isa, m.q, panel, m.k, k, &mut block.0[..kc * NR]);
                // SAFETY: sizes asserted above; panel p owns columns p*NR.. of y.
                unsafe { mul_add(self.isa, self.t, kc, x.p.add(k), xs, block.0.as_ptr(), y.p.add(p * NR), ys) }
            }
        });
    }
    fn norm(&self, w: &mut Member, x: &Buf, y: &Buf, s: &[u8], b: Option<&[u8]>) {
        w.each(self.t, |t| unsafe { layer_norm(self.isa, x.row(t * D, D), y.row(t * D, D), s, b) });
    }
    fn bias(&self, w: &mut Member, y: &Buf, ys: usize, b: &[u8], relu: bool) {
        w.each(self.t, |t| { let y = unsafe { y.row(t * ys, b.len() / 2) };
            for (v, h) in y.iter_mut().zip(b.chunks_exact(2)) { *v += half(u16::from_le_bytes([h[0], h[1]])); if relu { *v = v.max(0.0) } } });
    }
    /// Self-attention over q,k,v rows in `wide` (stride 3*D) into `out`.
    fn attention(&self, w: &mut Member, rope: Option<&[f32]>, window: usize) {
        let (t, tp) = (self.t, up(self.t, NR));
        let (mut q, mut kp, mut vp, mut a) = (vec![0f32; t * HD], vec![0f32; tp * HD], vec![0f32; t * HD], vec![0f32; t * tp]);
        w.each(HEADS, |head| {
            for i in 0..t {
                let row = unsafe { self.wide.row(i * 3 * D, 3 * D) };
                let turn = |at: usize, s: f32| { let mut o = [0f32; HD]; let x = &row[at + head * HD..][..HD];
                    match rope { None => for d in 0..HD { o[d] = x[d] * s },
                        Some(r) => for d in 0..HD / 2 { let (c, n) = (r[(i * HD / 2 + d) * 2], r[(i * HD / 2 + d) * 2 + 1]); let (x0, x1) = (x[d], x[d + HD / 2]); o[d] = (x0 * c - x1 * n) * s; o[d + HD / 2] = (x1 * c + x0 * n) * s } }
                    o };
                q[i * HD..][..HD].copy_from_slice(&turn(0, 0.125));
                for (d, v) in turn(D, 1.0).iter().enumerate() { kp[(i / NR * HD + d) * NR + i % NR] = *v }
                for c in 0..HD { vp[(c / NR * t + i) * NR + c % NR] = row[2 * D + head * HD + c] }
            }
            a.fill(0.0);
            // SAFETY: q is t x HD, kp is tp/NR panels of HD x NR, a is t x tp; then a's first t columns times two v panels of t x NR.
            for p in 0..tp / NR { unsafe { mul_add(self.isa, t, HD, q.as_ptr(), HD, kp.as_ptr().add(p * HD * NR), a.as_mut_ptr().add(p * NR), tp) } }
            for i in 0..t {
                let (lo, hi) = (i.saturating_sub(window), t.min(i.saturating_add(window).saturating_add(1)));
                let r = &mut a[i * tp..][..tp];
                softmax(self.isa, &mut r[lo..hi]); r[..lo].fill(0.0); r[hi..].fill(0.0);
                unsafe { self.out.row(i * D + head * HD, HD) }.fill(0.0);
            }
            for p in 0..HD / NR { unsafe { mul_add(self.isa, t, t, a.as_ptr(), tp, vp.as_ptr().add(p * t * NR), self.out.p.add(head * HD + p * NR), D) } }
        });
    }

    /// Advance through one weight segment. The last one returns one logit per option and the action head's two logits.
    pub fn segment(&mut self, s: usize, bytes: &[u8]) -> Option<(Vec<f32>, [f32; 2])> {
        let q = self.q;
        let mut c = Cut(&bytes[..segment_len(q, s)]);
        if s < LAYERS {
            let an = (s > 0).then(|| c.vec(D));
            let mn = c.vec(D);
            let (qkv, o, up_, down) = (c.mat(q, D, 3 * D), c.mat(q, D, D), c.mat(q, D, 2 * FF), c.mat(q, FF, D));
            let global = s % 3 == 0;
            let this = &*self;
            Team::run(self.threads, |w| {
                match an { Some(an) => { this.norm(w, &this.h, &this.n, an, None); this.mul(w, qkv, &this.n, D, &this.wide, 3 * D, false) } None => this.mul(w, qkv, &this.h, D, &this.wide, 3 * D, false) }
                this.attention(w, Some(&this.rope[global as usize]), if global { usize::MAX } else { WINDOW });
                this.mul(w, o, &this.out, D, &this.h, D, true);
                this.norm(w, &this.h, &this.n, mn, None);
                this.mul(w, up_, &this.n, D, &this.wide, 2 * FF, false);
                w.each(this.t, |t| { let (x, g) = unsafe { this.wide.row(t * 2 * FF, 2 * FF) }.split_at_mut(FF); geglu(this.isa, x, g) });
                this.mul(w, down, &this.wide, 2 * FF, &this.h, D, true);
            });
            return None;
        }
        if s < LAYERS + 2 {
            if s == LAYERS {
                let (fine, ty) = (c.vec(D), &c.take(vec_len(3 * D))[self.qtype * 2 * D..][..2 * D]);
                let mut y = vec![0f32; D];
                for t in 0..self.t { let x = unsafe { self.h.row(t * D, D) }; layer_norm(self.isa, x, &mut y, fine, None);
                    for i in 0..D { x[i] = y[i] + half(u16::from_le_bytes([ty[i * 2], ty[i * 2 + 1]])) } }
            }
            let v: Vec<&[u8]> = [D, D, D, D, 3 * D, D, 4 * D, D].iter().map(|n| c.vec(*n)).collect();
            let (qkv, o, l1, l2) = (c.mat(q, D, 3 * D), c.mat(q, D, D), c.mat(q, D, 4 * D), c.mat(q, 4 * D, D));
            let this = &*self;
            Team::run(self.threads, |w| {
                this.norm(w, &this.h, &this.n, v[0], Some(v[1]));
                this.mul(w, qkv, &this.n, D, &this.wide, 3 * D, false); this.bias(w, &this.wide, 3 * D, v[4], false);
                this.attention(w, None, usize::MAX);
                this.mul(w, o, &this.out, D, &this.h, D, true); this.bias(w, &this.h, D, v[5], false);
                this.norm(w, &this.h, &this.n, v[2], Some(v[3]));
                this.mul(w, l1, &this.n, D, &this.wide, 4 * D, false); this.bias(w, &this.wide, 4 * D, v[6], true);
                this.mul(w, l2, &this.wide, 4 * D, &this.h, D, true); this.bias(w, &this.h, D, v[7], false);
            });
            return None;
        }
        let v: Vec<&[u8]> = [D, D, D, 1, 256, 2].iter().map(|n| c.vec(*n)).collect();
        let f = Quant::F16;
        let (s1, s3, a0, a2) = (c.mat(f, D, D), c.mat(f, D, 1), c.mat(f, D + 4, 256), c.mat(f, 256, 2));
        let dense = |m: Mat, x: Buf, b: &[u8]| { let y = Buf::new(up(m.o, NR)); let one = Forward { t: 1, ..self.stub() };
            Team::run(1, |w| { one.mul(w, m, &x, m.k, &y, up(m.o, NR), false); one.bias(w, &y, up(m.o, NR), b, false) }); y };
        let h = |t: usize| unsafe { &*self.h.row(t * D, D) };
        let logits: Vec<f32> = self.markers.iter().map(|m| {
            let mut x = Buf::new(D); layer_norm(self.isa, h(*m), &mut x.v, v[0], Some(v[1]));
            let mut y = dense(s1, x, v[2]); gelu(self.isa, &mut y.v); dense(s3, y, v[3]).v[0]
        }).collect();
        let k = logits.len().max(2) as f32;
        let mut p = logits.clone(); softmax(self.isa, &mut p); if p.len() < 2 { p.push(0.0) }
        let entropy = -p.iter().map(|p| p * p.max(1e-9).ln()).sum::<f32>() / k.ln();
        p.sort_by(|a, b| b.total_cmp(a));
        let mut x = Buf::new(D + 4); x.v[..D].copy_from_slice(h(0)); x.v[D..].copy_from_slice(&[p[0], p[0] - p[1], entropy, k / 255.0]);
        let mut y = dense(a0, x, v[4]); gelu(self.isa, &mut y.v);
        let z = dense(a2, y, v[5]).v;
        Some((logits, [z[0], z[1]]))
    }
    fn stub(&self) -> Forward { let e = || Buf::new(0); Forward { t: 0, q: self.q, isa: self.isa, threads: 1, qtype: 0, markers: vec![], h: e(), n: e(), wide: e(), out: e(), rope: [vec![], vec![]] } }
}
#[repr(align(64))]
struct Block([f32; KC * NR]);
