//! The only numeric kernels Laya needs. Weights stay packed in the image; a small block is widened to f32
//! right before use, so no format needs its own matrix kernel and nothing is unpacked at start-up.
//!
//! All `unsafe` pointer arithmetic in the engine is here and in `model.rs`; callers pass ranges they sized.

/// Columns per packed panel. Part of the image format, independent of the instruction set.
pub const NR: usize = 32;
/// Rows of a panel widened at a time (32 KiB of f32).
pub const KC: usize = 256;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Quant { F16, Q8, Q4 }
impl Quant {
    /// Bytes of `rows` groups of NR values.
    pub const fn bytes(self, rows: usize) -> usize { match self { Quant::F16 => rows * 2 * NR, Quant::Q8 => rows * (2 + NR), Quant::Q4 => rows * (2 + NR / 2) } }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Isa { Portable, #[cfg(target_arch = "x86_64")] Avx2, #[cfg(target_arch = "x86_64")] Avx512 }
impl Isa {
    pub fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        {
            use std::is_x86_feature_detected as has;
            if has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("fma") && has!("f16c") { return Isa::Avx512 }
            if has!("avx2") && has!("fma") && has!("f16c") { return Isa::Avx2 }
        }
        Isa::Portable
    }
}

#[inline(always)]
pub fn half(h: u16) -> f32 {
    // exact for every finite half, subnormals included; the packer admits no infinities or NaNs
    let m = f32::from_bits(((h & 0x7fff) as u32) << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(m.to_bits() | ((h & 0x8000) as u32) << 16)
}
#[inline(always)]
fn le16(b: &[u8], i: usize) -> u16 { u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]) }

/// `a * b + c`, fused only where the hardware does it.
#[inline(always)]
fn fma<const F: bool>(a: f32, b: f32, c: f32) -> f32 { if F { a.mul_add(b, c) } else { a * b + c } }

macro_rules! dispatch {
    ($(#[$m:meta])* $name:ident / $body:ident ( $($a:ident : $t:ty),* )) => {
        $(#[$m])* pub fn $name(isa: Isa, $($a: $t),*) {
            #[cfg(target_arch = "x86_64")] {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")] fn v4($($a: $t),*) { $body::<true>($($a),*) }
                #[target_feature(enable = "avx2,fma,f16c")] fn v3($($a: $t),*) { $body::<true>($($a),*) }
                // SAFETY: `Isa` values other than Portable are only created by `detect`, or by a caller asserting support.
                match isa { Isa::Avx512 => return unsafe { v4($($a),*) }, Isa::Avx2 => return unsafe { v3($($a),*) }, _ => {} }
            }
            let _ = isa; $body::<false>($($a),*)
        }
    };
}

dispatch!(/// Widen groups `r0..r0 + out.len() / NR` of a panel of `rows` groups.
    widen / widen_body(q: Quant, panel: &[u8], rows: usize, r0: usize, out: &mut [f32]));
#[inline(always)]
fn widen_body<const F: bool>(q: Quant, panel: &[u8], rows: usize, r0: usize, out: &mut [f32]) {
    let panel = &panel[..q.bytes(rows)];
    for (i, o) in out.chunks_exact_mut(NR).enumerate() {
        let r = r0 + i;
        match q {
            Quant::F16 => { let g: &[u8; NR * 2] = panel[r * NR * 2..][..NR * 2].try_into().unwrap(); for c in 0..NR { o[c] = half(u16::from_le_bytes([g[c * 2], g[c * 2 + 1]])) } }
            Quant::Q8 => { let s = half(le16(panel, r)); let g: &[u8; NR] = panel[rows * 2 + r * NR..][..NR].try_into().unwrap(); for c in 0..NR { o[c] = g[c] as i8 as f32 * s } }
            Quant::Q4 => { let s = half(le16(panel, r)); let g: &[u8; NR / 2] = panel[rows * 2 + r * NR / 2..][..NR / 2].try_into().unwrap();
                for c in 0..NR / 2 { o[c] = ((g[c] & 15) as i32 - 8) as f32 * s; o[c + NR / 2] = ((g[c] >> 4) as i32 - 8) as f32 * s } }
        }
    }
}

#[inline(always)]
fn exp1<const F: bool>(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0;
    let r = fma::<F>(n, 2.121_944_4e-4, fma::<F>(n, -0.693_359_375, x));
    let mut p = 1.987_569_1e-4;
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5, 1.0, 1.0] { p = fma::<F>(p, r, c) }
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}
#[inline(always)]
fn erf1<const F: bool>(a: f32) -> f32 {
    let (t, s) = (a.abs(), a * a);
    let mut r = -5.967_617e-4;
    for c in [4.991_194_2e-3, -2.676_813_5e-2, 1.128_199_25e-1, -3.761_253_4e-1, 1.283_791_7e-1] { r = fma::<F>(r, s, c) }
    let small = fma::<F>(r, a, a);
    let r = fma::<F>(-1.728_534_7e-5, t, 3.831_972_6e-4);
    let u = fma::<F>(-3.883_964_4e-3, t, 2.425_462_2e-2);
    let mut r = fma::<F>(r, s, u);
    for c in [-1.067_778_8e-1, -6.348_467e-1, -1.287_175_1e-1] { r = fma::<F>(r, t, c) }
    let big = 1.0 - exp1::<F>(fma::<F>(r, t, -t));
    if t > 0.927_734_4 { big.copysign(a) } else { small }
}
dispatch!(/// Exact (erf) GELU.
    gelu / gelu_body(x: &mut [f32]));
#[inline(always)]
fn gelu_body<const F: bool>(x: &mut [f32]) { for v in x { *v *= 0.5 * (erf1::<F>(*v / std::f32::consts::SQRT_2) + 1.0) } }
dispatch!(/// `x = gelu(x) * gate`
    geglu / geglu_body(x: &mut [f32], gate: &[f32]));
#[inline(always)]
fn geglu_body<const F: bool>(x: &mut [f32], gate: &[f32]) { for (v, g) in x.iter_mut().zip(gate) { *v *= 0.5 * (erf1::<F>(*v / std::f32::consts::SQRT_2) + 1.0) * g } }

dispatch!(softmax / softmax_body(x: &mut [f32]));
#[inline(always)]
fn softmax_body<const F: bool>(x: &mut [f32]) {
    let mut m = [f32::NEG_INFINITY; 16];
    for c in x.chunks(16) { for (m, v) in m.iter_mut().zip(c) { *m = if *v > *m { *v } else { *m } } }
    let max = m.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    let mut s = [0f32; 16];
    for c in x.chunks_mut(16) { for (s, v) in s.iter_mut().zip(c) { *v = if *v - max < -87.0 { 0.0 } else { exp1::<F>(*v - max) }; *s += *v } }
    let k = 1.0 / s.iter().sum::<f32>();
    for v in x { *v *= k }
}

dispatch!(/// Layer normalization (eps 1e-5) of `x` into `y`, with scale and optional bias as halves.
    layer_norm / layer_norm_body(x: &[f32], y: &mut [f32], w: &[u8], b: Option<&[u8]>));
#[inline(always)]
fn layer_norm_body<const F: bool>(x: &[f32], y: &mut [f32], w: &[u8], b: Option<&[u8]>) {
    let n = x.len();
    let sum = |f: &dyn Fn(f32) -> f32| { let mut s = [0f32; 16]; for c in x.chunks_exact(16) { for i in 0..16 { s[i] += f(c[i]) } } s.iter().map(|v| *v as f64).sum::<f64>() };
    let mean = (sum(&|v| v) / n as f64) as f32;
    let var = (sum(&|v| (v - mean) * (v - mean)) / n as f64) as f32;
    let k = 1.0 / (var + 1e-5).sqrt();
    let w = &w[..n * 2];
    for i in 0..n { y[i] = (x[i] - mean) * k * half(le16(w, i)) }
    if let Some(b) = b { for i in 0..n { y[i] += half(le16(b, i)) } }
}

/// `y[t][0..NR] += sum_k x[t][k] * panel[k]` for `t < rows`, `k < kc`.
/// # Safety
/// `x` is readable for `rows` rows of `kc` at stride `xs`; `panel` for `kc * NR`; `y` writable for `rows` rows of NR at stride `ys`.
pub unsafe fn mul_add(isa: Isa, rows: usize, kc: usize, x: *const f32, xs: usize, panel: *const f32, y: *mut f32, ys: usize) {
    macro_rules! run { ($f:ident, $($m:literal)*) => {{ const MAX: usize = [$($m),*][0]; let mut t = 0;
        while t < rows { let m = (rows - t).min(MAX); let (x, y) = (x.add(t * xs), y.add(t * ys)); match m { $($m => $f::<$m>(kc, x, xs, panel, y, ys),)* _ => unreachable!() } t += m } }} }
    match isa {
        #[cfg(target_arch = "x86_64")] Isa::Avx512 => run!(k512, 12 11 10 9 8 7 6 5 4 3 2 1),
        #[cfg(target_arch = "x86_64")] Isa::Avx2 => run!(k256, 6 5 4 3 2 1),
        Isa::Portable => run!(k128, 4 3 2 1),
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn k512<const M: usize>(kc: usize, x: *const f32, xs: usize, p: *const f32, y: *mut f32, ys: usize) {
    use std::arch::x86_64::*;
    let mut a = [[_mm512_setzero_ps(); 2]; M];
    for k in 0..kc {
        let (p0, p1) = (_mm512_loadu_ps(p.add(k * NR)), _mm512_loadu_ps(p.add(k * NR + 16)));
        for m in 0..M { let v = _mm512_set1_ps(*x.add(m * xs + k)); a[m][0] = _mm512_fmadd_ps(v, p0, a[m][0]); a[m][1] = _mm512_fmadd_ps(v, p1, a[m][1]) }
    }
    for m in 0..M { for c in 0..2 { let d = y.add(m * ys + c * 16); _mm512_storeu_ps(d, _mm512_add_ps(_mm512_loadu_ps(d), a[m][c])) } }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn k256<const M: usize>(kc: usize, x: *const f32, xs: usize, p: *const f32, y: *mut f32, ys: usize) {
    use std::arch::x86_64::*;
    for h in [0, 16] {
        let mut a = [[_mm256_setzero_ps(); 2]; M];
        for k in 0..kc {
            let (p0, p1) = (_mm256_loadu_ps(p.add(k * NR + h)), _mm256_loadu_ps(p.add(k * NR + h + 8)));
            for m in 0..M { let v = _mm256_set1_ps(*x.add(m * xs + k)); a[m][0] = _mm256_fmadd_ps(v, p0, a[m][0]); a[m][1] = _mm256_fmadd_ps(v, p1, a[m][1]) }
        }
        for m in 0..M { for c in 0..2 { let d = y.add(m * ys + h + c * 8); _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), a[m][c])) } }
    }
}
/// 128-bit lanes: SSE2, NEON or WebAssembly simd128, whatever the target gives `[f32; 4]` arithmetic.
#[inline(always)]
unsafe fn k128<const M: usize>(kc: usize, x: *const f32, xs: usize, p: *const f32, y: *mut f32, ys: usize) {
    #[cfg(target_arch = "wasm32")]
    {
        use std::arch::wasm32::*;
        // With +relaxed-simd the host may fuse: about twice as fast, but the last bits then depend on the host's CPU.
        #[cfg(target_feature = "relaxed-simd")]
        #[inline(always)]
        unsafe fn madd(a: v128, b: v128, c: v128) -> v128 { f32x4_relaxed_madd(a, b, c) }
        #[cfg(not(target_feature = "relaxed-simd"))]
        #[inline(always)]
        unsafe fn madd(a: v128, b: v128, c: v128) -> v128 { f32x4_add(c, f32x4_mul(a, b)) }
        for h in [0, 8, 16, 24] {
            let mut a = [[f32x4_splat(0.0); 2]; M];
            for k in 0..kc {
                let (p0, p1) = (v128_load(p.add(k * NR + h) as *const v128), v128_load(p.add(k * NR + h + 4) as *const v128));
                for m in 0..M { let v = v128_load32_splat(x.add(m * xs + k) as *const u32); a[m][0] = madd(v, p0, a[m][0]); a[m][1] = madd(v, p1, a[m][1]) }
            }
            for m in 0..M { for c in 0..2 { let d = y.add(m * ys + h + c * 4) as *mut v128; v128_store(d, f32x4_add(v128_load(d), a[m][c])) } }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    for h in [0, 8, 16, 24] {
        let mut a = [[0f32; 8]; M];
        for k in 0..kc {
            let p: &[f32; 8] = &*(p.add(k * NR + h) as *const [f32; 8]);
            for m in 0..M { let v = *x.add(m * xs + k); for c in 0..8 { a[m][c] += v * p[c] } }
        }
        for m in 0..M { for c in 0..8 { *y.add(m * ys + h + c) += a[m][c] } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn erf64(x: f64) -> f64 { // Taylor series; ample for |x| <= 4
        let (mut t, mut s) = (x, x);
        for n in 1..200 { t *= -x * x / n as f64; s += t / (2 * n + 1) as f64 }
        s * 2.0 / std::f64::consts::PI.sqrt()
    }
    #[test]
    fn elementary_functions_are_accurate() {
        for i in -4000..4000 {
            let x = i as f32 / 1000.0;
            assert!((erf1::<false>(x) as f64 - erf64(x as f64)).abs() < 3e-7, "erf {x}");
            assert!((exp1::<false>(x * 20.0) as f64 / (x as f64 * 20.0).exp() - 1.0).abs() < 1e-5, "exp {}", x * 20.0);
        }
    }
    #[test]
    fn half_is_exact() {
        assert_eq!(half(0x3c00), 1.0); assert_eq!(half(0xc000), -2.0); assert_eq!(half(1), 2f32.powi(-24)); assert_eq!(half(0x7bff), 65504.0); assert_eq!(half(0x8000).to_bits(), 0x8000_0000);
    }
}
