//! ModernBERT's tokenizer (added tokens, NFC, GPT-2 splitting, byte-level BPE) over tables compiled into the image.
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub struct Tokenizer {
    pub(crate) bytes: Vec<u16>,
    pub(crate) merge_key: Vec<u32>,
    pub(crate) merge_rank: Vec<u16>,
    pub(crate) merge_new: Vec<u16>,
    pub(crate) classes: Vec<u32>, // cp << 2 | class, at each change
    pub(crate) ccc: Vec<u32>,     // cp << 8 | combining class
    pub(crate) decomp: Vec<u32>,  // pairs: cp, pool offset << 8 | length
    pub(crate) pool: Vec<u32>,
    pub(crate) comp: Vec<u32>, // triples: first, second, composite; sorted
    pub(crate) added: Vec<(u16, bool, Vec<u8>)>,
}
/// A byte this vocabulary has no token for; like production, it is dropped.
pub(crate) const NO_TOKEN: u32 = 0xffff;
const LETTER: u32 = 1;
const NUMBER: u32 = 2;
const SPACE: u32 = 3;

impl Tokenizer {
    /// Token ids of `text`, at most `limit`: segments are independent, so work stops once there are enough.
    pub fn encode(&self, text: &str, limit: usize) -> Vec<u32> {
        let mut out = vec![];
        self.split_added(text, false, limit, &mut out, &mut |seg, out| {
            let nfc = self.nfc(seg);
            self.split_added(nfc.as_deref().unwrap_or(seg), true, limit, out, &mut |seg, out| self.words(seg, limit, out));
        });
        out.truncate(limit);
        out
    }

    fn split_added(&self, text: &str, normalized: bool, limit: usize, out: &mut Vec<u32>, f: &mut dyn FnMut(&str, &mut Vec<u32>)) {
        let b = text.as_bytes();
        let (mut start, mut i) = (0, 0);
        while i < b.len() && out.len() < limit {
            let hit = if matches!(b[i], b' ' | b'[' | b'<' | b'|') {
                self.added.iter().filter(|(_, n, t)| *n == normalized && b[i..].starts_with(t)).max_by_key(|(_, _, t)| t.len())
            } else { None };
            let Some((id, _, t)) = hit else { i += 1; continue };
            if start < i { f(&text[start..i], out) }
            out.push(*id as u32);
            i += t.len();
            start = i;
        }
        if start < b.len() && out.len() < limit { f(&text[start..], out) }
    }

    fn class(&self, c: char) -> u32 {
        let c = c as u32;
        if c < 128 { return if (c as u8).is_ascii_alphabetic() { LETTER } else if (c as u8).is_ascii_digit() { NUMBER } else if c == 32 || (9..=13).contains(&c) { SPACE } else { 0 } }
        self.classes[self.classes.partition_point(|e| e >> 2 <= c) - 1] & 3
    }

    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    fn words(&self, text: &str, limit: usize, out: &mut Vec<u32>) {
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            if out.len() >= limit { return }
            let len = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].iter().find(|s| c == '\'' && rest.starts_with(**s)).map(|s| s.len()).unwrap_or_else(|| {
                let run = |s: &str, k: u32| s.char_indices().find(|(_, c)| self.class(*c) != k).map_or(s.len(), |(i, _)| i);
                let lead = (c == ' ') as usize;
                if let Some(k) = rest[lead..].chars().next().map(|c| self.class(c)).filter(|k| *k != SPACE) { return lead + run(&rest[lead..], k) }
                let n = run(rest, SPACE);
                let last = rest[..n].chars().next_back().unwrap().len_utf8();
                if n < rest.len() && n > last { n - last } else { n }
            });
            self.bpe(&rest.as_bytes()[..len], out);
            rest = &rest[len..];
        }
    }

    fn merge(&self, a: u32, b: u32) -> Option<(u16, u32)> {
        self.merge_key.binary_search(&(a << 16 | b)).ok().map(|i| (self.merge_rank[i], self.merge_new[i] as u32))
    }

    /// Lowest rank first, then leftmost; O(n log n), so one enormous word cannot stall the engine.
    fn bpe(&self, word: &[u8], out: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let mut id: Vec<u32> = word.iter().map(|b| self.bytes[*b as usize] as u32).filter(|t| *t != NO_TOKEN).collect();
        let n = id.len();
        if n == 0 { return }
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        for i in 0..n - 1 { if let Some((r, new)) = self.merge(id[i], id[i + 1]) { heap.push(Reverse((r, i, new))) } }
        while let Some(Reverse((_, i, new))) = heap.pop() {
            if id[i] == GONE || next[i] >= n { continue }
            let j = next[i];
            if self.merge(id[i], id[j]).is_none_or(|m| m.1 != new) { continue }
            id[i] = new;
            id[j] = GONE;
            next[i] = next[j];
            if next[i] < n { prev[next[i]] = i; if let Some((r, new)) = self.merge(new, id[next[i]]) { heap.push(Reverse((r, i, new))) } }
            if prev[i] < n { let p = prev[i]; if let Some((r, new)) = self.merge(id[p], new) { heap.push(Reverse((r, p, new))) } }
        }
        out.extend(id.into_iter().filter(|t| *t != GONE));
    }

    /// Canonical composition; `None` when the text is trivially already composed.
    fn nfc(&self, s: &str) -> Option<String> {
        if s.chars().all(|c| (c as u32) < 0x300) { return None }
        let mut d: Vec<(u32, u32)> = vec![]; // (combining class, code point)
        let push = |c: u32, d: &mut Vec<(u32, u32)>| {
            let cc = self.ccc.binary_search_by_key(&c, |e| e >> 8).map_or(0, |i| self.ccc[i] & 255);
            // canonical ordering: stable insertion among non-starters, sorted per run below
            d.push((cc, c));
        };
        for c in s.chars().map(|c| c as u32) {
            if (0xAC00..0xD7A4).contains(&c) {
                let i = c - 0xAC00;
                push(0x1100 + i / 588, &mut d); push(0x1161 + i % 588 / 28, &mut d);
                if i % 28 > 0 { push(0x11A7 + i % 28, &mut d) }
            } else {
                let (mut lo, mut hi) = (0, self.decomp.len() / 2);
                while lo < hi { let m = (lo + hi) / 2; if self.decomp[m * 2] < c { lo = m + 1 } else { hi = m } }
                if lo * 2 < self.decomp.len() && self.decomp[lo * 2] == c {
                    let e = self.decomp[lo * 2 + 1];
                    for x in &self.pool[(e >> 8) as usize..][..(e & 255) as usize] { push(*x, &mut d) }
                } else { push(c, &mut d) }
            }
        }
        for run in d.split_mut(|e| e.0 == 0) { run.sort_by_key(|e| e.0) }
        let mut out: Vec<u32> = Vec::with_capacity(d.len());
        let (mut starter, mut last) = (None, 0);
        for (cc, c) in d {
            if let Some(s) = starter {
                let adjacent = out.len() - 1 == s;
                if adjacent || (last < cc && last != 0) {
                    if let Some(x) = self.compose(out[s], c) { out[s] = x; continue }
                }
            }
            if cc == 0 { starter = Some(out.len()) }
            last = cc;
            out.push(c);
        }
        Some(out.into_iter().filter_map(char::from_u32).collect())
    }

    fn compose(&self, a: u32, b: u32) -> Option<u32> {
        if (0x1100..0x1113).contains(&a) && (0x1161..0x1176).contains(&b) { return Some(0xAC00 + ((a - 0x1100) * 21 + b - 0x1161) * 28) }
        if (0xAC00..0xD7A4).contains(&a) && (a - 0xAC00) % 28 == 0 && (0x11A8..0x11C3).contains(&b) { return Some(a + b - 0x11A7) }
        let (mut lo, mut hi) = (0, self.comp.len() / 3);
        while lo < hi { let m = (lo + hi) / 2; if (self.comp[m * 3], self.comp[m * 3 + 1]) < (a, b) { lo = m + 1 } else { hi = m } }
        self.comp.get(lo * 3..lo * 3 + 3).filter(|t| t[0] == a && t[1] == b).map(|t| t[2])
    }
}
