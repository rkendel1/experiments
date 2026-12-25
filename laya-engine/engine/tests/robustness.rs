//! Hostile inputs must produce an error, never a panic or an out-of-bounds access. Needs LAYA_IMAGE.
use laya_engine::*;
struct Rng(u64);
impl Rng { fn next(&mut self, n: usize) -> usize { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 % n as u64) as usize } }
fn head() -> Vec<u8> {
    use std::io::Read;
    let mut b = vec![0; 1 << 20];
    std::fs::File::open(std::env::var("LAYA_IMAGE").expect("LAYA_IMAGE")).unwrap().read_exact(&mut b).unwrap(); b
}
#[test]
fn corrupt_heads_are_refused_or_harmless() {
    let good = head(); let n = Engine::open(&good).unwrap().head_len; let good = &good[..n]; let mut r = Rng(7); let mut refused = 0;
    for cut in [0, 7, 8, 20, 100, 1000, 5000, n / 2, n - 1] { assert!(Engine::open(&good[..cut]).is_err(), "{cut}"); }
    for i in 0..6000 {
        let mut b = good.to_vec();
        for _ in 0..=r.next(4) { let at = r.next(if i % 2 == 0 { 1100 } else { n }); b[at] = r.next(256) as u8; }
        match Engine::open(&b) { Err(_) => refused += 1, Ok(e) => { e.tokenizer.encode("a refund e\u{301} \u{1100}\u{1161} [SEP]  12", 64); } }
    }
    assert!(refused > 500, "{refused}");
}
#[test]
fn mutated_requests_never_panic() {
    let e = Engine::open(&head()).unwrap(); let mut r = Rng(9);
    let good = r#"{"state":{"m":"héllo [MASK]","n":[1.5e3,-0,null]},"decisions":[{"name":"c","instructions":"which?","kind":{"type":"choice","options":[{"label":"a","description":"x"},{"label":"b"}]}},{"name":"s","instructions":"q","kind":{"type":"score","levels":[1,"b"]}},{"name":"n","instructions":"q","kind":{"type":"noul"}}]}"#.as_bytes();
    assert!(Session::new(&e, good).is_ok());
    for _ in 0..200_000 {
        let mut b = good.to_vec();
        for _ in 0..=r.next(3) { let at = r.next(b.len()); match r.next(4) { 0 => { b.remove(at); } 1 => b[at] = r.next(256) as u8, 2 => b.insert(at, b"\"\\{}[],:0e-"[r.next(11)]), _ => { let to = at + r.next(b.len() - at); b.drain(at..to); } } if b.is_empty() { break } }
        let _ = Session::new(&e, &b);
    }
}
#[test]
fn pathological_text_is_bounded() {
    let e = Engine::open(&head()).unwrap(); let t = std::time::Instant::now();
    for s in ["a".repeat(4_000_000), "é\u{301}".repeat(500_000), " ".repeat(4_000_000), "[".repeat(4_000_000), "\u{301}".repeat(1_000_000), "=".repeat(4_000_000)] { assert!(e.tokenizer.encode(&s, 512).len() <= 512); }
    assert!(json::parse("[".repeat(1_000_000).as_bytes()).is_err());
    assert!(t.elapsed().as_secs() < 30, "{:?}", t.elapsed());
}
#[test]
fn sessions_refuse_ranges_they_did_not_ask_for() {
    let e = Engine::open(&head()).unwrap();
    let mut s = Session::new(&e, br#"{"state":"x","decisions":[{"name":"n","instructions":"q","kind":{"type":"noul"}}]}"#).unwrap();
    assert!(s.feed(&e, &[0; 3]).is_err()); assert_eq!(s.need(&e).unwrap().len(), 2048);
}
