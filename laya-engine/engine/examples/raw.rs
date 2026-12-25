//! raw <image> < requests.jsonl: model inputs and raw logits, one JSON array per question.
use laya_engine::*;
fn main() {
    let image = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut e = Engine::open(&image).unwrap(); e.threads = 4;
    for l in std::io::stdin().lines() { if let Ok(r) = parse_request(l.unwrap().as_bytes()).and_then(|r| e.raw(&r, &mut &image[..])) {
        for (ids, m, q, l, a) in r { println!("[{ids:?},{m:?},{q},{l:?},{a:?}]") } } }
}
