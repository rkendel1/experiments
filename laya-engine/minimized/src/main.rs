#![allow(dead_code)]
mod laya;
mod shim;
use shim::DecisionModel;
use std::io::{BufRead, Write};
fn main() {
    let model = laya::LayaModel::load(std::path::Path::new(&std::env::args().nth(1).expect("bundle"))).unwrap_or_else(|e| panic!("{e}"));
    let timing = std::env::args().any(|a| a == "--timing");
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let t = std::time::Instant::now();
        let r = match serde_json::from_str(&line.unwrap()).map_err(|e| format!("parse: {e}")).and_then(|r| model.decide(&r).map_err(|e| e.to_string())) {
            Ok(r) => serde_json::json!({"decisions": r.decisions, "input_tokens": r.execution.input_tokens}), Err(e) => serde_json::json!({"error": e}) };
        if timing { eprintln!("{:.2}", t.elapsed().as_secs_f64() * 1e3) }
        writeln!(out, "{r}").unwrap(); out.flush().unwrap();
    }
}
