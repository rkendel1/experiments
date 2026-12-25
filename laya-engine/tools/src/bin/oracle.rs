//! The behavioural oracle: the unmodified production `LayaModel` behind `Runtime::load_decision_model`.
//!   oracle decide <bundle dir> <cases.jsonl> <out.jsonl> [repeat]
//!   oracle tokens <bundle dir> <texts.jsonl> <out.jsonl>     one JSON string per line -> token ids
//!   oracle render <values.jsonl> <out.jsonl>                 serde_json number/string rendering
use rust_ml_runtime::{DecisionRequest, Runtime};
use std::{fs, io::Write, time::Instant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "decide" => {
            let t = Instant::now();
            let model = Runtime::new().load_decision_model(std::path::Path::new(&a[2])).expect("load");
            eprintln!("load_ms {:.1}", t.elapsed().as_secs_f64() * 1e3);
            let repeat: usize = a.get(5).map_or(1, |r| r.parse().unwrap());
            let mut out = std::io::BufWriter::new(fs::File::create(&a[4]).unwrap());
            for _ in 0..repeat {
                for line in fs::read_to_string(&a[3]).unwrap().lines() {
                    let case: serde_json::Value = serde_json::from_str(line).expect("case");
                    let request: Result<DecisionRequest, _> = serde_json::from_value(case["request"].clone());
                    let t = Instant::now();
                    let v = match request {
                        Err(e) => serde_json::json!({"id": case["id"], "error": format!("parse: {e}")}),
                        Ok(r) => match model.decide(&r) {
                            Ok(r) => serde_json::json!({"id": case["id"], "decisions": r.decisions, "input_tokens": r.execution.input_tokens, "ms": t.elapsed().as_secs_f64()*1e3}),
                            Err(e) => serde_json::json!({"id": case["id"], "error": e.to_string()}),
                        },
                    };
                    writeln!(out, "{v}").unwrap();
                }
            }
        }
        "tokens" => {
            let tk = tokenizers::Tokenizer::from_file(format!("{}/tokenizer/tokenizer.json", a[2])).unwrap();
            let mut out = std::io::BufWriter::new(fs::File::create(&a[4]).unwrap());
            for line in fs::read_to_string(&a[3]).unwrap().lines() {
                let s: String = serde_json::from_str(line).unwrap();
                let e = tk.encode(s.as_str(), false).unwrap();
                writeln!(out, "{}", serde_json::to_string(e.get_ids()).unwrap()).unwrap();
            }
        }
        "render" => {
            let mut out = std::io::BufWriter::new(fs::File::create(&a[3]).unwrap());
            for line in fs::read_to_string(&a[2]).unwrap().lines() {
                match serde_json::from_str::<serde_json::Value>(line) {
                    Ok(v) => writeln!(out, "{v}").unwrap(),
                    Err(_) => writeln!(out, "ERR").unwrap(),
                }
            }
        }
        _ => panic!("usage"),
    }
}
