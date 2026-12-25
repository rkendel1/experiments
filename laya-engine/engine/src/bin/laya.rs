//! Minimal native host: `laya <image> [-t threads] < requests.jsonl > decisions.jsonl`, one request per line.
//! Also: `laya tokens|render` for the differential tests.
#[cfg(unix)]
fn main() -> std::process::ExitCode {
    use laya_engine::{json, Engine};
    use std::io::{stdin, stdout, BufRead, Write};
    let a: Vec<String> = std::env::args().skip(1).collect();
    let fail = |m: String| { eprintln!("laya: {m}"); std::process::ExitCode::from(2) };
    let mut out = stdout().lock();
    if a.first().is_some_and(|a| a == "render") {
        for l in stdin().lock().lines() { let _ = writeln!(out, "{}", json::parse(l.unwrap().as_bytes()).map_or("ERR".into(), |v| { let mut o = String::new(); v.render(false, &mut o); o })); }
        return 0.into();
    }
    let Some(path) = a.last().filter(|p| !p.starts_with('-')) else { return fail("usage: laya [-t threads] [--timing] <image> < requests.jsonl".into()) };
    let map = match Map::open(path) { Ok(m) => m, Err(e) => return fail(format!("{path}: {e}")) };
    let mut engine = match Engine::open(map.bytes()) { Ok(e) => e, Err(e) => return fail(format!("{path}: {e}")) };
    if engine.total_len != map.bytes().len() { return fail(format!("{path}: truncated image")) }
    if a[0] == "tokens" {
        for l in stdin().lock().lines() { let Ok(json::Value::Str(s)) = json::parse(l.unwrap().as_bytes()) else { return fail("not a string".into()) }; let _ = writeln!(out, "{:?}", engine.tokenizer.encode(&s, usize::MAX)); }
        return 0.into();
    }
    engine.threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    if let Some(i) = a.iter().position(|a| a == "-t") { match a[i + 1].parse() { Ok(n @ 1..=64) => engine.threads = n, _ => return fail("bad -t".into()) } }
    #[cfg(target_arch = "x86_64")]
    match std::env::var("LAYA_ISA").as_deref() { Ok("portable") => engine.isa = laya_engine::kernel::Isa::Portable, Ok("avx2") if engine.isa == laya_engine::kernel::Isa::Avx512 => engine.isa = laya_engine::kernel::Isa::Avx2, _ => {} }
    let timing = a.iter().any(|a| a == "--timing");
    for line in stdin().lock().split(b'\n') {
        let Ok(line) = line else { return fail("read error".into()) };
        let t = std::time::Instant::now();
        let r = engine.decide_json(&line, &mut map.bytes());
        if timing { eprintln!("{:.2}", t.elapsed().as_secs_f64() * 1e3) }
        if writeln!(out, "{r}").and_then(|_| out.flush()).is_err() { return 1.into() }
    }
    0.into()
}

/// A read-only private mapping: pages load on first use, are shared between processes and can be dropped under pressure.
#[cfg(unix)]
struct Map { p: *mut u8, n: usize }
#[cfg(unix)]
impl Map {
    fn open(path: &str) -> std::io::Result<Map> {
        use std::os::fd::AsRawFd;
        extern "C" { fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8; }
        let f = std::fs::File::open(path)?;
        let n = f.metadata()?.len() as usize;
        if n == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()) }
        // SAFETY: PROT_READ, MAP_PRIVATE over an open file. The image must not be truncated while mapped.
        let p = unsafe { mmap(std::ptr::null_mut(), n, 1, 2, f.as_raw_fd(), 0) };
        if p as isize == -1 { return Err(std::io::Error::last_os_error()) }
        Ok(Map { p, n })
    }
    fn bytes(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.p, self.n) } }
}
#[cfg(not(unix))]
fn main() {}
