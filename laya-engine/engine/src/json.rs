//! The JSON the engine needs: strict parsing, and rendering that matches production's `serde_json` text exactly,
//! because rendered state is tokenized and therefore part of the decision.
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// Canonical text of the number.
    Num(String),
    Str(String),
    Arr(Vec<Value>),
    /// Sorted by key; the last duplicate wins.
    Obj(BTreeMap<String, Value>),
}

const MAX_DEPTH: u32 = 127;

pub fn parse(bytes: &[u8]) -> Result<Value, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "not UTF-8")?;
    let mut p = Parser { s: text, i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != text.len() { return p.err("trailing characters") }
    Ok(v)
}

struct Parser<'a> { s: &'a str, i: usize }
impl Parser<'_> {
    fn err<T>(&self, m: &str) -> Result<T, String> { Err(format!("{m} at byte {}", self.i)) }
    fn peek(&self) -> u8 { self.s.as_bytes().get(self.i).copied().unwrap_or(0) }
    fn ws(&mut self) { while matches!(self.peek(), b' ' | b'\n' | b'\t' | b'\r') { self.i += 1 } }
    fn word(&mut self, w: &str, v: Value) -> Result<Value, String> {
        if self.s.as_bytes()[self.i..].starts_with(w.as_bytes()) { self.i += w.len(); Ok(v) } else { self.err("expected a value") }
    }
    fn value(&mut self, depth: u32) -> Result<Value, String> {
        self.ws();
        match self.peek() {
            b'n' => self.word("null", Value::Null),
            b't' => self.word("true", Value::Bool(true)),
            b'f' => self.word("false", Value::Bool(false)),
            b'"' => Ok(Value::Str(self.string()?)),
            b'-' | b'0'..=b'9' => self.number(),
            c @ (b'[' | b'{') => {
                if depth >= MAX_DEPTH { return self.err("nested too deeply") }
                self.i += 1;
                let (mut arr, mut obj, close) = (vec![], BTreeMap::new(), if c == b'[' { b']' } else { b'}' });
                self.ws();
                if self.peek() == close { self.i += 1 } else {
                    loop {
                        if c == b'[' { arr.push(self.value(depth + 1)?) } else {
                            self.ws();
                            if self.peek() != b'"' { return self.err("expected a key") }
                            let k = self.string()?;
                            self.ws();
                            if self.peek() != b':' { return self.err("expected ':'") }
                            self.i += 1;
                            let v = self.value(depth + 1)?;
                            obj.insert(k, v);
                        }
                        self.ws();
                        let n = self.peek();
                        if n != b',' && n != close { return self.err("expected ',' or a closing bracket") }
                        self.i += 1;
                        if n == close { break }
                    }
                }
                Ok(if c == b'[' { Value::Arr(arr) } else { Value::Obj(obj) })
            }
            _ => self.err("expected a value"),
        }
    }
    fn digits(&mut self) -> usize { let s = self.i; while self.peek().is_ascii_digit() { self.i += 1 } self.i - s }
    fn number(&mut self) -> Result<Value, String> {
        let start = self.i;
        let neg = self.peek() == b'-';
        if neg { self.i += 1 }
        let zero = self.peek() == b'0';
        let n = self.digits();
        if n == 0 || (zero && n > 1) { return self.err("invalid number") }
        let mut int = true;
        if self.peek() == b'.' { int = false; self.i += 1; if self.digits() == 0 { return self.err("invalid number") } }
        if matches!(self.peek(), b'e' | b'E') {
            int = false; self.i += 1;
            if matches!(self.peek(), b'+' | b'-') { self.i += 1 }
            if self.digits() == 0 { return self.err("invalid number") }
        }
        let t = &self.s[start..self.i];
        if int && t != "-0" && (if neg { t.parse::<i64>().is_ok() } else { t.parse::<u64>().is_ok() }) { return Ok(Value::Num(t.to_owned())) }
        let v: f64 = t.parse().map_err(|_| "invalid number")?;
        if !v.is_finite() { return self.err("number out of range") }
        Ok(Value::Num(fmt_f64(v)))
    }
    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.s.as_bytes().get(self.i..self.i + 4).filter(|h| h.iter().all(u8::is_ascii_hexdigit));
        let Some(h) = h else { return self.err("invalid escape") };
        self.i += 4;
        Ok(h.iter().fold(0, |a, c| a << 4 | (*c as char).to_digit(16).unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while !matches!(self.peek(), b'"' | b'\\' | 0..=0x1f) { self.i += 1 }
            out.push_str(&self.s[start..self.i]);
            match self.peek() {
                b'"' => { self.i += 1; return Ok(out) }
                b'\\' => {
                    self.i += 2;
                    out.push(match self.s.as_bytes().get(self.i - 1) {
                        Some(c @ (b'"' | b'\\' | b'/')) => *c as char,
                        Some(b'b') => '\u{8}', Some(b'f') => '\u{c}', Some(b'n') => '\n', Some(b'r') => '\r', Some(b't') => '\t',
                        Some(b'u') => {
                            let mut c = self.hex4()?;
                            if (0xd800..0xdc00).contains(&c) && self.s.as_bytes()[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&lo) { return self.err("lone surrogate") }
                                c = 0x10000 + ((c - 0xd800) << 10) + (lo - 0xdc00);
                            }
                            match char::from_u32(c) { Some(c) => c, None => return self.err("lone surrogate") }
                        }
                        _ => return self.err("invalid escape"),
                    });
                }
                _ => return self.err("control character or end of input in a string"),
            }
        }
    }
}

/// Shortest round-trip digits, laid out as `serde_json` lays them out.
pub fn fmt_f64(v: f64) -> String {
    let e = format!("{v:e}");
    let (m, x) = e.split_once('e').unwrap();
    let (sign, m) = m.strip_prefix('-').map_or(("", m), |m| ("-", m));
    let mut d: String = m.chars().filter(|c| *c != '.').collect();
    // Two shortest candidates can be equally close; std rounds up, serde_json's formatter picks the even digit.
    let exact: String = format!("{:.40e}", v.abs()).chars().take_while(|c| *c != 'e').filter(|c| *c != '.').collect();
    if let Some((t, rest)) = exact.split_at_checked(d.len()) {
        if t != d && rest.starts_with('5') && rest[1..].bytes().all(|b| b == b'0') && (t.as_bytes()[t.len() - 1] - b'0') % 2 == 0
            && format!("{sign}{}.{}e{x}", &t[..1], &t[1..]).parse() == Ok(v) { d = t.to_owned() }
    }
    let point = x.parse::<i32>().unwrap() + 1; // digits before the decimal point
    let n = d.len() as i32;
    if v == 0.0 { format!("{sign}0.0") }
    else if n <= point && point <= 16 { format!("{sign}{d}{}.0", "0".repeat((point - n) as usize)) }
    else if 0 < point && point <= 16 { format!("{sign}{}.{}", &d[..point as usize], &d[point as usize..]) }
    else if -5 < point && point <= 0 { format!("{sign}0.{}{d}", "0".repeat(-point as usize)) }
    else if n == 1 { format!("{sign}{d}e{:+}", point - 1) }
    else { format!("{sign}{}.{}e{:+}", &d[..1], &d[1..], point - 1) }
}

pub fn quote(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"), '\r' => o.push_str("\\r"), '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"), '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 => { let _ = write!(o, "\\u{:04x}", c as u32); }
            c => o.push(c),
        }
    }
    o.push('"');
}

impl Value {
    /// `sep` is ", " / ": " for model text (production's Python-style rendering) or "," / ":" for compact JSON.
    pub fn render(&self, spaced: bool, o: &mut String) {
        let (comma, colon) = if spaced { (", ", ": ") } else { (",", ":") };
        match self {
            Value::Null => o.push_str("null"),
            Value::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
            Value::Num(n) => o.push_str(n),
            Value::Str(s) => quote(s, o),
            Value::Arr(a) => { o.push('['); for (i, v) in a.iter().enumerate() { if i > 0 { o.push_str(comma) } v.render(spaced, o) } o.push(']') }
            Value::Obj(m) => { o.push('{'); for (i, (k, v)) in m.iter().enumerate() { if i > 0 { o.push_str(comma) } quote(k, o); o.push_str(colon); v.render(spaced, o) } o.push('}') }
        }
    }
    /// Text as the model sees it: strings raw, everything else as spaced JSON.
    pub fn text(&self) -> String {
        if let Value::Str(s) = self { return s.clone() }
        let mut o = String::new(); self.render(true, &mut o); o
    }
    pub fn get(&self, k: &str) -> Option<&Value> { if let Value::Obj(m) = self { m.get(k) } else { None } }
}
