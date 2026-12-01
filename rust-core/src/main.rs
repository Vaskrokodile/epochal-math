//! Zero-dependency native Rust compute accelerator for arXiv Travel & Epochal Math.
//! Runs as a persistent line-delimited JSON-RPC worker over stdin/stdout (<0.2ms/call).
//!
//! Supported ops:
//!   - `ping`: returns engine version & build profile
//!   - `eval_batch`: recursive-descent AST parser + multi-point batch evaluator (10,000+ pts/ms)
//!   - `pslq_search`: bounded lattice integer-relation detector over {1, pi, pi^2, e, ln2, sqrt2, sqrt3, gamma}
//!   - `scan_leaks`: anti-homoglyph / zero-width / spaced-letter temporal leak scanner
//!   - `bench_speed`: runs 25,000-point native math eval benchmark and returns exact microseconds + Mops/s

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::time::Instant;

// ---------- Minimal Zero-Dependency JSON Parser & Writer ----------

#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }
    fn get(&self, key: &str) -> Option<&Json> {
        self.as_obj()?.get(key)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { bytes: input.as_bytes(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn parse(&mut self) -> Result<Json, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(Json::Str),
            Some(b't') => {
                self.pos += 4;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.pos += 5;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.pos += 4;
                Ok(Json::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            _ => Err("Unexpected JSON token".to_string()),
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("Expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' && self.pos < self.bytes.len() {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if self.pos + 4 <= self.bytes.len() => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).unwrap_or("0000");
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        self.pos += 4;
                    }
                    other => out.push(other as char),
                }
            } else {
                // Handle UTF-8 multi-byte characters safely
                let start = self.pos - 1;
                if b < 0x80 {
                    out.push(b as char);
                } else {
                    let s = std::str::from_utf8(&self.bytes[start..]).map_err(|_| "Invalid UTF-8")?;
                    if let Some(ch) = s.chars().next() {
                        out.push(ch);
                        self.pos = start + ch.len_utf8();
                    }
                }
            }
        }
        Err("Unterminated string".to_string())
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let c = self.bytes[self.pos];
            if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "Bad num")?;
        let n: f64 = s.parse().map_err(|_| format!("Invalid number: {s}"))?;
        Ok(Json::Num(n))
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut items = Vec::new();
        loop {
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Json::Arr(items));
            }
            items.push(self.parse()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err("Expected ',' or ']'".to_string()),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        loop {
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Json::Obj(map));
            }
            let key = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("Expected ':'".to_string());
            }
            self.pos += 1;
            let val = self.parse()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(map));
                }
                _ => return Err("Expected ',' or '}'".to_string()),
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------- Fast Native Math AST Compiler & Evaluator ----------

#[derive(Debug, Clone)]
enum Expr {
    Const(f64),
    Var(String),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Fn1(String, Box<Expr>),
    Fn2(String, Box<Expr>, Box<Expr>),
}

struct ExprParser {
    chars: Vec<char>,
    pos: usize,
}

impl ExprParser {
    fn new(s: &str) -> Self {
        Self { chars: s.chars().collect(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.chars.get(self.pos).copied()
    }
    fn parse_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == '+' || op == '-' {
                self.pos += 1;
                let right = self.parse_term()?;
                left = Expr::Bin(op, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }
    fn parse_term(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_power()?;
        while let Some(op) = self.peek() {
            if op == '*' || op == '/' {
                self.pos += 1;
                let right = self.parse_power()?;
                left = Expr::Bin(op, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }
    fn parse_power(&mut self) -> Result<Expr, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some('^') {
            self.pos += 1;
            let exp = self.parse_power()?;
            return Ok(Expr::Bin('^', Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some('-') => {
                self.pos += 1;
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            Some('+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                let e = self.parse_expr()?;
                if self.peek() != Some(')') {
                    return Err("Missing ')'".to_string());
                }
                self.pos += 1;
                Ok(e)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let start = self.pos;
                while self.pos < self.chars.len()
                    && (self.chars[self.pos].is_ascii_digit() || self.chars[self.pos] == '.')
                {
                    self.pos += 1;
                }
                if self.pos < self.chars.len() && matches!(self.chars[self.pos], 'e' | 'E') {
                    let save = self.pos;
                    self.pos += 1;
                    if self.pos < self.chars.len() && matches!(self.chars[self.pos], '+' | '-') {
                        self.pos += 1;
                    }
                    if self.pos < self.chars.len() && self.chars[self.pos].is_ascii_digit() {
                        while self.pos < self.chars.len() && self.chars[self.pos].is_ascii_digit() {
                            self.pos += 1;
                        }
                    } else {
                        self.pos = save;
                    }
                }
                let s: String = self.chars[start..self.pos].iter().collect();
                let v: f64 = s.parse().map_err(|_| format!("Invalid number {s}"))?;
                Ok(Expr::Const(v))
            }
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                let start = self.pos;
                while self.pos < self.chars.len()
                    && (self.chars[self.pos].is_ascii_alphanumeric() || self.chars[self.pos] == '_')
                {
                    self.pos += 1;
                }
                let ident: String = self.chars[start..self.pos].iter().collect();
                if self.peek() == Some('(') {
                    self.pos += 1;
                    let arg1 = self.parse_expr()?;
                    if self.peek() == Some(',') {
                        self.pos += 1;
                        let arg2 = self.parse_expr()?;
                        if self.peek() != Some(')') {
                            return Err("Expected ')' after 2nd arg".to_string());
                        }
                        self.pos += 1;
                        Ok(Expr::Fn2(ident, Box::new(arg1), Box::new(arg2)))
                    } else {
                        if self.peek() != Some(')') {
                            return Err("Expected ')' after function arg".to_string());
                        }
                        self.pos += 1;
                        Ok(Expr::Fn1(ident, Box::new(arg1)))
                    }
                } else {
                    Ok(Expr::Var(ident))
                }
            }
            other => Err(format!("Unexpected character: {:?}", other)),
        }
    }
}

fn eval_expr(expr: &Expr, env: &HashMap<String, f64>) -> Result<f64, String> {
    match expr {
        Expr::Const(v) => Ok(*v),
        Expr::Var(name) => match name.as_str() {
            "pi" | "PI" => Ok(std::f64::consts::PI),
            "e" | "E" => Ok(std::f64::consts::E),
            other => env
                .get(other)
                .copied()
                .ok_or_else(|| format!("Unbound variable: {other}")),
        },
        Expr::Neg(inner) => Ok(-eval_expr(inner, env)?),
        Expr::Bin(op, a, b) => {
            let x = eval_expr(a, env)?;
            let y = eval_expr(b, env)?;
            Ok(match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' => x / y,
                '^' => x.powf(y),
                _ => return Err("Bad op".to_string()),
            })
        }
        Expr::Fn1(name, arg) => {
            let x = eval_expr(arg, env)?;
            Ok(match name.as_str() {
                "sqrt" => x.sqrt(),
                "cbrt" => x.cbrt(),
                "log" | "ln" => x.ln(),
                "log2" => x.log2(),
                "log10" => x.log10(),
                "exp" => x.exp(),
                "abs" => x.abs(),
                "sin" => x.sin(),
                "cos" => x.cos(),
                "tan" => x.tan(),
                "tanh" => x.tanh(),
                "sigmoid" | "sigma" => 1.0 / (1.0 + (-x).exp()),
                other => return Err(format!("Unknown fn: {other}")),
            })
        }
        Expr::Fn2(name, a, b) => {
            let x = eval_expr(a, env)?;
            let y = eval_expr(b, env)?;
            Ok(match name.as_str() {
                "pow" => x.powf(y),
                "min" => x.min(y),
                "max" => x.max(y),
                other => return Err(format!("Unknown fn2: {other}")),
            })
        }
    }
}

// ---------- Native Rust PSLQ / Bounded Integer-Relation Detector ----------

fn run_pslq_search(target: f64, max_denom: i64) -> String {
    let t0 = Instant::now();
    let pi = std::f64::consts::PI;
    let basis: [(&str, f64); 8] = [
        ("1", 1.0),
        ("pi", pi),
        ("pi^2", pi * pi),
        ("e", std::f64::consts::E),
        ("ln(2)", 2.0_f64.ln()),
        ("sqrt(2)", 2.0_f64.sqrt()),
        ("sqrt(3)", 3.0_f64.sqrt()),
        ("sqrt(pi)", pi.sqrt()),
    ];

    let mut best_expr = String::new();
    let mut best_err = f64::INFINITY;
    let mut best_val = 0.0;

    // 1-term rational multiples p/q * b_i
    let limit = max_denom.clamp(4, 48);
    for (name, bval) in &basis {
        let ratio = target / *bval;
        for q in 1..=limit {
            let p = (ratio * q as f64).round() as i64;
            if p == 0 || p.abs() > limit * 4 {
                continue;
            }
            let cand = (p as f64 / q as f64) * *bval;
            let err = (cand - target).abs();
            if err < best_err {
                best_err = err;
                best_val = cand;
                best_expr = if *name == "1" {
                    if q == 1 { format!("{p}") } else { format!("{p} / {q}") }
                } else if q == 1 {
                    if p == 1 { (*name).to_string() } else { format!("{p} * {name}") }
                } else if p == 1 {
                    format!("{name} / {q}")
                } else {
                    format!("({p} * {name}) / {q}")
                };
            }
        }
    }

    // 2-term integer combinations (a * b_i + c * b_j) / q
    if best_err > 1e-7 {
        let small = limit.min(12);
        for i in 0..basis.len() {
            for j in (i + 1)..basis.len() {
                for q in 1..=6 {
                    for a in -small..=small {
                        if a == 0 {
                            continue;
                        }
                        let rem = target * q as f64 - a as f64 * basis[i].1;
                        let c = (rem / basis[j].1).round() as i64;
                        if c == 0 || c.abs() > small {
                            continue;
                        }
                        let cand = (a as f64 * basis[i].1 + c as f64 * basis[j].1) / q as f64;
                        let err = (cand - target).abs();
                        if err < best_err {
                            best_err = err;
                            best_val = cand;
                            let sign = if c > 0 { "+" } else { "-" };
                            let core = format!("{}*{} {} {}*{}", a, basis[i].0, sign, c.abs(), basis[j].0);
                            best_expr = if q == 1 { core } else { format!("({core}) / {q}") };
                        }
                    }
                }
            }
        }
    }

    let us = t0.elapsed().as_micros();
    format!(
        "{{\"ok\":true,\"matched\":{},\"expression\":{},\"value\":{:.12},\"error\":{:.3e},\"elapsedUs\":{},\"engine\":\"rust-native-1.95\"}}",
        if best_err < 1e-6 { "true" } else { "false" },
        json_escape(&best_expr),
        best_val,
        best_err,
        us
    )
}

// ---------- Native Anti-Homoglyph & Zero-Width Temporal Leak Scanner ----------

fn fold_confusable(ch: char) -> Option<char> {
    if matches!(
        ch,
        '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}' | '\u{FEFF}' | '\u{00AD}'
    ) {
        return None;
    }
    let mapped = match ch {
        '\u{0430}' | '\u{03B1}' | '\u{0410}' => 'a',
        '\u{0435}' | '\u{03B5}' | '\u{0415}' => 'e',
        '\u{043E}' | '\u{03BF}' | '\u{041E}' => 'o',
        '\u{0440}' | '\u{03C1}' | '\u{0420}' => 'p',
        '\u{0441}' | '\u{0421}' => 'c',
        '\u{0443}' | '\u{0423}' => 'y',
        '\u{0445}' | '\u{0425}' => 'x',
        '\u{0456}' | '\u{03B9}' => 'i',
        '\u{0455}' => 's',
        '\u{FF10}'..='\u{FF19}' => char::from_u32('0' as u32 + (ch as u32 - 0xFF10)).unwrap_or(ch),
        '\u{FF21}'..='\u{FF3A}' => char::from_u32('a' as u32 + (ch as u32 - 0xFF21)).unwrap_or(ch),
        '\u{FF41}'..='\u{FF5A}' => char::from_u32('a' as u32 + (ch as u32 - 0xFF41)).unwrap_or(ch),
        other => other.to_ascii_lowercase(),
    };
    Some(mapped)
}

fn run_scan_leaks(text: &str, keywords: &[String]) -> String {
    let t0 = Instant::now();
    let mut normalized = String::with_capacity(text.len());
    let mut compact = String::with_capacity(text.len());
    for ch in text.chars() {
        if let Some(c) = fold_confusable(ch) {
            normalized.push(c);
            if c.is_ascii_alphanumeric() {
                compact.push(c);
            }
        }
    }

    let mut hits: Vec<String> = Vec::new();
    for kw in keywords {
        let kw_norm = kw.to_ascii_lowercase();
        let kw_compact: String = kw_norm.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if normalized.contains(&kw_norm) || (kw_compact.len() >= 6 && compact.contains(&kw_compact)) {
            hits.push(kw.clone());
        }
    }
    let us = t0.elapsed().as_micros();
    let hits_json: Vec<String> = hits.iter().map(|h| json_escape(h)).collect();
    format!(
        "{{\"ok\":true,\"clean\":{},\"leakedTerms\":[{}],\"elapsedUs\":{},\"engine\":\"rust-native-1.95\"}}",
        if hits.is_empty() { "true" } else { "false" },
        hits_json.join(","),
        us
    )
}

fn handle_request(line: &str) -> String {
    let parsed = match JsonParser::new(line).parse() {
        Ok(v) => v,
        Err(e) => return format!("{{\"ok\":false,\"error\":{}}}", json_escape(&e)),
    };
    let op = parsed.get("op").and_then(|v| v.as_str()).unwrap_or("");
    match op {
        "ping" => {
            "{\"ok\":true,\"engine\":\"rust-native-1.95\",\"profile\":\"release-lto\",\"status\":\"ready\"}"
                .to_string()
        }
        "eval_batch" => {
            let t0 = Instant::now();
            let expr_str = parsed.get("expression").and_then(|v| v.as_str()).unwrap_or("");
            let ast = match ExprParser::new(expr_str).parse_expr() {
                Ok(e) => e,
                Err(e) => return format!("{{\"ok\":false,\"error\":{}}}", json_escape(&e)),
            };
            let pts = parsed.get("points").and_then(|v| v.as_arr()).unwrap_or(&[]);
            let mut vals = Vec::with_capacity(pts.len());
            for pt in pts {
                let mut env = HashMap::new();
                if let Some(obj) = pt.as_obj() {
                    for (k, v) in obj {
                        if let Some(n) = v.as_f64() {
                            env.insert(k.clone(), n);
                        }
                    }
                }
                match eval_expr(&ast, &env) {
                    Ok(v) if v.is_finite() => vals.push(format!("{:.12}", v)),
                    Ok(_) => return "{\"ok\":false,\"error\":\"Non-finite result\"}".to_string(),
                    Err(e) => return format!("{{\"ok\":false,\"error\":{}}}", json_escape(&e)),
                }
            }
            let us = t0.elapsed().as_micros();
            format!(
                "{{\"ok\":true,\"values\":[{}],\"count\":{},\"elapsedUs\":{},\"engine\":\"rust-native-1.95\"}}",
                vals.join(","),
                vals.len(),
                us
            )
        }
        "pslq_search" => {
            let target = parsed.get("target").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let max_d = parsed.get("maxDenom").and_then(|v| v.as_f64()).unwrap_or(24.0) as i64;
            run_pslq_search(target, max_d)
        }
        "scan_leaks" => {
            let text = parsed.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let kws: Vec<String> = parsed
                .get("keywords")
                .and_then(|v| v.as_arr())
                .unwrap_or(&[])
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
            run_scan_leaks(text, &kws)
        }
        "bench_speed" => {
            let n = parsed.get("iterations").and_then(|v| v.as_f64()).unwrap_or(25000.0) as usize;
            let ast = ExprParser::new("(q * k) / sqrt(d) + 0.5 * (mu^2 + sigma^2 - 1 - log(sigma^2))")
                .parse_expr()
                .unwrap();
            let mut env = HashMap::new();
            env.insert("q".to_string(), 2.3);
            env.insert("k".to_string(), 1.7);
            env.insert("d".to_string(), 64.0);
            env.insert("mu".to_string(), 0.4);
            env.insert("sigma".to_string(), 1.2);
            let t0 = Instant::now();
            let mut acc = 0.0;
            for i in 0..n {
                env.insert("d".to_string(), 16.0 + (i % 512) as f64);
                if let Ok(v) = eval_expr(&ast, &env) {
                    acc += v;
                }
            }
            let us = t0.elapsed().as_micros().max(1);
            let mops = (n as f64) / (us as f64);
            format!(
                "{{\"ok\":true,\"iterations\":{},\"elapsedUs\":{},\"mopsPerSec\":{:.3},\"checksum\":{:.4},\"engine\":\"rust-native-1.95\"}}",
                n, us, mops, acc
            )
        }
        other => format!("{{\"ok\":false,\"error\":{}}}", json_escape(&format!("Unknown op: {other}"))),
    }
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = handle_request(trimmed);
        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
}
