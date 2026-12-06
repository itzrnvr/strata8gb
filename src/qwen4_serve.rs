//! Qwen4 server mode (issue 81): `strata8gb --qwen4 <model.gguf> --serve [--host H] [--port P] [--api-key K]`.
//! OpenAI-compatible endpoints: GET /health (also /v1/kv/status), GET /v1/models, POST /v1/chat/completions (SSE when
//! "stream": true) and POST /v1/completions (raw prompt).
//! One model, one request at a time: a listener thread answers health/model queries at once and hands chat requests
//! to the thread that owns the model. Each request starts from a fresh state (no prefix reuse across requests).

use crate::json::{self, Val};
use crate::qwen4::Model;
use crate::tok::Tokenizer;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MODEL_ID: &str = "qwen4-35b-a3b";

struct Req {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

/// Engine facts for the Studio status panel (its EngineKv fields).
pub struct Info {
    pub kv_format: String,
    pub kv_vram_bytes: u64,
    pub kv_host_bytes: u64,
    pub expert_slots: usize,
    pub total_experts: usize,
}

struct Shared {
    drafts: AtomicU64,
    accepted: AtomicU64,
    busy: AtomicBool,
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    last_pos: AtomicU64, // tokens in the last conversation (prompt + reply)
    last: std::sync::Mutex<String>, // last request's timing line
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn read_req(s: &mut TcpStream) -> Result<Option<Req>, String> {
    let mut head = Vec::with_capacity(2048);
    let mut tmp = [0u8; 4096];
    let end;
    loop {
        let n = s.read(&mut tmp).map_err(|e| format!("read: {}", e))?;
        if n == 0 {
            return if head.is_empty() { Ok(None) } else { Err("EOF in headers".into()) };
        }
        head.extend_from_slice(&tmp[..n]);
        if let Some(p) = head.windows(4).position(|w| w == b"\r\n\r\n") {
            end = p;
            break;
        }
        if head.len() > 65536 {
            return Err("headers too large".into());
        }
    }
    let hs = std::str::from_utf8(&head[..end]).map_err(|_| "bad header encoding")?;
    let mut lines = hs.split("\r\n");
    let mut rl = lines.next().ok_or("no request line")?.split_whitespace();
    let method = rl.next().ok_or("no method")?.to_ascii_uppercase();
    let target = rl.next().ok_or("no path")?;
    let path = target.split('?').next().unwrap_or(target).to_string();
    let mut headers = HashMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let len: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    if len > (64 << 20) {
        return Err("body too large".into());
    }
    let mut body = head[end + 4..].to_vec();
    body.truncate(len);
    while body.len() < len {
        let mut chunk = vec![0u8; (len - body.len()).min(65536)];
        let n = s.read(&mut chunk).map_err(|e| format!("read body: {}", e))?;
        if n == 0 {
            return Err("EOF in body".into());
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Ok(Some(Req { method, path, headers, body }))
}

fn respond(s: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let h = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        status, ctype, body.len()
    );
    let _ = s.write_all(h.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

fn respond_json(s: &mut TcpStream, status: &str, v: &Val) {
    let mut out = String::new();
    json::write_compact(v, false, &mut out);
    respond(s, status, "application/json; charset=utf-8", out.as_bytes());
}

fn respond_err(s: &mut TcpStream, status: &str, msg: &str) {
    respond_json(s, status, &obj(vec![("error", obj(vec![("message", Val::Str(msg.into())), ("type", Val::Str("invalid_request_error".into()))]))]));
}

fn obj(f: Vec<(&str, Val)>) -> Val {
    Val::Obj(f.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn sse(s: &mut TcpStream, v: &Val) -> bool {
    let mut out = String::from("data: ");
    json::write_compact(v, false, &mut out);
    out.push_str("\n\n");
    s.write_all(out.as_bytes()).is_ok() && s.flush().is_ok()
}

fn content_text(v: Option<&Val>) -> String {
    match v {
        Some(Val::Str(t)) => t.clone(),
        Some(Val::Arr(parts)) => parts
            .iter()
            .filter_map(|p| match p {
                Val::Str(t) => Some(t.clone()),
                _ if p.get("type").and_then(|t| t.as_str()) == Some("text") => p.get("text").and_then(|t| t.as_str()).map(|t| t.to_string()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// The model's chat template (GGUF tokenizer.chat_template), text-only: the reasoning-effort system line, then the
/// turns; assistant turns carry `<think>` (closed at once when the effort is off). Ends with the generation prompt.
fn render(msgs: &[Val], effort: &str) -> String {
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", effort);
    for m in msgs {
        let role = match m.get("role").and_then(|r| r.as_str()).unwrap_or("user") {
            "developer" => "system",
            r => r,
        };
        let content = content_text(m.get("content"));
        match role {
            "system" | "user" => out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content)),
            "assistant" => {
                let reasoning = content_text(m.get("reasoning_content").or_else(|| m.get("reasoning")));
                let reasoning = reasoning.trim();
                out.push_str("<|im_start|>assistant\n<think>");
                if !(effort == "off" && reasoning.is_empty()) {
                    out.push_str(reasoning);
                }
                out.push_str("</think>");
                out.push_str(content.trim());
                out.push_str("<|im_end|>\n");
            }
            "tool" => out.push_str(&format!("<|im_start|>tool\n{}<|im_end|>\n", content)),
            _ => {}
        }
    }
    out.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        out.push_str("</think>");
    }
    out
}

fn chat_effort(req: &Val) -> Result<String, String> {
    let kw = req.get("chat_template_kwargs");
    let enable = req.get("enable_thinking").or_else(|| kw.and_then(|k| k.get("enable_thinking"))).and_then(|v| v.as_bool());
    let effort = req.get("reasoning_effort").or_else(|| kw.and_then(|k| k.get("reasoning_effort"))).and_then(|v| v.as_str()).map(|s| s.to_string());
    if let Some(e) = effort.as_deref() {
        if !matches!(e, "xhigh" | "high" | "low" | "off") {
            return Err(format!("reasoning_effort {}: use xhigh, high, low or off", e));
        }
    }
    // default: thinking off (fast answers); "enable_thinking": true or a reasoning_effort turns it on
    Ok(match (enable, effort) {
        (Some(false), _) => "off".to_string(),
        (Some(true), Some(e)) if e != "off" => e,
        (Some(true), _) => "high".to_string(),
        (None, Some(e)) => e,
        (None, None) => "off".to_string(),
    })
}

/// Split the generated text into reasoning (before `</think>`) and answer, as it streams.
struct Splitter {
    thinking: bool,
    pending: String,
}

impl Splitter {
    /// returns (reasoning delta, content delta)
    fn push(&mut self, s: &str) -> (String, String) {
        if !self.thinking {
            return (String::new(), s.to_string());
        }
        self.pending.push_str(s);
        if let Some(i) = self.pending.find("</think>") {
            let r = self.pending[..i].to_string();
            let c = self.pending[i + 8..].trim_start_matches('\n').to_string();
            self.pending.clear();
            self.thinking = false;
            return (r, c);
        }
        // hold back a possible partial tag
        let n = self.pending.len();
        let keep = (1..8).rev().find(|&k| n >= k && self.pending.is_char_boundary(n - k) && "</think>".starts_with(&self.pending[n - k..])).unwrap_or(0);
        let cut = n - keep;
        if !self.pending.is_char_boundary(cut) {
            return (String::new(), String::new());
        }
        let r = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        (r, String::new())
    }
}

/// `raw`: POST /v1/completions (the prompt as given, a text_completion reply); otherwise chat.
fn handle_chat(model: &Model<'_>, tok: &Tokenizer, s: &mut TcpStream, body: &[u8], max_ctx: usize, use_mtp: bool, chunk: usize, sh: &Shared, raw: bool) {
    let req = match std::str::from_utf8(body).map_err(|_| "body is not UTF-8".to_string()).and_then(json::parse) {
        Ok(v) => v,
        Err(e) => return respond_err(s, "400 Bad Request", &e),
    };
    let (text, effort) = if raw {
        match req.get("prompt").and_then(|p| p.as_str()) {
            Some(p) if !p.is_empty() => (p.to_string(), "off".to_string()),
            _ => return respond_err(s, "400 Bad Request", "missing 'prompt'"),
        }
    } else {
        let msgs = match req.get("messages").and_then(|m| m.as_arr()) {
            Some(m) if !m.is_empty() => m.to_vec(),
            _ => return respond_err(s, "400 Bad Request", "missing 'messages'"),
        };
        let effort = match chat_effort(&req) {
            Ok(e) => e,
            Err(e) => return respond_err(s, "400 Bad Request", &e),
        };
        (render(&msgs, &effort), effort)
    };
    let max_new = req.get("max_completion_tokens").or_else(|| req.get("max_tokens")).and_then(|v| v.as_i64()).unwrap_or(1024).max(1) as usize;
    let temp = req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let top_p = req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
    let seed = req.get("seed").and_then(|v| v.as_i64()).unwrap_or(42) as u64;
    // issue #96: the sampling controls of this request. Every default is the pre-change sampler, so a request that
    // sets none of them gets the same tokens for the same seed.
    let top_k = req.get("top_k").and_then(|v| v.as_i64()).unwrap_or(20).max(1) as usize;
    let min_p = req.get("min_p").and_then(|v| v.as_f64()).unwrap_or(0.0).clamp(0.0, 1.0) as f32;
    let repeat_penalty = req.get("repeat_penalty").or_else(|| req.get("repetition_penalty")).and_then(|v| v.as_f64()).unwrap_or(1.0);
    let repeat_penalty = if repeat_penalty > 0.0 && repeat_penalty.is_finite() { repeat_penalty as f32 } else { 1.0 };
    let presence_penalty = req.get("presence_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let frequency_penalty = req.get("frequency_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let sp = crate::qwen4::Sampling { temp, top_k, top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty };
    // the server's --mtp is the default; a request's "mtp" overrides it for this request only
    let use_mtp = req.get("mtp").and_then(|v| v.as_bool()).unwrap_or(use_mtp);
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let ids = match tok.encode(&text, true) {
        Ok(v) => v,
        Err(e) => return respond_err(s, "400 Bad Request", &format!("tokenizer: {}", e)),
    };
    if ids.len() + 2 >= max_ctx {
        return respond_err(s, "400 Bad Request", &format!("prompt of {} tokens does not fit the {}-token context", ids.len(), max_ctx));
    }
    let max_new = max_new.min(max_ctx - ids.len() - 2);
    let n = sh.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let id = format!("chatcmpl-qwen4-{}", n);
    let created = now_unix();
    let stop = [tok.eos_id, tok.eot_id, 248044];
    let chunk_val = |delta: Val, finish: Val| {
        if raw {
            let text = delta.get("content").cloned().unwrap_or(Val::Str(String::new()));
            return obj(vec![
                ("id", Val::Str(id.clone())),
                ("object", Val::Str("text_completion".into())),
                ("created", Val::Num(created as f64)),
                ("model", Val::Str(MODEL_ID.into())),
                ("choices", Val::Arr(vec![obj(vec![("index", Val::Num(0.0)), ("text", text), ("finish_reason", finish)])])),
            ]);
        }
        obj(vec![
            ("id", Val::Str(id.clone())),
            ("object", Val::Str("chat.completion.chunk".into())),
            ("created", Val::Num(created as f64)),
            ("model", Val::Str(MODEL_ID.into())),
            ("choices", Val::Arr(vec![obj(vec![("index", Val::Num(0.0)), ("delta", delta), ("finish_reason", finish)])])),
        ])
    };
    if stream {
        let h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if s.write_all(h.as_bytes()).is_err() {
            return;
        }
        sse(s, &chunk_val(obj(vec![("role", Val::Str("assistant".into()))]), Val::Null));
    }
    let mut split = Splitter { thinking: effort != "off", pending: String::new() };
    let (mut bytes, mut done_bytes) = (Vec::<u8>::new(), 0usize);
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut alive = true;
    let mut on_tok = |t: i32| -> bool {
        bytes.extend(tok.token_bytes(t));
        let valid = match std::str::from_utf8(&bytes[done_bytes..]) { Ok(x) => x.len(), Err(e) => e.valid_up_to() };
        if valid == 0 {
            return true;
        }
        let piece = String::from_utf8_lossy(&bytes[done_bytes..done_bytes + valid]).to_string();
        done_bytes += valid;
        let (r, c) = split.push(&piece);
        reasoning.push_str(&r);
        content.push_str(&c);
        if stream {
            let mut d = Vec::new();
            if !r.is_empty() { d.push(("reasoning_content", Val::Str(r))); }
            if !c.is_empty() { d.push(("content", Val::Str(c))); }
            if !d.is_empty() && !sse(s, &chunk_val(obj(d), Val::Null)) {
                alive = false;
            }
        }
        alive
    };
    sh.busy.store(true, Ordering::Relaxed);
    let res = model.serve_generate(&ids, max_new, &sp, seed, use_mtp, chunk, &stop, &mut on_tok);
    sh.busy.store(false, Ordering::Relaxed);
    let (np, ng, pf, dt, acc, dr) = match res {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[qwen4-serve] request {} failed: {}", n, e);
            if stream {
                let _ = sse(s, &obj(vec![("error", obj(vec![("message", Val::Str(e))]))]));
                let _ = s.write_all(b"data: [DONE]\n\n");
            } else {
                respond_err(s, "500 Internal Server Error", &e);
            }
            return;
        }
    };
    // a reasoning run that never closed its tag
    if split.thinking && !split.pending.is_empty() {
        reasoning.push_str(&split.pending);
        if stream {
            sse(s, &chunk_val(obj(vec![("reasoning_content", Val::Str(split.pending.clone()))]), Val::Null));
        }
    }
    sh.prompt_tokens.fetch_add(np as u64, Ordering::Relaxed);
    sh.completion_tokens.fetch_add(ng as u64, Ordering::Relaxed);
    sh.last_pos.store((np + ng) as u64, Ordering::Relaxed);
    sh.drafts.fetch_add(dr as u64, Ordering::Relaxed);
    sh.accepted.fetch_add(acc as u64, Ordering::Relaxed);
    let finish = if ng >= max_new { "length" } else { "stop" };
    let line = format!(
        "request {}: prompt {} tok, prefill {:.2}s ({:.0} tok/s); {} tok in {:.2}s ({:.1} tok/s){}",
        n, np, pf, np as f32 / pf.max(1e-6), ng, dt, ng as f32 / dt.max(1e-6),
        if dr > 0 { format!("; MTP {}/{} drafts accepted", acc, dr) } else { String::new() }
    );
    eprintln!("[qwen4-serve] {}", line);
    *sh.last.lock().unwrap() = line;
    let usage = obj(vec![
        ("prompt_tokens", Val::Num(np as f64)),
        ("completion_tokens", Val::Num(ng as f64)),
        ("total_tokens", Val::Num((np + ng) as f64)),
        ("prefill_seconds", Val::Num(pf as f64)),
        ("decode_seconds", Val::Num(dt as f64)),
        ("decode_tokens_per_second", Val::Num((ng as f32 / dt.max(1e-6)) as f64)),
        ("prefill_tokens_per_second", Val::Num((np as f32 / pf.max(1e-6)) as f64)),
    ]);
    let timings = obj(vec![
        ("prefill_ms", Val::Num(pf as f64 * 1e3)),
        ("decode_ms", Val::Num(dt as f64 * 1e3)),
        ("dflash2_drafted", Val::Num(dr as f64)),
        ("dflash2_accepted", Val::Num(acc as f64)),
    ]);
    if stream {
        let mut last = chunk_val(obj(vec![]), Val::Str(finish.into()));
        if let Val::Obj(f) = &mut last {
            f.push(("usage".into(), usage));
            f.push(("timings".into(), timings));
        }
        sse(s, &last);
        let _ = s.write_all(b"data: [DONE]\n\n");
        let _ = s.flush();
    } else {
        if raw {
            let v = obj(vec![
                ("id", Val::Str(id.clone())),
                ("object", Val::Str("text_completion".into())),
                ("created", Val::Num(created as f64)),
                ("model", Val::Str(MODEL_ID.into())),
                ("choices", Val::Arr(vec![obj(vec![("index", Val::Num(0.0)), ("text", Val::Str(content)), ("finish_reason", Val::Str(finish.into()))])])),
                ("usage", usage),
                ("timings", timings),
            ]);
            return respond_json(s, "200 OK", &v);
        }
        let mut message = vec![("role", Val::Str("assistant".into())), ("content", Val::Str(content))];
        if !reasoning.is_empty() {
            message.push(("reasoning_content", Val::Str(reasoning)));
        }
        let v = obj(vec![
            ("id", Val::Str(id.clone())),
            ("object", Val::Str("chat.completion".into())),
            ("created", Val::Num(created as f64)),
            ("model", Val::Str(MODEL_ID.into())),
            ("choices", Val::Arr(vec![obj(vec![("index", Val::Num(0.0)), ("message", obj(message)), ("finish_reason", Val::Str(finish.into()))])])),
            ("usage", usage),
            ("timings", timings),
        ]);
        respond_json(s, "200 OK", &v);
    }
}

pub fn run(model: &Model<'_>, tok: &Tokenizer, host: &str, port: u16, api_key: &str, max_ctx: usize, use_mtp: bool, chunk: usize, info: Info) -> Result<(), String> {
    let loopback = matches!(host, "127.0.0.1" | "localhost" | "::1");
    if !loopback && api_key.is_empty() {
        return Err("refusing to bind a non-loopback host without --api-key".into());
    }
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let sh = Arc::new(Shared {
        drafts: AtomicU64::new(0),
        accepted: AtomicU64::new(0),
        busy: AtomicBool::new(false),
        requests: AtomicU64::new(0),
        prompt_tokens: AtomicU64::new(0),
        completion_tokens: AtomicU64::new(0),
        last_pos: AtomicU64::new(0),
        last: std::sync::Mutex::new(String::new()),
    });
    let (tx, rx) = mpsc::channel::<(TcpStream, Vec<u8>, bool)>();
    let key = api_key.to_string();
    let sh2 = Arc::clone(&sh);
    let started = now_unix();
    std::thread::Builder::new().name("qwen4-http".into()).spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut s) = conn else { continue };
            let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
            let req = match read_req(&mut s) {
                Ok(Some(r)) => r,
                Ok(None) => continue,
                Err(e) => { respond_err(&mut s, "400 Bad Request", &e); continue; }
            };
            if req.method == "OPTIONS" {
                respond(&mut s, "204 No Content", "text/plain", b"");
                continue;
            }
            if !key.is_empty() && req.headers.get("authorization").map(|v| v.as_str()) != Some(&format!("Bearer {}", key)) {
                respond_err(&mut s, "401 Unauthorized", "invalid or missing bearer token");
                continue;
            }
            match (req.method.as_str(), req.path.as_str()) {
                // /v1/kv/status: the Studio proxy's liveness probe; the fields of its status panel (EngineKv). This server
                // keeps no checkpoints or parked sessions and reuses no prefix; MTP drafts fill the draft-model fields.
                ("GET", "/health") | ("GET", "/v1/kv/status") => {
                    let n = |x: u64| Val::Num(x as f64);
                    let pos = sh2.last_pos.load(Ordering::Relaxed);
                    let v = obj(vec![
                        ("status", Val::Str("ok".into())),
                        ("model", Val::Str(MODEL_ID.into())),
                        ("busy", Val::Bool(sh2.busy.load(Ordering::Relaxed))),
                        ("pos", n(pos)),
                        ("max_context", n(max_ctx as u64)),
                        ("kv_format", Val::Str(info.kv_format.clone())),
                        ("kv_vram_bytes", n(info.kv_vram_bytes)),
                        ("kv_host_bytes", n(info.kv_host_bytes)),
                        ("zha_enabled", Val::Bool(false)),
                        ("zha_chunks_built", n(0)),
                        ("session_reuse", Val::Bool(false)),
                        ("active_tokens", n(pos)),
                        ("checkpoints", Val::Arr(vec![])),
                        ("parked_sessions", Val::Arr(vec![])),
                        ("park_budget_bytes", n(0)),
                        ("prefix_hits", n(0)),
                        ("prefix_tokens_saved", n(0)),
                        ("moe_gpu_slots", n(info.expert_slots as u64)),
                        ("moe_total_experts", n(info.total_experts as u64)),
                        ("moe_swaps", n(0)),
                        ("free_vram_bytes", n(0)),
                        ("dflash2_enabled", Val::Bool(use_mtp)),
                        ("dflash2_vram_bytes", n(0)),
                        ("dflash2_drafts", n(sh2.drafts.load(Ordering::Relaxed))),
                        ("dflash2_accepted", n(sh2.accepted.load(Ordering::Relaxed))),
                        ("dflash2_rounds", n(sh2.drafts.load(Ordering::Relaxed))),
                        ("mtp", Val::Bool(use_mtp)),
                        ("requests", n(sh2.requests.load(Ordering::Relaxed))),
                        ("total_prompt_tokens", n(sh2.prompt_tokens.load(Ordering::Relaxed))),
                        ("total_completion_tokens", n(sh2.completion_tokens.load(Ordering::Relaxed))),
                        ("last_request", Val::Str(sh2.last.lock().unwrap().clone())),
                    ]);
                    respond_json(&mut s, "200 OK", &v);
                }
                ("GET", "/v1/models") => {
                    let m = obj(vec![
                        ("id", Val::Str(MODEL_ID.into())),
                        ("object", Val::Str("model".into())),
                        ("created", Val::Num(started as f64)),
                        ("owned_by", Val::Str("strata8gb".into())),
                        ("max_model_len", Val::Num(max_ctx as f64)),
                    ]);
                    respond_json(&mut s, "200 OK", &obj(vec![("object", Val::Str("list".into())), ("data", Val::Arr(vec![m]))]));
                }
                ("POST", "/v1/chat/completions") => {
                    if tx.send((s, req.body, false)).is_err() {
                        break;
                    }
                }
                ("POST", "/v1/completions") => {
                    if tx.send((s, req.body, true)).is_err() {
                        break;
                    }
                }
                _ => respond_err(&mut s, "404 Not Found", &format!("no route for {} {}", req.method, req.path)),
            }
        }
    }).map_err(|e| e.to_string())?;
    eprintln!("[qwen4-serve] listening on http://{} ({} tokens of context, MTP {}, auth {})", addr, max_ctx, if use_mtp { "on" } else { "off" }, if api_key.is_empty() { "off" } else { "bearer" });
    for (mut s, body, raw) in rx {
        let _ = s.set_read_timeout(None);
        handle_chat(model, tok, &mut s, &body, max_ctx, use_mtp, chunk, &sh, raw);
    }
    Ok(())
}
