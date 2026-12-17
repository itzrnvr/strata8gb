//! Qwen4 server mode (issue 81): `strata8gb --qwen4 <model.gguf> --serve [--host H] [--port P] [--api-key K]`.
//! OpenAI-compatible endpoints: GET /health (also /v1/kv/status), GET /v1/models, POST /v1/chat/completions (SSE when
//! "stream": true) and POST /v1/completions (raw prompt). Since issue #103 also the Anthropic Messages API:
//! POST /v1/messages (SSE when "stream": true), POST /v1/messages/count_tokens, an Anthropic-shaped GET /v1/models when
//! the request carries `anthropic-version`, and `x-api-key` next to the bearer token. Since issue #106 the thinking
//! controls, the usage objects and the stream frames of both APIs follow DeepSeek's documented format; the request and
//! response shapes and the defaults are described in `docs/qwen4-api-format.md`.
//! One model, one request at a time: a listener thread answers health/model queries at once and hands chat requests
//! to the thread that owns the model. Each request starts from a fresh state (no prefix reuse across requests).
//! The logic of both APIs (the template, the scanner, the request/response shapes) lives in `src/qwen4_api.rs`.
//! Disk prompt cache (opt-in): `QWEN4_KV_DISK_DIR` unset = off, zero behaviour change. `QWEN4_KV_DISK_GB` is the
//! budget in GiB (default 16). With the env set, a chat/messages/completions request looks its token chain up in the
//! store (`crate::kvstore`) before prefill and logs hit/miss. Phase 1: `serve_generate` owns its `State` internally,
//! so a hit still runs the full prefill below; the restore/save helpers (`kv_try_restore`, `kv_save_prompt`) are
//! complete against the engine's public cache API and plug into the prompt-end seam inside `serve_generate`.

use crate::json::{self, Val};
use crate::qwen4::Model;
use crate::qwen4_api as api;
use crate::tok::Tokenizer;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODEL_ID: &str = "qwen4-35b-a3b";

/// Which endpoint a request body came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Job {
    Raw,
    Chat,
    Messages,
    CountTokens,
    KvFlush,
}

impl Job {
    fn anthropic(self) -> bool {
        matches!(self, Job::Messages | Job::CountTokens)
    }
}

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
    /// Memory accounting at load (honest allocation sizes; see the Info build in qwen4.rs).
    pub dense_vram_bytes: u64,
    pub expert_cache_vram_bytes: u64,
    pub kv_vram_cells: u64,
    pub indexer_vram_bytes: u64,
    pub workspace_vram_bytes: u64,
    pub locked_expert_bytes: u64,
    pub prefault_bytes: u64,
    pub host_kv_capacity_bytes: u64,
    /// Internal: cells the pinned host K/V stores hold at first, and their all-layers bytes a cell.
    /// The status handler grows cells from the live position exactly as Model::kv_grow does, so the
    /// "now" host KV figures track the context without the HTTP thread touching the model.
    pub host_kv_first_cells: u64,
    pub host_kv_per_cell_bytes: u64,
    pub pf_stage_bytes: u64,
    pub ple_cache_bytes: u64,
    pub vram_limit_bytes: u64,
    pub ram_limit_bytes: u64,
    pub ram_keep_free_bytes: u64,
    pub idle_ram_release_s: u64,
}

struct Shared {
    drafts: AtomicU64,
    proposals: AtomicU64,
    verify_steps: AtomicU64,
    accepted: AtomicU64,
    busy: AtomicBool,
    phase: AtomicU8, // 0 = idle, 1 = prefill, 2 = decode
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    decode_pos: AtomicU64, // generated tokens in the active request
    decode_tok_s_x10: AtomicU64,
    last_pos: AtomicU64, // tokens in the last conversation (prompt + reply)
    last: std::sync::Mutex<String>, // last request's timing line
    /// The assistant turns this process produced with thinking on, a non-empty reasoning and no tool call (issue
    /// #115, section A): the request builders refuse a turn of theirs whose reasoning is dropped, by its key.
    remembered: std::sync::Mutex<api::Remembered>,
    kv_disk_entries: AtomicU64,
    kv_disk_bytes: AtomicU64,
    kv_disk_budget_bytes: u64,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Minimum prompt/turn tokens before saving to SSD (`QWEN4_KV_DISK_MIN_TOKENS`, default 2048).
fn kv_disk_min_tokens() -> usize {
    std::env::var("QWEN4_KV_DISK_MIN_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048)
}

fn refresh_kv_disk_stats(sh: &Shared, store: &crate::kvstore::Store) {
    let (cnt, bytes) = store.stats();
    sh.kv_disk_entries.store(cnt as u64, Ordering::Relaxed);
    sh.kv_disk_bytes.store(bytes, Ordering::Relaxed);
}

/// The disk prompt-cache store from the env, read once at startup (the `QWEN4_EFFORT_DEFAULT` pattern in `run`).
/// `QWEN4_KV_DISK_DIR` unset or empty = off (`None`); `QWEN4_KV_DISK_GB` parses as GiB, default 16.
fn kv_disk_from_env() -> Option<crate::kvstore::Store> {
    let dir = std::env::var("QWEN4_KV_DISK_DIR").ok()?;
    if dir.trim().is_empty() {
        return None;
    }
    let gb: u64 = std::env::var("QWEN4_KV_DISK_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    Some(crate::kvstore::Store::new(dir, gb * (1u64 << 30)))
}

/// Restore a cached prefix into a fresh engine state for the resume seam. Mirrors the CLI caller in `qwen4.rs`:
/// reset (the fresh-state expectation `serve_generate` gives every request), then `prompt_cache_load`, which
/// verifies the file's token prefix against `ids` internally and returns the restored count (0 = no restore).
/// Returns the state, the restored token count and the saved logits when the whole prompt matched. Any failure
/// logs and returns `None`; the caller then runs the full prefill.
fn kv_try_restore(model: &Model<'_>, store: &crate::kvstore::Store, m: &crate::kvstore::Manifest, ids: &[i32], df2: bool) -> Option<(crate::qwen4::State, usize, Option<Vec<f32>>)> {
    if let Err(e) = model.reset_state() {
        eprintln!("[qwen4-serve] disk cache restore skipped: reset: {}", e);
        return None;
    }
    let mut st = crate::qwen4::State::new(model);
    let path = store.dir.join(&m.file);
    match model.prompt_cache_load(&mut st, &path.to_string_lossy(), ids, df2) {
        Ok(Some((restored, logits))) if restored > 0 => Some((st, restored, logits)),
        Ok(_) => {
            eprintln!("[qwen4-serve] disk cache restore skipped: prefix mismatch in {}", path.display());
            None
        }
        Err(e) => {
            eprintln!("[qwen4-serve] disk cache restore failed: {}", e);
            None
        }
    }
}

/// Save a prompt-end state to the disk cache for the resume seam: `st.pos` must equal the prompt length and
/// `ids_u32` must be the exact token ids prefilled (template tokens included, as tokenized by serve). Writes the
/// whole-state file beside the manifests (fsynced, renamed into place), records the manifest (full-block chain
/// hashes only; `tokens` carries the partial tail, per the frozen store semantics) and enforces the budget.
/// `logits` is the prompt-end logits the seam holds, saved so a whole-prompt restore can decode at once (the CLI
/// caller saves them the same way). Every failure logs and returns; a save never fails the request.
fn kv_save_prompt(model: &Model<'_>, st: &crate::qwen4::State, logits: Option<&Vec<f32>>, store: &crate::kvstore::Store, ids_u32: &[u32]) {
    let prompt_len = ids_u32.len();
    if prompt_len == 0 || st.pos != prompt_len {
        eprintln!("[qwen4-serve] disk cache save skipped: state pos {} != prompt {} tokens", st.pos, prompt_len);
        return;
    }
    let seed = model.prompt_cache_seed(st.df2_ring_ready);
    let blocks = crate::kvstore::chain_hashes_with_seed(ids_u32, seed);
    if blocks.is_empty() || prompt_len < kv_disk_min_tokens() {
        return;
    }
    let full = prompt_len / crate::kvstore::BLOCK_TOKENS;
    let last = if prompt_len % crate::kvstore::BLOCK_TOKENS == 0 {
        blocks[full - 1]
    } else {
        let prev = if full == 0 { seed } else { blocks[full - 1] };
        crate::kvstore::partial_hash(&prev, &ids_u32[full * crate::kvstore::BLOCK_TOKENS..])
    };
    let name = crate::kvstore::manifest_name(&last);
    let stem = name.strip_suffix(".kvmanifest").unwrap_or(&name);
    let prefix = if st.df2_ring_ready { model.prompt_cache_df2_prefix() } else { String::new() };
    let data_name = format!("{prefix}{stem}.kvdata");
    if let Err(e) = std::fs::create_dir_all(&store.dir) {
        eprintln!("[qwen4-serve] disk cache save failed: mkdir {}: {}", store.dir.display(), e);
        return;
    }
    let tmp_path = store.dir.join(format!("{}.tmp", data_name));
    let final_path = store.dir.join(&data_name);
    if let Err(e) = model.prompt_cache_save(st, &tmp_path.to_string_lossy(), logits) {
        eprintln!("[qwen4-serve] disk cache save failed: {}", e);
        let _ = std::fs::remove_file(&tmp_path);
        return;
    }
    let synced = std::fs::OpenOptions::new().read(true).write(true).open(&tmp_path).and_then(|f| f.sync_all());
    if let Err(e) = synced {
        eprintln!("[qwen4-serve] disk cache save failed: sync {}: {}", tmp_path.display(), e);
        let _ = std::fs::remove_file(&tmp_path);
        return;
    }
    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        eprintln!("[qwen4-serve] disk cache save failed: rename to {}: {}", final_path.display(), e);
        let _ = std::fs::remove_file(&tmp_path);
        return;
    }
    let bytes = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
    let now = now_unix();
    let manifest = crate::kvstore::Manifest { blocks, file: data_name, tokens: prompt_len, bytes, created_unix: now, last_used_unix: now };
    if let Err(e) = store.record(&manifest) {
        eprintln!("[qwen4-serve] disk cache save failed: record manifest: {}", e);
        return;
    }
    match store.enforce_budget() {
        Ok(freed) => eprintln!("[qwen4-serve] disk cache: saved {} tokens ({} bytes) to {}, budget freed {} bytes", prompt_len, bytes, final_path.display(), freed),
        Err(e) => eprintln!("[qwen4-serve] disk cache: saved {} tokens to {}, budget enforcement failed: {}", prompt_len, final_path.display(), e),
    }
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
    respond_with_metrics(s, status, ctype, body, None);
}

fn respond_with_metrics(s: &mut TcpStream, status: &str, ctype: &str, body: &[u8], metrics: Option<&Val>) {
    let mut h = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n",
        status, ctype, body.len()
    );
    if let Some(metrics) = metrics {
        h.push_str("X-Strata-Metrics: ");
        json::write_compact(metrics, false, &mut h);
        h.push_str("\r\n");
    }
    h.push_str("\r\n");
    let _ = s.write_all(h.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

fn respond_json(s: &mut TcpStream, status: &str, v: &Val) {
    let mut out = String::new();
    json::write_compact(v, false, &mut out);
    respond(s, status, "application/json; charset=utf-8", out.as_bytes());
}

/// An error in the shape of the API the request belongs to.
fn respond_api_error(s: &mut TcpStream, status: &str, status_code: u16, kind: &str, msg: &str, anthropic: bool) {
    let e = api::ApiError::new(status_code, kind, msg.to_string());
    let body = if anthropic { api::anthropic_error_body(&e) } else { api::openai_error_body(&e) };
    respond_json(s, status, &body);
}

fn respond_err(s: &mut TcpStream, status: &str, msg: &str) {
    respond_api_error(s, status, 400, "invalid_request_error", msg, false);
}

fn obj(f: Vec<(&str, Val)>) -> Val {
    Val::Obj(f.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// One OpenAI-shaped SSE frame: `data: <json>`.
fn sse(s: &mut TcpStream, v: &Val) -> bool {
    let out = api::openai_frame(v);
    s.write_all(out.as_bytes()).is_ok() && s.flush().is_ok()
}

/// One Anthropic-shaped SSE frame: `event: <type>` then `data: <json>`.
fn sse_event(s: &mut TcpStream, v: &Val) -> bool {
    let out = api::anthropic_frame(v);
    s.write_all(out.as_bytes()).is_ok() && s.flush().is_ok()
}

fn is_anthropic_path(path: &str) -> bool {
    path == "/v1/messages" || path == "/v1/messages/count_tokens"
}

/// `raw`: POST /v1/completions (the prompt as given, a text_completion reply); otherwise chat completions or the
/// Anthropic Messages API, which share one prompt and one stream of events.
fn handle_job(model: &Model<'_>, tok: &Tokenizer, s: &mut TcpStream, body: &[u8], max_ctx: usize, use_mtp: bool, chunk: usize, sh: &Shared, job: Job, effort_default: &str, kv_store: &Option<crate::kvstore::Store>) {
    if job == Job::KvFlush {
        let flushed = match kv_store {
            Some(store) => {
                let res = model.flush_live_session_to_disk(store, kv_disk_min_tokens(), now_unix()).unwrap_or(false);
                refresh_kv_disk_stats(sh, store);
                res
            }
            None => false,
        };
        respond_json(s, "200 OK", &obj(vec![("ok", Val::Bool(true)), ("flushed", Val::Bool(flushed))]));
        return;
    }
    let anthropic = job.anthropic();
    let req = match std::str::from_utf8(body).map_err(|_| "body is not UTF-8".to_string()).and_then(json::parse) {
        Ok(v) => v,
        Err(e) => return respond_api_error(s, "400 Bad Request", 400, "invalid_request_error", &e, anthropic),
    };
    if job == Job::CountTokens {
        // `count_tokens` parses a body the way `/v1/messages` does, so it runs the reasoning rule too (issue #115)
        let prompt = match api::anthropic_prompt(&req, effort_default, &sh.remembered.lock().unwrap()) {
            Ok(p) => p,
            Err(e) => return respond_api_error(s, "400 Bad Request", e.status, &e.kind, &e.message, true),
        };
        let ids = match tok.encode(&prompt, true) {
            Ok(v) => v,
            Err(e) => return respond_api_error(s, "400 Bad Request", 400, "invalid_request_error", &format!("tokenizer: {}", e), true),
        };
        return respond_json(s, "200 OK", &api::token_count(ids.len()));
    }
    let (text, spec) = if job == Job::Raw {
        match req.get("prompt").and_then(|p| p.as_str()) {
            Some(p) if !p.is_empty() => (p.to_string(), None),
            _ => return respond_err(s, "400 Bad Request", "missing 'prompt'"),
        }
    } else {
        let built = {
            // issue #115, decision 3: the builders run the reasoning check, with the turns this server remembers
            let remembered = sh.remembered.lock().unwrap();
            if job == Job::Chat {
                api::openai_request(&req, effort_default, &remembered)
            } else {
                api::anthropic_request(&req, effort_default, &remembered)
            }
        };
        let spec = match built {
            Ok(r) => r,
            Err(e) => return respond_api_error(s, "400 Bad Request", e.status, &e.kind, &e.message, anthropic),
        };
        match api::render_request(&spec) {
            Ok(t) => (t, Some(spec)),
            Err(e) => return respond_api_error(s, "400 Bad Request", 400, "invalid_request_error", &e, anthropic),
        }
    };
    let mut max_new = req.get("max_completion_tokens").or_else(|| req.get("max_tokens")).and_then(|v| v.as_i64()).unwrap_or(1024).max(1) as usize;
    let mut include_usage = false;
    let mut model_name = MODEL_ID.to_string();
    // a chat or Messages request: section B's output limit and the model name the request asked for (decision 1);
    // `POST /v1/completions` keeps everything it has today
    if let Some(r) = &spec {
        max_new = r.max_tokens.max(1);
        include_usage = r.include_usage;
        if let Some(m) = &r.model {
            model_name = m.clone();
        }
    }
    let seed = req.get("seed").and_then(|v| v.as_i64()).unwrap_or(42) as u64;
    // issue #110, decision 3: a chat or Messages request gets the resolved sampling - a value it sends as sent, and
    // the Qwen4 model card's value for every value it leaves out. `POST /v1/completions` keeps the pre-#110 sampler
    // (issue #96): every default there is the pre-change one, so a request that sets none gets the same tokens.
    let sp = match &spec {
        Some(r) => crate::qwen4::Sampling {
            temp: r.sampling.temperature as f32,
            top_k: r.sampling.top_k,
            top_p: r.sampling.top_p as f32,
            min_p: r.sampling.min_p as f32,
            repeat_penalty: r.sampling.repeat_penalty as f32,
            presence_penalty: r.sampling.presence_penalty as f32,
            frequency_penalty: r.sampling.frequency_penalty as f32,
        },
        None => {
            let repeat_penalty = req.get("repeat_penalty").or_else(|| req.get("repetition_penalty")).and_then(|v| v.as_f64()).unwrap_or(1.0);
            let repeat_penalty = if repeat_penalty > 0.0 && repeat_penalty.is_finite() { repeat_penalty as f32 } else { 1.0 };
            crate::qwen4::Sampling {
                temp: req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                top_k: req.get("top_k").and_then(|v| v.as_i64()).unwrap_or(20).max(1) as usize,
                top_p: req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32,
                min_p: req.get("min_p").and_then(|v| v.as_f64()).unwrap_or(0.0).clamp(0.0, 1.0) as f32,
                repeat_penalty,
                presence_penalty: req.get("presence_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                frequency_penalty: req.get("frequency_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            }
        }
    };
    // the server's --mtp is the default; a request's "mtp" overrides it for this request only
    let use_mtp = use_mtp && req.get("mtp").and_then(|v| v.as_bool()).unwrap_or(use_mtp);
    // issue #120: a chat or Messages request lowers the drafts a step with `"spec": {"drafts": N}`. The ceiling is what
    // the process can run: `--mtp-drafts` at load (its snapshot rows are VRAM allocated then, so a request cannot
    // raise it), and 0 when MTP cannot run for this request. `POST /v1/completions` keeps the process value.
    let drafts_max = if use_mtp && (model.has_mtp() || model.has_dflash2()) { model.mtp_drafts() } else { 0 };
    let drafts = if job == Job::Raw {
        drafts_max
    } else {
        match api::spec_drafts(&req, drafts_max) {
            Ok(n) => n,
            Err(e) => return respond_api_error(s, "400 Bad Request", e.status, &e.kind, &e.message, anthropic),
        }
    };
    let df2 = drafts > 0 && model.has_dflash2();
    let kv_store = kv_store.as_ref().filter(|_| !df2 || crate::qwen4::df2_disk_cache_enabled());
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let ids = match tok.encode(&text, true) {
        Ok(v) => v,
        Err(e) => return respond_api_error(s, "400 Bad Request", 400, "invalid_request_error", &format!("tokenizer: {}", e), anthropic),
    };
    if ids.len() + 2 >= max_ctx {
        return respond_api_error(
            s,
            "400 Bad Request",
            400,
            "invalid_request_error",
            &format!("prompt of {} tokens does not fit the {}-token context", ids.len(), max_ctx),
            anthropic,
        );
    }
    let max_new = max_new.min(max_ctx - ids.len() - 2);
    let n = sh.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let id = if anthropic { format!("msg_qwen4_{}", n) } else { format!("chatcmpl-qwen4-{}", n) };
    let created = now_unix();
    // Disk prompt cache lookup (env off = this block never runs). Whole-state restore & save now work
    // with MTP ON as well (Q4PC1 stores hm_last). A hit restores through `kv_try_restore`, updates LRU,
    // and prefills only the suffix; `kv_save_prompt` and end-of-turn flush persist the session.
    let mut kv_restore: Option<(crate::qwen4::State, usize, Option<Vec<f32>>)> = None;
    let mut kv_ids_u32: Vec<u32> = Vec::new();
    let mut restore_s: f32 = 0.0;
    if let Some(store) = kv_store {
        let t_restore = Instant::now();
        kv_ids_u32 = ids.iter().map(|&t| t as u32).collect();
        let hashes = crate::kvstore::chain_hashes_with_seed(&kv_ids_u32, model.prompt_cache_seed(df2));
        let hit = if df2 && model.has_df2_live_prefix(&ids) {
            None
        } else if df2 {
            let prefix = model.prompt_cache_df2_prefix();
            store.find_longest_matching(&hashes, |m| m.tokens <= ids.len() && m.file.starts_with(&prefix))
        } else {
            store.find_longest_matching(&hashes, |m| !m.file.starts_with("df2-"))
        };
        match hit {
            Some(m) if m.tokens >= crate::kvstore::BLOCK_TOKENS => {
                kv_restore = kv_try_restore(model, store, &m, &ids, df2);
                match &kv_restore {
                    Some((_, restored, _)) => {
                        restore_s = t_restore.elapsed().as_secs_f32();
                        let _ = store.touch(&m, now_unix());
                        crate::qwen4::LIVE_PREFIX_HITS.fetch_add(1, Ordering::Relaxed);
                        crate::qwen4::LIVE_PREFIX_TOKENS_SAVED.fetch_add(*restored as u64, Ordering::Relaxed);
                        eprintln!("[qwen4-serve] request {}: disk cache hit: restored {} tokens from {}", n, restored, store.dir.join(&m.file).display());
                    }
                    None => eprintln!("[qwen4-serve] request {}: disk cache hit in index but restore skipped (prefix mismatch)", n),
                }
            }
            _ => eprintln!("[qwen4-serve] request {}: disk cache miss ({} prompt tokens)", n, ids.len()),
        }
    }
    let stop_tokens = [tok.eos_id, tok.eot_id, 248044];
    // a text_completion chunk of POST /v1/completions (the raw prompt)
    let raw_chunk = |text: Val, finish: Val| {
        obj(vec![
            ("id", Val::Str(id.clone())),
            ("object", Val::Str("text_completion".into())),
            ("created", Val::Num(created as f64)),
            ("model", Val::Str(MODEL_ID.into())),
            ("choices", Val::Arr(vec![obj(vec![("index", Val::Num(0.0)), ("text", text), ("finish_reason", finish)])])),
        ])
    };
    let chat_chunk = |delta: Val, finish: Option<&str>, usage: &api::UsageField| api::openai_chunk(&id, created, &model_name, delta, finish, usage);
    let (scan_thinking, stops, schemas, id_prefix, parse_calls) = match &spec {
        Some(r) => (r.thinking, r.stops.clone(), r.tools.clone(), if anthropic { "toolu_" } else { "call_" }, true),
        None => (false, Vec::new(), Vec::new(), "call_", false),
    };
    // with `stream_options.include_usage`, every chunk but the last carries `usage: null` (section C)
    let chunk_usage = if include_usage { api::UsageField::Null } else { api::UsageField::Absent };
    if stream {
        let h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if s.write_all(h.as_bytes()).is_err() {
            return;
        }
        if job == Job::Messages {
            // `message_start` then one `ping` (section D)
            let usage = api::anthropic_usage(ids.len(), 0, if scan_thinking { Some(0) } else { None });
            for v in api::anthropic_stream_head(&id, &model_name, usage) {
                sse_event(s, &v);
            }
        } else if job == Job::Chat {
            sse(s, &chat_chunk(api::openai_role_delta(), None, &chunk_usage));
        }
    }
    let mut scan = api::Scanner::new(scan_thinking, &stops, &schemas, id_prefix, &id, parse_calls);
    let mut astream = api::AnthropicStream::new();
    let (mut bytes, mut done_bytes) = (Vec::<u8>::new(), 0usize);
    let (mut reasoning, mut content) = (String::new(), String::new());
    // the tokens generated while the think block was open (decision 4)
    let mut reasoning_tokens = 0usize;
    let mut calls: Vec<api::ToolCall> = Vec::new();
    let mut emit = |evs: Vec<api::Event>, reasoning: &mut String, content: &mut String, calls: &mut Vec<api::ToolCall>| -> bool {
        let mut ok = true;
        for e in evs {
            match e {
                api::Event::Reasoning(text) => {
                    reasoning.push_str(&text);
                    if stream {
                        if anthropic {
                            for v in astream.reasoning(&text) {
                                ok = sse_event(s, &v) && ok;
                            }
                        } else {
                            ok = sse(s, &chat_chunk(api::openai_reasoning_delta(&text), None, &chunk_usage)) && ok;
                        }
                    }
                }
                api::Event::Content(text) => {
                    content.push_str(&text);
                    if stream {
                        if anthropic {
                            for v in astream.content(&text) {
                                ok = sse_event(s, &v) && ok;
                            }
                        } else if job == Job::Chat {
                            ok = sse(s, &chat_chunk(api::openai_content_delta(&text), None, &chunk_usage)) && ok;
                        } else {
                            ok = sse(s, &raw_chunk(Val::Str(text.clone()), Val::Null)) && ok;
                        }
                    }
                }
                api::Event::ToolCall(call) => {
                    let index = calls.len();
                    if stream {
                        if anthropic {
                            for v in astream.tool_call(&call) {
                                ok = sse_event(s, &v) && ok;
                            }
                        } else {
                            // two chunks: the name, then the arguments (section C)
                            for delta in api::openai_tool_deltas(&call, index) {
                                ok = sse(s, &chat_chunk(delta, None, &chunk_usage)) && ok;
                            }
                        }
                    }
                    calls.push(call);
                }
                api::Event::Stop => {}
            }
        }
        ok
    };
    let mut decode_t0: Option<Instant> = None;
    let mut tok_ts: VecDeque<Instant> = VecDeque::with_capacity(24);
    let mut n_dec = 0u64;
    let mut on_tok = |t: i32| -> bool {
        let now_t = Instant::now();
        if decode_t0.is_none() {
            decode_t0 = Some(now_t);
            sh.phase.store(2, Ordering::Relaxed);
        }
        n_dec += 1;
        sh.decode_pos.store(n_dec, Ordering::Relaxed);
        tok_ts.push_back(now_t);
        while tok_ts.len() > 20 {
            tok_ts.pop_front();
        }
        let rate = if tok_ts.len() >= 3 {
            let span = now_t.duration_since(*tok_ts.front().unwrap()).as_secs_f64();
            if span >= 0.10 { (tok_ts.len() - 1) as f64 / span } else { 0.0 }
        } else if n_dec >= 2 {
            let span = now_t.duration_since(decode_t0.unwrap()).as_secs_f64();
            if span >= 0.05 { (n_dec - 1) as f64 / span } else { 0.0 }
        } else {
            0.0
        };
        if rate > 0.0 {
            sh.decode_tok_s_x10.store((rate * 10.0) as u64, Ordering::Relaxed);
        }
        if scan.in_reasoning() {
            reasoning_tokens += 1;
        }
        bytes.extend(tok.token_bytes(t));
        let valid = match std::str::from_utf8(&bytes[done_bytes..]) {
            Ok(x) => x.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid == 0 {
            return true;
        }
        let piece = String::from_utf8_lossy(&bytes[done_bytes..done_bytes + valid]).to_string();
        done_bytes += valid;
        let evs = scan.push(&piece);
        let ok = emit(evs, &mut reasoning, &mut content, &mut calls);
        ok && !scan.should_stop()
    };
    let mut on_prompt_end = |st: &crate::qwen4::State, logits: Option<&Vec<f32>>| {
        if let Some(store) = kv_store {
            kv_save_prompt(model, st, logits, store, &kv_ids_u32);
            refresh_kv_disk_stats(sh, store);
        }
    };
    sh.phase.store(1, Ordering::Relaxed);
    sh.decode_pos.store(0, Ordering::Relaxed);
    sh.decode_tok_s_x10.store(0, Ordering::Relaxed);
    sh.busy.store(true, Ordering::Relaxed);
    let prof_a = crate::qwen4::ProfSnap::take(model);
    let res = model.serve_generate(&ids, max_new, &sp, seed, use_mtp, drafts, chunk, kv_restore, &mut on_prompt_end, &stop_tokens, &mut on_tok);
    crate::qwen4::prof_report(model, &format!("request {}", n), &prof_a, &crate::qwen4::ProfSnap::take(model));
    sh.busy.store(false, Ordering::Relaxed);
    sh.phase.store(0, Ordering::Relaxed);
    let (np, ng, pf, dt, mtp_stats) = match res {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[qwen4-serve] request {} failed: {}", n, e);
            if stream {
                if anthropic {
                    let err = api::ApiError::new(500, "api_error", e);
                    sse_event(s, &api::anthropic_error_body(&err));
                } else {
                    let _ = sse(s, &obj(vec![("error", obj(vec![("message", Val::Str(e))]))]));
                    let _ = s.write_all(b"data: [DONE]\n\n");
                }
            } else {
                respond_api_error(s, "500 Internal Server Error", 500, "api_error", &e, anthropic);
            }
            return;
        }
    };
    // flush what the scanner still holds (an unterminated think block, plain text, or a finished tool call)
    let tail = scan.finish();
    emit(tail, &mut reasoning, &mut content, &mut calls);
    // the model slipped in a way the parser does not repair: keep its raw text, so the next parser case is exact
    for raw in scan.take_markup_calls() {
        eprintln!("[qwen4-serve] request {}: a tool call argument starts with markup, raw call: {:?}", n, raw);
    }
    // issue #115, decision 4: a text answer made with thinking on and a non-empty reasoning is remembered by the key of
    // its turn (the digest of the conversation it answered and its own text), so the next request that drops that
    // reasoning is refused. A turn that reasoned nothing is never stored, and a turn with a tool call shows that it
    // reasoned by the marker on its id, so neither stores anything here.
    if let Some(r) = &spec {
        if r.thinking && calls.is_empty() && !reasoning.is_empty() {
            sh.remembered.lock().unwrap().insert(api::turn_key(api::digest_of(&r.messages), &content));
        }
    }
    sh.prompt_tokens.fetch_add(np as u64, Ordering::Relaxed);
    sh.completion_tokens.fetch_add(ng as u64, Ordering::Relaxed);
    sh.last_pos.store((np + ng) as u64, Ordering::Relaxed);
    if let Some(store) = kv_store {
        if np + ng >= kv_disk_min_tokens() {
            let _ = model.flush_live_session_to_disk(store, kv_disk_min_tokens(), now_unix());
            refresh_kv_disk_stats(sh, store);
        }
    }
    let (acc, dr) = (mtp_stats.accepted, mtp_stats.drafted);
    // Each verification window contains the certain token plus all proposed drafts.
    let proposed = mtp_stats.verified_positions.saturating_sub(mtp_stats.steps);
    sh.proposals.fetch_add(proposed as u64, Ordering::Relaxed);
    sh.verify_steps.fetch_add(mtp_stats.steps as u64, Ordering::Relaxed);
    sh.drafts.fetch_add(dr as u64, Ordering::Relaxed);
    sh.accepted.fetch_add(acc as u64, Ordering::Relaxed);
    let hit_length = ng >= max_new && !scan.should_stop();
    let finish = api::finish_of(scan.stop(), hit_length, scan.calls());
    let cached = crate::qwen4::PREFILL_RESTORED.load(Ordering::Relaxed).min(np);
    let uncached = np.saturating_sub(cached);
    let pf_eff = pf + restore_s;
    let pf_tps = if uncached > 0 && pf >= 0.01 { uncached as f32 / pf } else { 0.0 };
    let prompt_desc = if cached > 0 && uncached == 0 {
        format!("prompt {} tok ({} cached)", np, cached)
    } else if cached > 0 {
        format!("prompt {} tok ({} cached, {} new)", np, cached, uncached)
    } else {
        format!("prompt {} tok", np)
    };
    let pf_desc = if pf_tps > 0.0 {
        format!("prefill {:.2}s ({:.0} tok/s)", pf_eff, pf_tps)
    } else {
        format!("prefill {:.2}s (cached)", pf_eff)
    };
    let line = format!(
        "request {}: {}, {}; {} tok in {:.2}s ({:.1} tok/s){}{}",
        n,
        prompt_desc,
        pf_desc,
        ng,
        dt,
        ng as f32 / dt.max(1e-6),
        if dr > 0 { format!("; {} {}/{} drafts tested and accepted", if df2 { "DFlash2" } else { "MTP" }, acc, dr) } else { String::new() },
        // a request that lowered the drafts with "spec" says so: the proof of its arm, next to the MTP count
        if drafts != drafts_max { format!("; spec.drafts {} a step", drafts) } else { String::new() }
    );
    eprintln!("[qwen4-serve] {}", line);
    eprintln!("[qwen4-serve] {}", crate::qwen4::feature_counters_line());
    eprintln!("[qwen4-serve] {}", crate::qwen4::miss_by_layer_line());
    if scan.calls() > 0 {
        // a live round sees at a glance whether the model's answer became tool calls or stayed text
        eprintln!("[qwen4-serve] request {}: {} tool call(s), finishing {:?}", n, scan.calls(), finish);
    } else if scan.saw_call_in_reasoning() {
        // section F: the model wrote a call inside the think block and the generation ended before it closed one
        eprintln!("[qwen4-serve] request {}: a tool call inside the reasoning was not emitted", n);
    }
    *sh.last.lock().unwrap() = line;
    let timings = obj(vec![
        ("engine_request_id", Val::Num(n as f64)),
        ("prompt_tokens", Val::Num(np as f64)),
        ("completion_tokens", Val::Num(ng as f64)),
        ("reasoning_tokens", Val::Num(reasoning_tokens as f64)),
        ("prefill_ms", Val::Num(pf_eff as f64 * 1e3)),
        ("prefill_work_ms", Val::Num(pf as f64 * 1e3)),
        ("disk_restore_ms", Val::Num(restore_s as f64 * 1e3)),
        ("decode_ms", Val::Num(dt as f64 * 1e3)),
        ("prefill_tok_s", Val::Num(pf_tps as f64)),
        ("decode_tok_s", Val::Num((ng as f32 / dt.max(1e-6)) as f64)),
        ("cached_tokens", Val::Num(cached as f64)),
        ("uncached_tokens", Val::Num(uncached as f64)),
        ("bell_enabled", Val::Bool(model.bell_enabled())),
        ("speculation_method", Val::Str(if df2 { "dflash2" } else if drafts > 0 { "mtp" } else { "none" }.into())),
        ("drafts_per_step_cap", Val::Num(drafts as f64)),
        ("drafted_tokens", Val::Num(dr as f64)),
        ("proposed_draft_tokens", Val::Num(proposed as f64)),
        ("tested_draft_tokens", Val::Num(mtp_stats.by_pos.iter().map(|p| p.0).sum::<usize>() as f64)),
        ("accepted_draft_tokens", Val::Num(acc as f64)),
        ("verify_steps", Val::Num(mtp_stats.steps as f64)),
        ("verified_positions", Val::Num(mtp_stats.verified_positions as f64)),
        ("verify_ms", Val::Num(mtp_stats.t_verify * 1e3)),
        ("draft_ms", Val::Num(mtp_stats.t_draft * 1e3)),
        ("rollback_ms", Val::Num(mtp_stats.t_rollback * 1e3)),
        ("draft_acceptance_by_position", Val::Arr(mtp_stats.by_pos.iter().take(drafts).map(|&(tested, accepted)| {
            obj(vec![("tested", Val::Num(tested as f64)), ("accepted", Val::Num(accepted as f64))])
        }).collect())),
        ("dflash2_confidence_threshold", Val::Num(if df2 { crate::qwen4::df2_pmin() as f64 } else { 0.0 })),
        ("dflash2_disk_cache_enabled", Val::Bool(df2 && kv_store.is_some())),
        ("dflash2_trimmed_drafts", Val::Num(mtp_stats.df2_trimmed_drafts as f64)),
        ("dflash2_gpu_tap_rows", Val::Num(mtp_stats.df2_gpu_tap_rows as f64)),
        ("dflash2_drafted", Val::Num(dr as f64)),
        ("dflash2_accepted", Val::Num(acc as f64)),
        ("feature_counters", Val::Str(crate::qwen4::feature_counters_line())),
    ]);
    // the OpenAI usage of section C for the chat API; `POST /v1/completions` keeps its old object
    let usage = if job == Job::Raw {
        obj(vec![
            ("prompt_tokens", Val::Num(np as f64)),
            ("completion_tokens", Val::Num(ng as f64)),
            ("total_tokens", Val::Num((np + ng) as f64)),
            ("prefill_seconds", Val::Num(pf_eff as f64)),
            ("decode_seconds", Val::Num(dt as f64)),
            ("decode_tokens_per_second", Val::Num((ng as f32 / dt.max(1e-6)) as f64)),
            ("prefill_tokens_per_second", Val::Num(pf_tps as f64)),
        ])
    } else {
        let mut u = api::openai_usage(np, ng, reasoning_tokens);
        api::add_usage_timings(
            &mut u,
            pf_eff as f64,
            dt as f64,
            (ng as f32 / dt.max(1e-6)) as f64,
            pf_tps as f64,
        );
        u
    };
    // the Anthropic usage object (section D): `thinking_tokens` only when thinking was on
    let anthropic_usage = || api::anthropic_usage(np, ng, if scan_thinking { Some(reasoning_tokens) } else { None });
    if stream {
        if anthropic || job == Job::Raw {
            // SSE clients ignore comments. Studio preserves this one in its raw trace and
            // reads its metrics without adding an event to the OpenAI or Anthropic protocol.
            let mut frame = String::from(": strata-metrics ");
            json::write_compact(&obj(vec![("timings", timings.clone())]), false, &mut frame);
            frame.push_str("\n\n");
            let _ = s.write_all(frame.as_bytes());
        }
        if anthropic {
            for v in astream.finish(api::anthropic_stop_reason(finish), scan.stop_sequence(), anthropic_usage()) {
                sse_event(s, &v);
            }
        } else if job == Job::Raw {
            sse(s, &raw_chunk(Val::Str(String::new()), Val::Str(api::openai_finish_reason(finish).into())));
            let _ = s.write_all(b"data: [DONE]\n\n");
            let _ = s.flush();
        } else {
            // the last chunk: empty content with the finish reason, the usage and the timings (section C)
            let mut last = chat_chunk(
                api::openai_content_delta(""),
                Some(api::openai_finish_reason(finish)),
                &api::UsageField::Value(usage.clone()),
            );
            if let Val::Obj(f) = &mut last {
                f.push(("timings".into(), timings));
            }
            sse(s, &last);
            let _ = s.write_all(b"data: [DONE]\n\n");
            let _ = s.flush();
        }
    } else if job == Job::Raw {
        let v = obj(vec![
            ("id", Val::Str(id.clone())),
            ("object", Val::Str("text_completion".into())),
            ("created", Val::Num(created as f64)),
            ("model", Val::Str(MODEL_ID.into())),
            (
                "choices",
                Val::Arr(vec![obj(vec![
                    ("index", Val::Num(0.0)),
                    ("text", Val::Str(content)),
                    ("finish_reason", Val::Str(api::openai_finish_reason(finish).into())),
                ])]),
            ),
            ("usage", usage),
            ("timings", timings),
        ]);
        respond_json(s, "200 OK", &v);
    } else if anthropic {
        let blocks = api::anthropic_content(scan_thinking, &reasoning, &content, &calls);
        let msg = api::anthropic_message(
            &id,
            &model_name,
            blocks,
            api::anthropic_stop_reason(finish),
            scan.stop_sequence(),
            anthropic_usage(),
        );
        let mut body = String::new();
        json::write_compact(&msg, false, &mut body);
        let metrics = obj(vec![("timings", timings)]);
        respond_with_metrics(s, "200 OK", "application/json; charset=utf-8", body.as_bytes(), Some(&metrics));
    } else {
        let message = api::openai_message(&reasoning, &content, &calls);
        let v = api::openai_completion(&id, created, &model_name, message, api::openai_finish_reason(finish), usage, timings);
        respond_json(s, "200 OK", &v);
    }
}

pub fn run(model: &Model<'_>, tok: &Tokenizer, host: &str, port: u16, api_key: &str, max_ctx: usize, use_mtp: bool, chunk: usize, info: Info) -> Result<(), String> {
    let loopback = matches!(host, "127.0.0.1" | "localhost" | "::1");
    if !loopback && api_key.is_empty() {
        return Err("refusing to bind a non-loopback host without --api-key".into());
    }
    let df2 = model.has_dflash2();
    let df2_bytes = model.dflash2_vram_bytes() as u64;
    let bell = model.bell_enabled();
    let mtp_drafts_cap = if use_mtp && (model.has_mtp() || model.has_dflash2()) { model.mtp_drafts() } else { 0 };
    let effort_env = std::env::var("QWEN4_EFFORT_DEFAULT").ok();
    let effort_default = api::effort_default_from(effort_env.as_deref()).to_string();
    let kv_store = kv_disk_from_env();
    if let Some(store) = &kv_store {
        eprintln!("[qwen4-serve] disk prompt cache: dir {} budget {} bytes (lookups logged per request; resume seam pending)", store.dir.display(), store.budget_bytes);
    }
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let (init_entries, init_bytes, init_budget) = match &kv_store {
        Some(store) => {
            let (cnt, bytes) = store.stats();
            (cnt as u64, bytes, store.budget_bytes)
        }
        None => (0, 0, 0),
    };
    let sh = Arc::new(Shared {
        drafts: AtomicU64::new(0),
        proposals: AtomicU64::new(0),
        verify_steps: AtomicU64::new(0),
        accepted: AtomicU64::new(0),
        busy: AtomicBool::new(false),
        phase: AtomicU8::new(0),
        requests: AtomicU64::new(0),
        prompt_tokens: AtomicU64::new(0),
        completion_tokens: AtomicU64::new(0),
        decode_pos: AtomicU64::new(0),
        decode_tok_s_x10: AtomicU64::new(0),
        last_pos: AtomicU64::new(0),
        last: std::sync::Mutex::new(String::new()),
        // issue #115, decision 4: at most 4096 remembered turns, the oldest leaving first
        remembered: std::sync::Mutex::new(api::Remembered::new(4096)),
        kv_disk_entries: AtomicU64::new(init_entries),
        kv_disk_bytes: AtomicU64::new(init_bytes),
        kv_disk_budget_bytes: init_budget,
    });
    let (tx, rx) = mpsc::channel::<(TcpStream, Vec<u8>, Job)>();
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
            let want_anthropic = is_anthropic_path(&req.path) || req.headers.contains_key("anthropic-version");
            let auth_ok = key.is_empty()
                || req.headers.get("authorization").map(|v| v.as_str()) == Some(&format!("Bearer {}", key))
                || req.headers.get("x-api-key").map(|v| v.as_str()) == Some(key.as_str());
            if !auth_ok {
                if want_anthropic {
                    respond_api_error(&mut s, "401 Unauthorized", 401, "authentication_error", "invalid x-api-key", true);
                } else {
                    respond_err(&mut s, "401 Unauthorized", "invalid or missing bearer token");
                }
                continue;
            }
            match (req.method.as_str(), req.path.as_str()) {
                // /v1/kv/status: the Studio proxy's liveness probe; the fields of its status panel (EngineKv). This server
                // keeps no checkpoints or parked sessions and reuses no prefix; MTP drafts fill the draft-model fields.
                ("GET", "/health") | ("GET", "/v1/kv/status") => {
                    let n = |x: u64| Val::Num(x as f64);
                    let pos = sh2.last_pos.load(Ordering::Relaxed);
                    // Host KV grown so far, mirroring Model::kv_grow (doubling from the first store,
                    // capped at max_ctx, first called for pos + 64): the stores hold that many cells
                    // once the context reaches them. With QWEN4_KV_GROW=0 the first store is already
                    // the whole context, so now == capacity from the start.
                    let idle_ram_released = crate::qwen4::LIVE_IDLE_SLEEPING.load(Ordering::Relaxed);
                    let locked_now = if idle_ram_released {
                        0
                    } else {
                        let live = crate::qwen4::LIVE_LOCKED_EXPERT_BYTES.load(Ordering::Relaxed);
                        if live > 0 { live } else { info.locked_expert_bytes }
                    };
                    let host_kv_live = crate::qwen4::LIVE_HOST_KV_BYTES.load(Ordering::Relaxed);
                    let host_pk_now = crate::qwen4::LIVE_HOST_PK_BYTES.load(Ordering::Relaxed);
                    let host_cells_live = crate::qwen4::LIVE_HOST_KV_CELLS.load(Ordering::Relaxed);
                    let (host_now_bytes, host_now_cells) = if host_kv_live > 0 || idle_ram_released {
                        (host_kv_live, host_cells_live)
                    } else if info.host_kv_per_cell_bytes > 0 && info.host_kv_first_cells > 0 {
                        let need = pos.max(crate::qwen4::PREFILL_POS.load(Ordering::Relaxed) as u64) + 64;
                        let cap = max_ctx as u64;
                        let mut cells = info.host_kv_first_cells.min(cap);
                        while cells < need && cells < cap {
                            cells = cells.saturating_mul(2);
                        }
                        let cells = cells.min(cap);
                        (cells * info.host_kv_per_cell_bytes, cells)
                    } else {
                        (0, 0)
                    };
                    let v = obj(vec![
                        ("status", Val::Str("ok".into())),
                        ("model", Val::Str(MODEL_ID.into())),
                        ("busy", Val::Bool(sh2.busy.load(Ordering::Relaxed))),
                        ("phase", Val::Str(match sh2.phase.load(Ordering::Relaxed) { 1 => "prefill", 2 => "decode", _ => "idle" }.into())),
                        ("pos", n(pos)),
                        ("prefill_pos", n(crate::qwen4::PREFILL_POS.load(Ordering::Relaxed) as u64)),
                        ("prefill_total", n(crate::qwen4::PREFILL_TOTAL.load(Ordering::Relaxed) as u64)),
                        ("prefill_cached_tokens", n(crate::qwen4::PREFILL_RESTORED.load(Ordering::Relaxed) as u64)),
                        ("prefill_tok_s", Val::Num(crate::qwen4::PREFILL_TOK_S_X10.load(Ordering::Relaxed) as f64 / 10.0)),
                        ("decode_pos", n(sh2.decode_pos.load(Ordering::Relaxed))),
                        ("decode_tok_s", Val::Num(sh2.decode_tok_s_x10.load(Ordering::Relaxed) as f64 / 10.0)),
                        ("max_context", n(max_ctx as u64)),
                        ("kv_format", Val::Str(info.kv_format.clone())),
                        ("kv_vram_bytes", n(info.kv_vram_bytes)),
                        ("kv_host_bytes", n(info.kv_host_bytes)),
                        ("dense_vram_bytes", n(info.dense_vram_bytes)),
                        ("expert_cache_vram_bytes", n(info.expert_cache_vram_bytes)),
                        ("kv_vram_cells", n(info.kv_vram_cells)),
                        ("indexer_vram_bytes", n(info.indexer_vram_bytes)),
                        ("workspace_vram_bytes", n(info.workspace_vram_bytes)),
                        ("locked_expert_bytes", n(locked_now)),
                        ("prefault_bytes", n(info.prefault_bytes)),
                        ("host_kv_capacity_bytes", n(info.host_kv_capacity_bytes)),
                        ("host_kv_now_bytes", n(host_now_bytes)),
                        ("host_kv_cells_now", n(host_now_cells)),
                        ("pk_host_bytes", n(host_pk_now)),
                        ("vram_limit_bytes", n(info.vram_limit_bytes)),
                        ("ram_limit_bytes", n(info.ram_limit_bytes)),
                        ("ram_keep_free_bytes", n(info.ram_keep_free_bytes)),
                        ("idle_ram_released", Val::Bool(idle_ram_released)),
                        ("pf_stage_bytes", n(info.pf_stage_bytes)),
                        ("ple_cache_bytes", n(info.ple_cache_bytes)),
                        ("zha_enabled", Val::Bool(false)),
                        ("zha_chunks_built", n(0)),
                        ("session_reuse", Val::Bool(true)),
                        ("active_tokens", n(pos)),
                        ("checkpoints", Val::Arr(vec![])),
                        ("parked_sessions", Val::Arr(vec![])),
                        ("park_budget_bytes", n(0)),
                        ("prefix_hits", n(crate::qwen4::LIVE_PREFIX_HITS.load(Ordering::Relaxed))),
                        ("prefix_tokens_saved", n(crate::qwen4::LIVE_PREFIX_TOKENS_SAVED.load(Ordering::Relaxed))),
                        ("kv_disk_entries", n(sh2.kv_disk_entries.load(Ordering::Relaxed))),
                        ("kv_disk_bytes", n(sh2.kv_disk_bytes.load(Ordering::Relaxed))),
                        ("kv_disk_budget_bytes", n(sh2.kv_disk_budget_bytes)),
                        ("moe_gpu_slots", n(info.expert_slots as u64)),
                        ("moe_total_experts", n(info.total_experts as u64)),
                        ("moe_swaps", n(0)),
                        ("free_vram_bytes", n(0)),
                        ("dflash2_enabled", Val::Bool(df2)),
                        ("bell_enabled", Val::Bool(bell)),
                        ("dflash2_vram_bytes", n(df2_bytes)),
                        ("dflash2_drafts", n(sh2.drafts.load(Ordering::Relaxed))),
                        ("dflash2_accepted", n(sh2.accepted.load(Ordering::Relaxed))),
                        ("proposed_draft_tokens_total", n(sh2.proposals.load(Ordering::Relaxed))),
                        ("dflash2_rounds", n(sh2.verify_steps.load(Ordering::Relaxed))),
                        ("mtp", Val::Bool(use_mtp && !df2)),
                        ("speculation_method", Val::Str(if df2 { "dflash2" } else if mtp_drafts_cap > 0 { "mtp" } else { "none" }.into())),
                        ("drafts_per_step_cap", n(mtp_drafts_cap as u64)),
                        ("drafted_tokens_total", n(sh2.drafts.load(Ordering::Relaxed))),
                        ("accepted_draft_tokens_total", n(sh2.accepted.load(Ordering::Relaxed))),
                        ("requests", n(sh2.requests.load(Ordering::Relaxed))),
                        ("total_prompt_tokens", n(sh2.prompt_tokens.load(Ordering::Relaxed))),
                        ("total_completion_tokens", n(sh2.completion_tokens.load(Ordering::Relaxed))),
                        ("last_request", Val::Str(sh2.last.lock().unwrap().clone())),
                    ]);
                    respond_json(&mut s, "200 OK", &v);
                }
                ("GET", "/v1/models") => {
                    if want_anthropic {
                        let created = api::iso8601(started);
                        respond_json(&mut s, "200 OK", &api::anthropic_model_list(MODEL_ID, &created));
                    } else {
                        let m = obj(vec![
                            ("id", Val::Str(MODEL_ID.into())),
                            ("object", Val::Str("model".into())),
                            ("created", Val::Num(started as f64)),
                            ("owned_by", Val::Str("strata8gb".into())),
                            ("max_model_len", Val::Num(max_ctx as f64)),
                        ]);
                        respond_json(&mut s, "200 OK", &obj(vec![("object", Val::Str("list".into())), ("data", Val::Arr(vec![m]))]));
                    }
                }
                ("GET", p) if p.starts_with("/v1/models/") => {
                    let asked = &p["/v1/models/".len()..];
                    if want_anthropic {
                        let created = api::iso8601(started);
                        respond_json(&mut s, "200 OK", &api::anthropic_model(MODEL_ID, &created));
                    } else if asked == MODEL_ID {
                        let m = obj(vec![
                            ("id", Val::Str(MODEL_ID.into())),
                            ("object", Val::Str("model".into())),
                            ("created", Val::Num(started as f64)),
                            ("owned_by", Val::Str("strata8gb".into())),
                            ("max_model_len", Val::Num(max_ctx as f64)),
                        ]);
                        respond_json(&mut s, "200 OK", &m);
                    } else {
                        respond_err(&mut s, "404 Not Found", &format!("no model {}", asked));
                    }
                }
                ("POST", "/v1/chat/completions") => {
                    if tx.send((s, req.body, Job::Chat)).is_err() {
                        break;
                    }
                }
                ("POST", "/v1/messages") => {
                    if tx.send((s, req.body, Job::Messages)).is_err() {
                        break;
                    }
                }
                ("POST", "/v1/messages/count_tokens") => {
                    if tx.send((s, req.body, Job::CountTokens)).is_err() {
                        break;
                    }
                }
                ("POST", "/v1/completions") => {
                    if tx.send((s, req.body, Job::Raw)).is_err() {
                        break;
                    }
                }
                ("POST", "/v1/kv/flush") => {
                    if tx.send((s, req.body, Job::KvFlush)).is_err() {
                        break;
                    }
                }
                _ => {
                    let msg = format!("no route for {} {}", req.method, req.path);
                    respond_api_error(&mut s, "404 Not Found", 404, "not_found_error", &msg, want_anthropic);
                }
            }
        }
    }).map_err(|e| e.to_string())?;
    eprintln!(
        "[qwen4-serve] listening on http://{} ({} tokens of context, MTP {}, auth {}, default reasoning effort {} from QWEN4_EFFORT_DEFAULT={})",
        addr,
        max_ctx,
        if use_mtp { "on" } else { "off" },
        if api_key.is_empty() { "off" } else { "bearer or x-api-key" },
        effort_default,
        effort_env.as_deref().unwrap_or("<unset>")
    );
    let idle_release_s = info.idle_ram_release_s;
    let mut last_active = std::time::Instant::now();
    let mut soft_sleeping = false;
    loop {
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok((mut s, body, job)) => {
                if soft_sleeping {
                    model.wake_reclaim_ram();
                    soft_sleeping = false;
                }
                let _ = s.set_read_timeout(None);
                handle_job(model, tok, &mut s, &body, max_ctx, use_mtp, chunk, &sh, job, &effort_default, &kv_store);
                last_active = std::time::Instant::now();
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if idle_release_s > 0
                    && !soft_sleeping
                    && last_active.elapsed() >= Duration::from_secs(idle_release_s)
                {
                    let _ = model.idle_release_ram();
                    soft_sleeping = true;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Ok(())
}
