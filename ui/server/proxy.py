#!/usr/bin/env python3
"""Strata Studio proxy + engine manager.

Runs ON the Windows PC. Serves the built UI on 0.0.0.0:8080 (Tailscale-reachable),
owns one strata8gb engine process of either family ("inkling" or "qwen4": load /
unload / reload with the full config, list the models on disk), proxies /v1/* to the
engine (SSE-safe), exposes live /api/stats, and guards the engine it owns by the
owner's rules (stop at CPU 88 C, GPU 83 C or charger gone for more than 3 s; start it
again when the PC is safe, at most 3 starts in 30 minutes).

The engine binary stays a single untouched file; all configuration is passed as
CLI flags by this manager, so main.rs LOC stays minimal. Stdlib only.
"""
import ctypes
import hashlib
import json
import math
import os
import re
import socket
import sqlite3
import struct
import subprocess
import threading
import time
import urllib.request
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.environ.get("STRATA_STATIC", os.path.join(HERE, "..", "dist"))
CONFIG_PATH = os.environ.get("STRATA_CONFIG", os.path.join(HERE, "config.json"))
EXE = os.environ.get("STRATA_EXE", r"D:\strata8gb\target\release\strata8gb.exe")
# STRATA_ENGINE_HOST: where the engine listens. Default is the local machine; an off-box engine
# (or a forwarded port) can be named here. The engine is never started across the network.
ENGINE_HOST = os.environ.get("STRATA_ENGINE_HOST", "127.0.0.1")
ENGINE_PORT = int(os.environ.get("STRATA_ENGINE_PORT", "8091"))
PORT = int(os.environ.get("STRATA_PORT", "8080"))
ENGINE = f"http://{ENGINE_HOST}:{ENGINE_PORT}"
FAN_STATUS = r"D:\FanControl\status.json"
LOG_PATH = os.path.join(HERE, "engine.log")
TRACE_PATH = os.environ.get("STRATA_TRACE_DB", os.path.join(HERE, "request-traces.sqlite3"))
# STRATA_EXTERNAL_ENGINE=1: the engine is started elsewhere (e.g. the Qwen4 server with its own thermal watchdog);
# the proxy only forwards to it and never starts, restarts or stops an engine process, and never guards one.
EXTERNAL = os.environ.get("STRATA_EXTERNAL_ENGINE") == "1"

# The two engine families this proxy can own. `engine` in the config picks the command line.
FAMILIES = ("inkling", "qwen4")

# Qwen4 family config (issue #97). Keys the engine's own argument parser accepts (src/qwen4.rs).
# expert_cache_gb 0 and chunk 0 mean "leave the flag out": the engine keeps its defaults.
# qwen4.env defaults to QWEN4_NO_KVSTAGE=1: without it the second and later prefills of a server
# process break (the prefill_lm2 staging; the server's own watchdog script sets it too).
QWEN4_DEFAULTS = {
    "model": r"C:\Users\babys\qwen4-issue81\Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
    "max_context": 500000,
    "kv": "q8_0",
    "mtp": True,
    "threads": 16,
    "expert_cache_gb": 0,
    "host_cache_gb": 0,
    "chunk": 0,
    "ram_limit_gb": 0,    # hard total model RAM budget in GB (0 = automatic)
    "vram_limit_gb": 0,   # hard total model VRAM budget in GB (0 = automatic)
    "ram_keep_free_gb": 4,    # minimum system RAM headroom kept free while locking experts
    "idle_ram_release_s": 120, # Level 1: unlock experts & shrink host KV after N idle seconds (0 = off)
    "idle_sleep_s": 300,       # Level 2: stop engine to free 100% VRAM+RAM after N idle seconds (0 = off)
    "kv_disk_dir": "",         # SSD session cache folder (empty = off)
    "kv_disk_gb": 100,         # SSD session cache LRU budget in GB
    "env": {"QWEN4_NO_KVSTAGE": "1"},
}

# The flat Inkling keys are unchanged: the current UI reads them and sends them back.
DEFAULT_CONFIG = {
    "engine": "inkling",
    "model_dirs": [r"D:\models", r"C:\Users\babys\qwen4-issue81"],
    "qwen4": QWEN4_DEFAULTS,
    "model": r"D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf",
    "draft_model": r"D:\models\inkling-unbound\inkling-dflash2-q4.pack",
    "use_df2": True,
    "use_zha": True,
    "zha": "",
    "kv": "q8_0",
    "max_context": 8192,
    "zha_pool": 320,
    "zha_max_sel": 16,
    "vram_reserve_mib": 96,
    "tail_skip": 0,  # issue #63: 0 computes every expert pick; >0 drops low-ranked non-resident picks (not recommended)
    "prefill_batch": 64,
    "threads": 11,
    "gpu_experts": 0,
    "expert_swaps": True,
    "loop_bf16": False,
    "attn_requant": "none",
    "max_draft": 7,
    "draft_conf": 0.0,
    "autostart": True,
}

# The owner's guard rules (issue #97). Read-only towards the PC: no power, fan or clock setting is touched.
GUARD_CPU_STOP_C = 88.0        # stop the engine at this CPU temperature
GUARD_GPU_STOP_C = 83.0        # stop the engine at this GPU temperature
GUARD_AC_GRACE_S = 3.0         # a charger drop longer than this stops the engine; shorter ones are blips
GUARD_UNKNOWN_S = 3.0          # a temperature that cannot be read for this long stops the engine (fail-safe)
GUARD_WARMUP_S = 10.0          # no unknown-reading stop in the first seconds of a run (sensors still warming up)
GUARD_COOL_CPU_C = 84.0        # restart: CPU under this ...
GUARD_COOL_GPU_C = 80.0        # ... and GPU under this ...
GUARD_RESTART_ABSENT_S = 15.0  # ... with no engine for this long ...
GUARD_RESTART_AC_S = 10.0      # ... and AC online for this long ...
GUARD_RESTART_COOL_S = 15.0    # ... and both temperatures under the limits for this long
GUARD_MAX_STARTS = 3           # at most this many starts ...
GUARD_RESTART_WINDOW_S = 1800.0  # ... in this window, then auto restart is paused

MODELS_TTL_S = 10.0            # GET /api/models rescans at most this often
GGUF_PREFIX_SIZES = (1 << 20, 16 << 20)  # header prefixes tried by the GGUF reader (1 MiB, then 16 MiB)

_lock = threading.RLock()
_cfg = dict(DEFAULT_CONFIG)
_proc = None
_proc_started = 0
_want_running = not EXTERNAL
_adopted = False            # an engine already on the port when the proxy started: running, not managed
_adopted_at = 0.0
_log_from = 0               # engine.log offset at the last spawn, so a crash detail shows only this run's line
_snap = {"engine": None, "models": None, "gpu": None, "gpu_card_source": "none", "cpu": None, "fan": None,
         "engine_up": False, "ts": 0}
_counters = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
_win_lock = threading.RLock()        # serializes the one PDH query and the one NVML handle
_pdh = {"open": False, "ok": False}  # lazily opened PDH query: thermal zones + processor counters
_nvml = {"open": False, "ok": False}  # lazily opened NVML handle: GPU temperature
_last_activity_ts = time.time()
_idle_sleeping = False
_waking = False
_wake_lock = threading.Lock()
_models_cache = {"key": None, "ts": 0.0, "result": None}
_models_error = None             # the last model_dirs scan error (managed mode)
_external_models_error = None    # the live engine's /v1/models error (external mode)


def _now():
    """Clock for the live-request registry: tests pass explicit `now` values or patch this."""
    return time.time()


INFERENCE_PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/completions")


def _content_chars(content):
    """Best-effort character length of a message/system content string or list of blocks."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        chars = 0
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    chars += len(part["text"])
                elif isinstance(part.get("thinking"), str):
                    chars += len(part["thinking"])
                elif isinstance(part.get("content"), (str, list)):
                    chars += _content_chars(part["content"])
                elif "input" in part:
                    chars += len(json.dumps(part["input"]))
                else:
                    chars += len(str(part))
            else:
                chars += len(str(part))
        return chars
    return len(str(content or ""))


def _prompt_estimate(j):
    """(prompt_tokens_est, prompt_chars) for a request body, by the chars//4 method.

    Counts `system`, `tools`, and `messages` (both plain string and list-of-blocks content)
    or `prompt` for `/v1/completions`.
    """
    if not isinstance(j, dict):
        return 0, 0
    chars = 0
    if "system" in j and j["system"]:
        chars += _content_chars(j["system"])
    if isinstance(j.get("tools"), list) and j["tools"]:
        try:
            chars += len(json.dumps(j["tools"]))
        except Exception:
            chars += len(str(j["tools"]))
    msgs = j.get("messages")
    if isinstance(msgs, list):
        toks = chars // 4
        for m in msgs:
            if isinstance(m, dict):
                n = _content_chars(m.get("content", ""))
                if isinstance(m.get("reasoning_content"), str):
                    n += len(m["reasoning_content"])
                if isinstance(m.get("tool_calls"), list):
                    try:
                        n += len(json.dumps(m["tool_calls"]))
                    except Exception:
                        n += len(str(m["tool_calls"]))
            else:
                n = len(str(m))
            chars += n
            toks += n // 4
        return toks, chars
    if j.get("prompt"):
        n = len(str(j["prompt"]))
        chars += n
        return chars // 4, chars
    return chars // 4, chars


def _sse_text_estimate(line):
    """Best-effort generated-token estimate for one SSE line: delta text chars // 4.

    Handles OpenAI `chat.completion.chunk` deltas (`content`, `text`, `reasoning_content`,
    `tool_calls`) and Anthropic `content_block_delta` (`text`, `thinking`, `partial_json`).
    Anything unparsable, `[DONE]`, `event:` and comment lines estimate 0.
    """
    if not line:
        return 0
    text = line.decode("utf-8", "replace") if isinstance(line, (bytes, bytearray)) else str(line)
    text = text.strip()
    if not text or text.startswith(":"):
        return 0
    if text.startswith("data:"):
        text = text[5:].strip()
    if not text or text == "[DONE]":
        return 0
    try:
        obj = json.loads(text)
    except Exception:
        return 0
    if not isinstance(obj, dict):
        return 0
    chars = 0
    for ch in obj.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        delta = ch.get("delta")
        if isinstance(delta, dict):
            for k in ("content", "text", "reasoning_content"):
                v = delta.get(k)
                if isinstance(v, str):
                    chars += len(v)
            for tc in delta.get("tool_calls") or []:
                if isinstance(tc, dict):
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if isinstance(fn.get("name"), str):
                            chars += len(fn["name"])
                        if isinstance(fn.get("arguments"), str):
                            chars += len(fn["arguments"])
        v = ch.get("text")
        if isinstance(v, str):
            chars += len(v)
    delta = obj.get("delta")
    if isinstance(delta, dict):
        for k in ("text", "thinking", "partial_json"):
            v = delta.get(k)
            if isinstance(v, str):
                chars += len(v)
    msg = obj.get("message")
    if isinstance(msg, dict):
        for part in msg.get("content") or []:
            if isinstance(part, dict):
                for k in ("text", "thinking"):
                    v = part.get(k)
                    if isinstance(v, str):
                        chars += len(v)
    return max(1, chars // 4) if chars else 0


def _int_or_none(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def _float_or_none(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return None


def _extract_usage_and_timings(data):
    """Extract exact token counts and prefill/decode rates from an SSE line or buffered JSON."""
    if not data:
        return {}
    if isinstance(data, dict):
        obj = data
    else:
        text = data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data)
        text = text.strip()
        if text.startswith(": strata-metrics "):
            text = text.removeprefix(": strata-metrics ")
        elif not text or text.startswith(":"):
            return {}
        elif text.startswith("data:"):
            text = text[5:].strip()
        if not text or text == "[DONE]":
            return {}
        try:
            obj = json.loads(text)
        except Exception:
            return {}
    if not isinstance(obj, dict):
        return {}

    out = {}
    if isinstance(obj.get("error"), dict):
        message = obj["error"].get("message")
        out["stream_error"] = message if isinstance(message, str) else "engine stream error"
    usage = obj.get("usage")
    msg_usage = (obj.get("message") or {}).get("usage") if isinstance(obj.get("message"), dict) else None
    for u in (msg_usage, usage):
        if not isinstance(u, dict):
            continue
        for k in ("prompt_tokens", "input_tokens"):
            iv = _int_or_none(u.get(k))
            if iv is not None:
                out["prompt_tokens"] = iv
                break
        for k in ("completion_tokens", "output_tokens"):
            iv = _int_or_none(u.get(k))
            if iv is not None:
                out["completion_tokens"] = iv
                break
        pf_tps = _float_or_none(u.get("prefill_tokens_per_second"))
        if pf_tps is not None and pf_tps > 0:
            out["prefill_tok_s"] = round(pf_tps, 1)
        dc_tps = _float_or_none(u.get("decode_tokens_per_second"))
        if dc_tps is not None and dc_tps > 0:
            out["decode_tok_s"] = round(dc_tps, 1)
        pf_s = _float_or_none(u.get("prefill_seconds"))
        dc_s = _float_or_none(u.get("decode_seconds"))
        if pf_s is not None:
            out["prefill_seconds"] = pf_s
        if dc_s is not None:
            out["decode_seconds"] = dc_s
        if "decode_tok_s" not in out and dc_s and dc_s > 0 and "completion_tokens" in out:
            out["decode_tok_s"] = round(out["completion_tokens"] / dc_s, 1)

    timings = obj.get("timings")
    if isinstance(timings, dict):
        for key in ("engine_request_id", "prompt_tokens", "completion_tokens", "reasoning_tokens",
                    "uncached_tokens", "drafts_per_step_cap", "drafted_tokens", "accepted_draft_tokens",
                    "verify_steps", "verified_positions", "proposed_draft_tokens", "tested_draft_tokens",
                    "dflash2_trimmed_drafts", "dflash2_gpu_tap_rows", "dflash2_disk_cache_enabled"):
            value = _int_or_none(timings.get(key))
            if value is not None and value >= 0:
                out[key] = value
        df2_threshold = _float_or_none(timings.get("dflash2_confidence_threshold"))
        if df2_threshold is not None:
            out["dflash2_confidence_threshold"] = df2_threshold
        by_position = timings.get("draft_acceptance_by_position")
        if isinstance(by_position, list):
            out["draft_acceptance_by_position"] = by_position
        if isinstance(timings.get("bell_enabled"), bool):
            out["bell_enabled"] = timings["bell_enabled"]
        method = timings.get("speculation_method")
        if method in ("mtp", "dflash2", "none"):
            out["speculation_method"] = method
        for key in ("prefill_tok_s", "decode_tok_s"):
            if key in timings:
                rate = _float_or_none(timings[key])
                if rate is not None and rate > 0:
                    out[key] = round(rate, 1)
        ctok = _int_or_none(timings.get("cached_tokens"))
        if ctok is not None and ctok >= 0:
            out["cached_tokens"] = ctok
        pf_ms = _float_or_none(timings.get("prefill_ms"))
        dc_ms = _float_or_none(timings.get("decode_ms"))
        for key in ("prefill_ms", "prefill_work_ms", "disk_restore_ms", "decode_ms",
                    "verify_ms", "draft_ms", "rollback_ms", "dflash2_drafted", "dflash2_accepted"):
            value = _float_or_none(timings.get(key))
            if value is not None:
                out[key] = value
        if ctok is not None and ctok >= 0 and "prompt_tokens" in out:
            uncached = max(0, out["prompt_tokens"] - ctok)
            if uncached == 0:
                out.pop("prefill_tok_s", None)
            elif "prefill_tok_s" not in timings and "prefill_tok_s" not in out and pf_ms and pf_ms > 0:
                out["prefill_tok_s"] = round(uncached / (pf_ms / 1000.0), 1)
        if "decode_tok_s" not in out and dc_ms and dc_ms > 0 and "completion_tokens" in out:
            out["decode_tok_s"] = round(out["completion_tokens"] / (dc_ms / 1000.0), 1)
    return out


def _usage_completion_tokens(data):
    """`usage.completion_tokens` / `output_tokens` from a buffered JSON body, or None."""
    return _extract_usage_and_timings(data).get("completion_tokens")


class RequestTrace:
    """One SQLite database per proxy. Local timestamps are Unix seconds."""

    def __init__(self, path):
        self.path = path
        self.run_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.db = None
        self.retry_at = 0.0
        self.error = None

    def _connect(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        db = sqlite3.connect(self.path, timeout=0.25, check_same_thread=False)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS requests (
                    run_id TEXT NOT NULL, request_id INTEGER NOT NULL, session_id TEXT,
                    started_at REAL NOT NULL, ended_at REAL, path TEXT NOT NULL,
                    state TEXT NOT NULL, http_status INTEGER,
                    request_headers TEXT NOT NULL, response_headers TEXT, result TEXT,
                    PRIMARY KEY (run_id, request_id)
                );
                CREATE INDEX IF NOT EXISTS requests_by_session ON requests(session_id, started_at);
                CREATE INDEX IF NOT EXISTS requests_by_time ON requests(started_at);
                CREATE TABLE IF NOT EXISTS request_events (
                    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, request_id INTEGER NOT NULL,
                    at REAL NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL, system_zlib BLOB,
                    FOREIGN KEY (run_id, request_id) REFERENCES requests(run_id, request_id)
                );
                CREATE INDEX IF NOT EXISTS events_by_request ON request_events(run_id, request_id, id);
                CREATE TABLE IF NOT EXISTS trace_blobs (
                    digest BLOB PRIMARY KEY, bytes_zlib BLOB NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS trace_blocks (
                    run_id TEXT NOT NULL, request_id INTEGER NOT NULL, direction TEXT NOT NULL,
                    seq INTEGER NOT NULL, at REAL NOT NULL, digest BLOB NOT NULL,
                    PRIMARY KEY (run_id, request_id, direction, seq),
                    FOREIGN KEY (run_id, request_id) REFERENCES requests(run_id, request_id),
                    FOREIGN KEY (digest) REFERENCES trace_blobs(digest)
                ) WITHOUT ROWID;
            """)
            with db:
                db.execute("""
                    UPDATE requests SET state='interrupted'
                    WHERE ended_at IS NULL AND run_id != ?
                """, (self.run_id,))
        except Exception:
            db.close()
            raise
        return db

    def open(self):
        self._write()

    def _write(self, *statements):
        with self.lock:
            if time.monotonic() < self.retry_at:
                return
            try:
                if self.db is None:
                    self.db = self._connect()
                with self.db:
                    for sql, params in statements:
                        self.db.execute(sql, params)
                self.error = None
            except (OSError, sqlite3.Error) as exc:
                if self.error != str(exc):
                    print(f"[strata-studio] request trace write failed: {exc}", flush=True)
                self.error = str(exc)
                # Existing requests may still have a parent row after a failed write.
                # Apply backoff only when the database itself could not be opened.
                if self.db is None:
                    self.retry_at = time.monotonic() + 5

    def block_rows(self, rid, direction, seq, at, data):
        digest = hashlib.sha256(data).digest()
        return (
            ("INSERT OR IGNORE INTO trace_blobs VALUES (?, ?)", (digest, zlib.compress(data))),
            ("""INSERT INTO trace_blocks
                SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS
                (SELECT 1 FROM requests WHERE run_id=? AND request_id=?)
                """, (self.run_id, rid, direction, seq, at, digest, self.run_id, rid)),
        )

    def start(self, rec, body, headers, session_id):
        at = rec["started_at"]
        rid = rec["id"]
        statements = [("""
            INSERT INTO requests VALUES (?, ?, ?, ?, NULL, ?, ?, NULL, ?, NULL, NULL)
        """, (self.run_id, rid, session_id, at, rec["path"], rec["state"], json.dumps(headers))),
            self.event_row(rec, "start", at)]
        body = body or b""
        size = 32 * 1024
        for seq, offset in enumerate(range(0, len(body), size)):
            statements.extend(self.block_rows(rid, "request", seq, at, body[offset:offset + size]))
        self._write(*statements)

    def event_row(self, rec, kind, at, state=None):
        compressed = zlib.compress(json.dumps(state, separators=(",", ":")).encode()) if state is not None else None
        return ("""
            INSERT INTO request_events(run_id, request_id, at, kind, data, system_zlib)
            SELECT ?, ?, ?, ?, ?, ?
            WHERE EXISTS (SELECT 1 FROM requests WHERE run_id=? AND request_id=?)
        """, (self.run_id, rec["id"], at, kind, json.dumps(rec, separators=(",", ":")),
              compressed, self.run_id, rec["id"]))

    def event(self, rec, kind, at, state=None):
        self._write(self.event_row(rec, kind, at, state))

    def response(self, rid, status, headers):
        self._write(("""
            UPDATE requests SET http_status=?, response_headers=? WHERE run_id=? AND request_id=?
        """, (status, json.dumps(headers), self.run_id, rid)))

    def chunk(self, rid, seq, data):
        if data:
            self._write(*self.block_rows(rid, "response", seq, _now(), data))

    def finish(self, rec, state):
        self._write(("""
            UPDATE requests SET ended_at=?, state=?, http_status=?, result=?
            WHERE run_id=? AND request_id=?
        """, (rec["ended_at"], rec["state"], rec["http_status"], json.dumps(rec),
              self.run_id, rec["id"])), self.event_row(rec, "finish", rec["ended_at"], state))


def _trace_headers(headers):
    # Preserve wire metadata while excluding authentication and cookie material.
    safe = {"accept", "content-type", "content-encoding", "content-length", "date",
            "user-agent", "anthropic-version", "anthropic-beta", "x-request-id", "x-strata-session-id",
            "x-strata-metrics"}
    return [(k, v) for k, v in headers.items() if k.lower() in safe]


class LiveRequests:
    """Proxy-side registry of engine requests this proxy forwarded (PolyStrata-monitor style).

    The engine feed cannot say prefill from decode (`pos` freezes during prefill, counters jump
    at completion), so the phase comes from the proxy's own view: a record is created at
    forward time in state `prefill` (or `queued` behind an older request), the first streamed
    chunk moves it to `decode`, and completion fills times, status and usage. One request is
    prefill/decode at a time from the proxy's point of view; later ones wait as `queued` and
    the oldest is promoted when the active one ends. Finished records (completed or error)
    move to a recent list, newest first, capped at 12.

    /api/stats exposes `live_requests` as {"active": record|None, "queued": [record],
    "recent": [record]}; each record carries id, path, state, started_at (epoch s), elapsed_s
    (at stats-build time; wall_s once ended), first_token_s (null until decode),
    prompt_chars, prompt_tokens_est, gen_tokens_est, completion_tokens_est (buffered `usage`
    when parsed, else null), stream, http_status, error and ended_at. All methods are
    thread-safe; `now` is an explicit epoch float (default `_now()`) so tests use a fake clock.
    """

    def __init__(self, cap=12, trace=None):
        self._lock = threading.Lock()
        self._cap = cap
        self.trace = trace
        self._next = 1
        self._inflight = {}
        self._recent = []

    def start(self, path, prompt_tokens_est=0, prompt_chars=0, stream=False, now=None,
              body=None, headers=(), session_id=None):
        with self._lock:
            rid = self._next
            self._next += 1
            self._inflight[rid] = {
                "id": rid, "path": path, "started_at": float(now if now is not None else _now()),
                "prompt_tokens_est": int(prompt_tokens_est or 0), "prompt_chars": int(prompt_chars or 0),
                "prompt_tokens": None, "completion_tokens": None, "cached_tokens": None,
                "prefill_tok_s": None, "decode_tok_s": None,
                "stream": bool(stream), "state": "queued" if self._inflight else "prefill",
                "first_token_at": None, "gen_tokens_est": 0, "completion_tokens_est": None,
                "http_status": None, "error": None, "ended_at": None, "_ticks": [],
            }
            if self.trace is not None:
                rec = self._inflight[rid]
                self.trace.start(self._view(rec, rec["started_at"]), body, headers, session_id)
            return rid

    def sample(self, state, at):
        if self.trace is None:
            return
        with self._lock:
            active = min(self._inflight.values(), key=lambda row: row["id"], default=None)
            if active is not None:
                rec = self._view(active, at)
                _apply_engine_metrics(rec, state.get("engine") or {})
                self.trace.event(rec, "sample", at, state)

    def set_prompt_tokens(self, rid, prompt_tokens):
        if prompt_tokens is None:
            return False
        with self._lock:
            rec = self._inflight.get(rid)
            if rec is None:
                return False
            pt = max(0, int(prompt_tokens))
            rec["prompt_tokens"] = pt
            rec["prompt_tokens_est"] = pt
            return True

    def note_chunk(self, rid, gen_est=0, now=None):
        with self._lock:
            rec = self._inflight.get(rid)
            if rec is None:
                return False
            t = float(now if now is not None else _now())
            gen_est = max(0, int(gen_est or 0))
            if gen_est > 0:
                first = rec["first_token_at"] is None
                if first:
                    rec["first_token_at"] = t
                rec["state"] = "decode"
                rec["gen_tokens_est"] += gen_est
                ticks = rec["_ticks"]
                ticks.append((t, gen_est))
                cutoff = t - 4.0
                while ticks and ticks[0][0] < cutoff:
                    ticks.pop(0)
                if first and self.trace is not None:
                    self.trace.event(self._view(rec, t), "first_token", t)
            return True

    def finish(self, rid, http_status=None, error=None, prompt_tokens=None, completion_tokens=None,
               cached_tokens=None, prefill_tok_s=None, decode_tok_s=None, now=None, metrics=None):
        with self._lock:
            rec = self._inflight.pop(rid, None)
            if rec is None:
                return None
            ended = float(now if now is not None else _now())
            rec["ended_at"] = ended
            rec["http_status"] = http_status
            if error is None and http_status is not None and not 200 <= int(http_status) < 300:
                error = f"HTTP {http_status}"
            rec["error"] = str(error) if error is not None else None
            ok = rec["error"] is None and http_status is not None and 200 <= int(http_status) < 300
            rec["state"] = "completed" if ok else "error"
            if prompt_tokens is not None:
                rec["prompt_tokens"] = int(prompt_tokens)
                rec["prompt_tokens_est"] = int(prompt_tokens)
            if completion_tokens is not None:
                rec["completion_tokens"] = int(completion_tokens)
                rec["completion_tokens_est"] = int(completion_tokens)
                rec["gen_tokens_est"] = int(completion_tokens)
            if cached_tokens is not None:
                rec["cached_tokens"] = max(0, int(cached_tokens))
            had_first = rec["first_token_at"] is not None
            if rec["first_token_at"] is None:
                rec["first_token_at"] = ended   # buffered response: first read is at completion
            dc_s = ended - rec["first_token_at"]
            gen = rec["completion_tokens"] if rec["completion_tokens"] is not None else rec["gen_tokens_est"]
            if prefill_tok_s is not None:
                val = float(prefill_tok_s)
                rec["prefill_tok_s"] = round(val, 1) if 0 < val <= 1_000_000 else None
            if decode_tok_s is not None:
                rec["decode_tok_s"] = round(float(decode_tok_s), 1)
            elif ok and rec["stream"] and had_first and dc_s > 0 and gen > 0:
                rec["decode_tok_s"] = round(gen / dc_s, 1)
            self._recent.insert(0, rec)
            del self._recent[self._cap:]
            if self._inflight and not any(r["state"] in ("prefill", "decode") for r in self._inflight.values()):
                oldest = min(self._inflight.values(), key=lambda r: r["id"])
                if oldest["state"] == "queued":
                    oldest["state"] = "prefill"
                    if self.trace is not None:
                        self.trace.event(self._view(oldest, ended), "promoted", ended)
            view = self._view(rec, ended)
            if self.trace is not None:
                state = dict(_snap)
                engine = state.get("engine") or {}
                metrics = dict(metrics or {})
                if "speculation_method" not in metrics and "dflash2_drafted" in metrics:
                    if engine.get("mtp") is True:
                        metrics["speculation_method"] = "mtp"
                    elif engine.get("dflash2_enabled") is True:
                        metrics["speculation_method"] = "dflash2"
                    metrics.setdefault("drafted_tokens", metrics["dflash2_drafted"])
                    if "dflash2_accepted" in metrics:
                        metrics.setdefault("accepted_draft_tokens", metrics["dflash2_accepted"])
                self.trace.finish({**view, "engine_metrics": metrics}, state)
            return view

    def get(self, rid, now=None):
        with self._lock:
            rec = self._inflight.get(rid)
            if rec is None:
                return None
            return self._view(rec, float(now if now is not None else _now()))

    def reset(self):
        with self._lock:
            self._next, self._inflight, self._recent = 1, {}, []

    @staticmethod
    def _view(rec, now):
        ended = rec["ended_at"]
        elapsed = round(max(0.0, (ended if ended is not None else now) - rec["started_at"]), 3)
        ft = rec["first_token_at"]
        live_dc = rec.get("decode_tok_s")
        if ended is None and rec["state"] == "decode" and live_dc is None:
            ticks = rec.get("_ticks") or []
            if len(ticks) >= 2 and (now - ticks[-1][0]) <= 3.0 and (ticks[-1][0] - ticks[0][0]) >= 0.4:
                span = max(0.25, ticks[-1][0] - ticks[0][0])
                live_dc = round(sum(x[1] for x in ticks) / span, 1)
            elif ft is not None and (now - ft) > 0.1 and rec["gen_tokens_est"] > 0:
                live_dc = round(rec["gen_tokens_est"] / (now - ft), 1)
        return {
            "id": rec["id"], "path": rec["path"], "state": rec["state"],
            "started_at": rec["started_at"], "elapsed_s": elapsed,
            "first_token_s": round(ft - rec["started_at"], 3) if ft is not None else None,
            "prompt_tokens_est": rec["prompt_tokens_est"], "prompt_chars": rec["prompt_chars"],
            "prompt_tokens": rec.get("prompt_tokens"),
            "completion_tokens": rec.get("completion_tokens"),
            "cached_tokens": rec.get("cached_tokens"),
            "gen_tokens_est": rec["gen_tokens_est"], "completion_tokens_est": rec["completion_tokens_est"],
            "prefill_tok_s": rec.get("prefill_tok_s"),
            "decode_tok_s": live_dc,
            "stream": rec["stream"], "http_status": rec["http_status"], "error": rec["error"],
            "ended_at": ended, "wall_s": elapsed if ended is not None else None,
        }

    def snapshot(self, now=None):
        now = float(now if now is not None else _now())
        with self._lock:
            inflight = [self._inflight[k] for k in sorted(self._inflight)]
            active = inflight[0] if inflight else None
            return {
                "active": self._view(active, now) if active else None,
                "queued": [self._view(r, now) for r in inflight[1:] if r["state"] == "queued"],
                "recent": [self._view(r, now) for r in self._recent],
            }


_live = LiveRequests()


# --------------------------------------------------------------------------- config

def default_config():
    """A deep copy of DEFAULT_CONFIG (it holds a nested dict, so a shallow copy would share it)."""
    return json.loads(json.dumps(DEFAULT_CONFIG))


def family_of(c):
    """The engine family a config asks for; anything unknown is the Inkling default."""
    f = str((c or {}).get("engine") or "inkling")
    return f if f in FAMILIES else "inkling"


def merge_config(base, upd):
    """Merge a partial config into `base` in place and return it. Unknown keys are ignored.

    The nested keys are merged one level (`qwen4`) so a UI that only knows the flat Inkling
    keys cannot wipe the Qwen4 block, and a partial `qwen4` patch keeps the other fields.
    """
    if not isinstance(upd, dict):
        return base
    for k, v in upd.items():
        if k not in DEFAULT_CONFIG:
            continue
        if k == "qwen4":
            if isinstance(v, dict):
                q = dict(base.get("qwen4") or {})
                for kk, vv in v.items():
                    if kk not in QWEN4_DEFAULTS:
                        continue
                    if kk == "env" and isinstance(vv, dict):
                        # Merge key-wise: a settings save that does not know a key (the disk-KV
                        # dir, the zero-row PLE cache) must not wipe it; "" or None deletes it.
                        merged = {str(k): str(val) for k, val in (q.get("env") or {}).items()}
                        for ek, ev in vv.items():
                            if ev is None or ev == "":
                                merged.pop(str(ek), None)
                            else:
                                merged[str(ek)] = str(ev)
                        q[kk] = merged
                    else:
                        q[kk] = vv
                base["qwen4"] = q
        elif k == "engine":
            if v in FAMILIES:
                base["engine"] = v
        elif k == "model_dirs":
            if isinstance(v, list):
                base["model_dirs"] = [str(x) for x in v if str(x).strip()]
        else:
            base[k] = v
    return base


def load_cfg():
    global _cfg
    cfg = default_config()
    try:
        with open(CONFIG_PATH, encoding="utf-8-sig") as f:
            saved = json.load(f)
        _cfg = merge_config(cfg, saved) if isinstance(saved, dict) else cfg
    except Exception:
        _cfg = cfg


def save_cfg():
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(_cfg, f, indent=2)
    except Exception:
        pass


def copy_cfg():
    with _lock:
        return json.loads(json.dumps(_cfg))


# --------------------------------------------------------------------------- GGUF header

class GgufTruncated(Exception):
    """The buffer ends before the header does: the caller may retry with a longer prefix."""


def _gguf_str(b, p):
    if p + 8 > len(b):
        raise GgufTruncated()
    (n,) = struct.unpack_from("<Q", b, p)
    p += 8
    if n > (1 << 24) or p + n > len(b):
        raise GgufTruncated()
    return b[p:p + n].decode("utf-8", "replace"), p + n


def _gguf_scalar(b, p, t):
    """One GGUF metadata value at `p` (types as in src/main.rs: Cursor::meta_val)."""
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
           6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}.get(t)
    if fmt is not None:
        sz = struct.calcsize(fmt)
        if p + sz > len(b):
            raise GgufTruncated()
        (v,) = struct.unpack_from(fmt, b, p)
        return (bool(v) if t == 7 else v), p + sz
    if t == 8:
        return _gguf_str(b, p)
    if t == 9:
        if p + 12 > len(b):
            raise GgufTruncated()
        et, cnt = struct.unpack_from("<IQ", b, p)
        p += 12
        if cnt > (1 << 24):
            raise GgufTruncated()
        arr = []
        for _ in range(cnt):
            v, p = _gguf_scalar(b, p, et)
            arr.append(v)
        return arr, p
    raise ValueError(f"unknown GGUF value type {t}")


def gguf_meta(data, want=None):
    """The key/value header of a GGUF file (`data` = its first bytes). Raises GgufTruncated/ValueError.

    `want` (a set of keys) stops the parse as soon as one is found: the tokenizer arrays behind
    `general.architecture` are large and a model picker only needs the one key.
    """
    if len(data) < 24 or data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    version, _n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    p, meta = 24, {}
    for _ in range(n_kv):
        k, p = _gguf_str(data, p)
        if p + 4 > len(data):
            raise GgufTruncated()
        (t,) = struct.unpack_from("<I", data, p)
        v, p = _gguf_scalar(data, p + 4, t)
        meta[k] = v
        if want is not None and k in want:
            return meta
    return meta


def gguf_arch(path):
    """`general.architecture` of a model file, or None when it cannot be read."""
    for size in GGUF_PREFIX_SIZES:
        try:
            with open(path, "rb") as f:
                data = f.read(size)
            return gguf_meta(data, want=("general.architecture",)).get("general.architecture")
        except GgufTruncated:
            continue
        except Exception:
            return None
    return None


def family_of_arch(arch):
    """`qwen4exp` is the Qwen4 path (src/qwen4.rs: `arch != "qwen4exp"`); anything else is Inkling."""
    return "qwen4" if str(arch or "") == "qwen4exp" else "inkling"


# --------------------------------------------------------------------------- models on disk

def has_sidecar(path):
    """True when <model>.gguf.ple-*.bin sits next to the model (src/qwen4_ple.rs writes that name)."""
    d, base = os.path.dirname(path), os.path.basename(path) + ".ple-"
    try:
        return any(f.startswith(base) and f.endswith(".bin") for f in os.listdir(d))
    except OSError:
        return False


def scan_models(dirs):
    """Every *.gguf under `dirs` (recursive), with the family from the GGUF header."""
    models, errors, seen = [], [], set()
    for d in dirs:
        d = str(d)
        if not os.path.isdir(d):
            errors.append(f"{d}: not a directory")
            continue
        try:
            for root, subdirs, files in os.walk(d):
                subdirs[:] = sorted(s for s in subdirs if not s.startswith("."))
                for fn in sorted(files):
                    if not fn.lower().endswith(".gguf"):
                        continue
                    path = os.path.join(root, fn)
                    if path in seen:
                        continue
                    seen.add(path)
                    try:
                        st = os.stat(path)
                        size, modified = int(st.st_size), int(st.st_mtime)
                    except OSError:
                        size, modified = 0, 0
                    family = family_of_arch(gguf_arch(path))
                    models.append({
                        "id": hashlib.sha1(path.encode("utf-8", "replace")).hexdigest(),
                        "name": fn[:-5],
                        "path": path,
                        "family": family,
                        "size_bytes": size,
                        "modified": modified,
                        "sidecar": has_sidecar(path) if family == "qwen4" else None,
                    })
        except Exception as e:
            errors.append(f"{d}: {e}")
    models.sort(key=lambda m: (m["name"].lower(), m["path"].lower()))
    return {"models": models, "dirs": [str(d) for d in dirs], "error": "; ".join(errors) or None}


def models_list(force=False):
    """The /api/models answer, cached for MODELS_TTL_S (a picker opening twice does not rescan)."""
    global _models_error
    with _lock:
        dirs = tuple(str(d) for d in (_cfg.get("model_dirs") or []))
        cache = _models_cache
        if (not force and cache["result"] is not None and cache["key"] == dirs
                and time.time() - cache["ts"] < MODELS_TTL_S):
            return cache["result"]
    res = scan_models(dirs)
    with _lock:
        _models_error = res.get("error")
        _models_cache.update(key=dirs, ts=time.time(), result=res)
    return res


# --------------------------------------------------------------------------- command lines

def _fmt_num(x):
    """A number for a command line: 4 for 4, 4.2 for 4.2."""
    f = float(x)
    return str(int(f)) if f == int(f) else ("%g" % f)


def build_args_inkling(c):
    a = [EXE, "--serve", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
         "--model", c["model"], "--kv", c["kv"], "--max-context", str(int(c["max_context"])),
         "--zha-pool", str(int(c["zha_pool"])), "--zha-max-sel", str(int(c["zha_max_sel"])),
         "--vram-reserve-mib", str(int(c["vram_reserve_mib"])), "--threads", str(int(c["threads"])),
         "--prefill-batch", str(int(c["prefill_batch"])), "--tail-skip", str(int(c["tail_skip"])),
         "--max-draft", str(int(c["max_draft"])), "--draft-conf", str(float(c["draft_conf"]))]
    if c.get("use_df2"):
        a += ["--use-df2"]
        if c.get("draft_model"):
            a += ["--draft-model", c["draft_model"]]
    if c.get("use_zha"):
        a += ["--use-zha"]
        if c.get("zha"):
            a += ["--zha", c["zha"]]
    if not c.get("expert_swaps", True):
        a += ["--no-expert-swaps"]
    if c.get("loop_bf16"):
        a += ["--loop-bf16"]
    if c.get("attn_requant") and c["attn_requant"] != "none":
        a += ["--attn-requant", c["attn_requant"]]
    if int(c.get("gpu_experts", 0)) > 0:
        a += ["--gpu-experts", str(int(c["gpu_experts"]))]
    return a


def _total_ram_gb():
    """Total physical RAM in decimal GB (the engine's budget formula divides by 1e9 too). 0 if unreadable."""
    try:
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = _MS()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return ms.ullTotalPhys / 1e9
    except Exception:
        pass
    return 0.0


def qwen4_config(c):
    """The Qwen4 block of a config with every default filled in."""
    q = json.loads(json.dumps(QWEN4_DEFAULTS))
    q.update((c or {}).get("qwen4") or {})
    return q


def build_args_qwen4(c):
    """`strata8gb --qwen4 <model> ...`: --qwen4 must be the first argument (src/main.rs, fn main)."""
    q = qwen4_config(c)
    a = [EXE, "--qwen4", str(q["model"]), "--serve", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
         "--ctx", str(int(q["max_context"])), "--kv", str(q["kv"]),
         "--mtp" if q.get("mtp", True) else "--no-mtp"]
    vlim = float(q.get("vram_limit_gb") or 0)
    rlim = float(q.get("ram_limit_gb") or 0)
    kf = float(q.get("ram_keep_free_gb") or 0)
    ir = q.get("idle_ram_release_s")
    if vlim > 0:
        a += ["--vram-limit-gb", _fmt_num(vlim)]
    if rlim > 0:
        a += ["--ram-limit-gb", _fmt_num(rlim)]
    if kf > 0:
        a += ["--ram-keep-free-gb", _fmt_num(kf)]
    if ir is not None and int(ir) >= 0:
        a += ["--idle-ram-release-s", str(int(ir))]
    ecache = float(q.get("expert_cache_gb") or 0)
    if vlim <= 0 and ecache > 0:
        a += ["--expert-cache-gb", _fmt_num(ecache)]
    if float(q.get("host_cache_gb") or 0) > 0:
        a += ["--host-cache-gb", _fmt_num(q["host_cache_gb"])]
    if int(q.get("chunk") or 0) > 0:
        a += ["--chunk", str(int(q["chunk"]))]
    if int(q.get("threads") or 0) > 0:
        a += ["--threads", str(int(q["threads"]))]
    return a


def build_args(c):
    """The command line of the family the config names."""
    return build_args_qwen4(c) if family_of(c) == "qwen4" else build_args_inkling(c)


def engine_env(c):
    """The child environment: os.environ plus qwen4.env (None = inherit, for the Inkling family)."""
    if family_of(c) != "qwen4":
        return None
    q = qwen4_config(c)
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (q.get("env") or {}).items()})
    kv_dir = str(q.get("kv_disk_dir") or "").strip()
    if kv_dir:
        env["QWEN4_KV_DISK_DIR"] = kv_dir
        env["QWEN4_KV_DISK_GB"] = str(max(1, int(q.get("kv_disk_gb") or 100)))
    return env


# --------------------------------------------------------------------------- engine process

def engine_running():
    if EXTERNAL:
        return bool(_snap.get("engine_up"))
    if _proc is not None and _proc.poll() is None:
        return True
    if _adopted:
        return _port_alive()      # a busy engine still accepts a connection; a dead one closes the port
    return False


def missing_input(c):
    """(what, path) of the first file this config needs that is not there; None when all exist.

    Checked before any spawn: on the PC the module default binary exists, so a unit test (or a
    wrong config) must be refused instead of starting the real engine.
    """
    if not os.path.isfile(EXE):
        return "engine binary", EXE
    if family_of(c) == "qwen4":
        model = str(qwen4_config(c).get("model") or "")
    else:
        model = str((c or {}).get("model") or "")
    if not os.path.isfile(model):
        return "model file", model
    return None


def log_last_line(since=0):
    """The last non-empty line engine.log got after the byte offset `since`, or ""."""
    try:
        with open(LOG_PATH, "rb") as f:
            f.seek(0, 2)
            end = f.tell()
            start = max(int(since), end - 8192)
            if end <= start:
                return ""
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return lines[-1][:400] if lines else ""
    except Exception:
        return ""


def exit_error(code, elapsed, last_line=""):
    """The start result's error when the engine died: exit code, time alive, and its last log line."""
    msg = (f"engine exited with code {code} after {elapsed:.1f} s" if code is not None
           else f"engine was stopped after {elapsed:.1f} s")
    if last_line:
        msg += f": {last_line}"
    else:
        msg += " (see engine.log)"
    return msg


def engine_start(manual=True, wait=True):
    """Start the configured engine.

    `manual=False` is the guard's automatic restart (it does not block on health). A requested
    start (`manual=True`) is always allowed and lifts a paused auto restart. A missing binary or
    model is refused before anything is spawned or recorded.
    """
    global _proc, _proc_started, _want_running, _log_from, _adopted, _last_activity_ts, _idle_sleeping
    if manual:
        with _lock:
            _last_activity_ts = time.time()
            _idle_sleeping = False
    if EXTERNAL:
        return {"ok": False, "error": "engine is managed outside the proxy (STRATA_EXTERNAL_ENGINE=1)"}
    with _lock:
        if engine_running():
            _want_running = True
            return {"ok": True, "already": True, "pid": _proc.pid if _proc is not None else None}
        missing = missing_input(_cfg)
        if missing is not None:
            # Nothing is spawned, _proc stays unchanged and the guard's start cap is not touched.
            return {"ok": False, "error": f"{missing[0]} is missing: {missing[1]}"}
        _want_running = True
        family = family_of(_cfg)
        now = time.time()
        try:
            log = open(LOG_PATH, "ab")
            try:
                _log_from = log.tell()
                proc = subprocess.Popen(build_args(_cfg), stdout=log, stderr=log, env=engine_env(_cfg),
                                        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            finally:
                log.close()          # the child keeps its own handle: one descriptor per start, not one per proxy life
        except Exception as e:
            # A failed launch still counts as a start attempt: three of them pause the auto restart.
            guard_record_start(_guard, manual, now)
            _guard["absent_since"] = now
            return {"ok": False, "error": str(e)}
        _proc, _proc_started, _adopted = proc, now, False
        pid = proc.pid
        st = _guard
        st.update(stop_reason=None, stop_pending=False, absent_since=None, cool_since=None, run_since=None)
        guard_record_start(st, manual, now)
    if not wait:
        return {"ok": True, "pid": pid, "family": family, "ready": False}
    # The Qwen4 engine page-locks ~19 GB of expert weights on load (60 to 80 s); Inkling is up in seconds.
    deadline = time.time() + (180.0 if family == "qwen4" else 30.0)
    while time.time() < deadline:
        time.sleep(0.5)
        try:
            urllib.request.urlopen(ENGINE + "/v1/kv/status", timeout=2).read()
            return {"ok": True, "pid": pid, "family": family, "ready": True}
        except Exception:
            if _proc is None or _proc.poll() is not None:
                code = _proc.poll() if _proc is not None else None
                return {"ok": False, "pid": pid, "exit_code": code,
                        "error": exit_error(code, time.time() - now, log_last_line(_log_from))}
    return {"ok": False, "pid": pid,
            "error": f"engine did not answer /v1/kv/status in {int(deadline - now)}s; "
                     f"pid {pid} is still running, see engine.log"}


def engine_stop(manual=True, for_idle_sleep=False):
    """End the engine process with its whole tree. `manual=False` is a guard stop (the reason stays)."""
    global _proc, _want_running, _adopted, _idle_sleeping
    if EXTERNAL:
        return {"ok": False, "error": "engine is managed outside the proxy (STRATA_EXTERNAL_ENGINE=1)"}
    if for_idle_sleep and engine_running():
        try:
            req = urllib.request.Request(ENGINE + "/v1/kv/flush", data=b"{}", method="POST")
            urllib.request.urlopen(req, timeout=8).read()
        except Exception:
            pass
    with _lock:
        _want_running = False
        _idle_sleeping = bool(for_idle_sleep)
        if manual:
            st = _guard
            st.update(stop_reason=None, stop_pending=False, absent_since=None, cool_since=None, run_since=None)
        if _proc is None:
            # No child of ours: an adopted engine (or a stray one) is ended by image name, as before.
            try:
                subprocess.run(["taskkill", "/F", "/IM", "strata8gb.exe"], capture_output=True)
            except Exception:
                pass
            _adopted = False
            return {"ok": True}
        pid = _proc.pid
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        except Exception as e:
            return {"ok": False, "pid": pid, "error": f"taskkill failed: {e}"}
        try:
            _proc.wait(timeout=8)
        except Exception:
            pass
        _proc, _adopted = None, False
        return {"ok": True, "pid": pid}


def _port_alive():
    """True when something accepts a connection on the engine port (a busy engine still does)."""
    try:
        with socket.create_connection((ENGINE_HOST, ENGINE_PORT), timeout=1.0):
            return True
    except Exception:
        return False


def _adopt_running_engine():
    """At proxy start: never start a second engine next to one that already holds the port.

    A loading engine does not answer /v1/kv/status yet, but it listens, so the port is checked
    first; that engine is adopted as running and not managed, and rule 1 applies once it is gone.
    """
    global _adopted, _adopted_at, _want_running
    if EXTERNAL or not _port_alive():
        return False
    with _lock:
        _adopted, _adopted_at, _want_running = True, time.time(), True
        _snap["engine_up"] = True
    return True


def _startup_action():
    """What main() does at start: adopt an engine already there, autostart one, or stay idle."""
    if _adopt_running_engine():
        return "adopted"
    return "start" if _cfg.get("autostart", True) else "idle"


# --------------------------------------------------------------------------- sensors

def _get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _gpu_nvidia_smi():
    """The gpu card from one nvidia-smi process: only the fallback when the NVML setup failed."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4,
        ).stdout.strip().split(",")
        u, mu, mf, t, p = [x.strip() for x in out]
        return {"util": float(u), "mem_used_mib": float(mu), "mem_free_mib": float(mf),
                "temp_c": float(t), "power_w": float(p)}
    except Exception:
        return None


def gpu_card_from_nvml(raw):
    """The gpu card from raw NVML numbers (percent, bytes, C, milliwatts); units match the old card.

    29085 mW -> 29.09 W, 7577 MiB -> 7577 (the old nvidia-smi card printed MiB and W).
    """
    return {"util": float(raw["util_gpu"]),
            "mem_used_mib": round(raw["mem_used_bytes"] / 1048576),
            "mem_free_mib": round(raw["mem_free_bytes"] / 1048576),
            "temp_c": float(raw["temp_c"]),
            "power_w": round(raw["power_mw"] / 1000.0, 2)}


def _gpu():
    """GPU card numbers: in-process NVML, and nvidia-smi only when the NVML setup itself failed.

    Once NVML is up a failed read leaves the card null: nvidia-smi never runs beside a working NVML.
    """
    if _nvml_open():
        card = nvml_gpu_card()
        return card, ("nvml" if card is not None else "none")
    card = _gpu_nvidia_smi()
    return (card, "nvidia-smi") if card is not None else (None, "none")


def _kelvin_c(v):
    """The Windows thermal-zone counter is Kelvin; a sane reading becomes Celsius, anything else None."""
    try:
        k = float(str(v).replace(",", "."))
    except Exception:
        return None
    c = k - 273.15 if k > 100 else k
    return round(c, 1) if -40.0 <= c <= 150.0 else None


PDH_FMT = 0x200 | 0x1000 | 0x8000    # PDH_FMT_DOUBLE | PDH_FMT_NOSCALE | PDH_FMT_NOCAP100


def _pdh_open():
    """Open the one PDH query (thermal zones + processor counters). False off Windows or on failure."""
    with _win_lock:
        if _pdh["open"]:
            return _pdh["ok"]
        _pdh["open"], _pdh["ok"] = True, False
        if os.name != "nt":
            return False
        try:
            import ctypes.wintypes as wt

            class Fmt(ctypes.Structure):      # PDH_FMT_COUNTERVALUE: CStatus, then the double of the union
                _fields_ = [("CStatus", wt.DWORD), ("longValue", wt.LONG), ("doubleValue", ctypes.c_double)]

            class Item(ctypes.Structure):     # PDH_FMT_COUNTERVALUE_ITEM_W
                _fields_ = [("szName", wt.LPWSTR), ("fmtValue", Fmt)]

            pdh = ctypes.WinDLL("pdh")
            q = wt.HANDLE()
            h = {"pdh": pdh, "q": q, "tz": None, "util": None, "perf": None,
                 "Fmt": Fmt, "Item": Item, "DWORD": wt.DWORD}
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) != 0:
                return False
            # Each counter is optional: one that cannot be added only leaves its reading unknown.
            ok = False
            for key, path in (("tz", r"\Thermal Zone Information(*)\Temperature"),
                              ("util", r"\Processor(_Total)\% Processor Time"),
                              ("perf", r"\Processor Information(_Total)\% Processor Performance"),
                              ("disk_read", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"),
                              ("disk_write", r"\PhysicalDisk(_Total)\Disk Write Bytes/sec"),
                              ("disk_busy", r"\PhysicalDisk(_Total)\% Idle Time")):
                counter = wt.HANDLE()
                if pdh.PdhAddEnglishCounterW(q, path, 0, ctypes.byref(counter)) == 0:
                    h[key] = counter
                    ok = True
            _pdh.update(h, ok=ok)
        except Exception:
            _pdh["ok"] = False
        return _pdh["ok"]


def _pdh_collect():
    try:
        return _pdh["pdh"].PdhCollectQueryData(_pdh["q"]) == 0
    except Exception:
        return False


def _pdh_zones():
    """[(zone name, Kelvin)] from the thermal counter. Called with _win_lock held."""
    if _pdh.get("tz") is None:
        return []
    try:
        size, n = _pdh["DWORD"](8192), _pdh["DWORD"](0)
        buf = ctypes.create_string_buffer(size.value)
        r = _pdh["pdh"].PdhGetFormattedCounterArrayW(_pdh["tz"], PDH_FMT, ctypes.byref(size), ctypes.byref(n),
                                                     ctypes.cast(buf, ctypes.POINTER(_pdh["Item"])))
        if r:
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_pdh["Item"]))
        return [(items[i].szName, items[i].fmtValue.doubleValue) for i in range(n.value)]
    except Exception:
        return []


def _pdh_double(handle):
    """One formatted double counter (called with _win_lock held); None until two collections exist."""
    if handle is None:
        return None
    try:
        v = _pdh["Fmt"]()
        r = _pdh["pdh"].PdhGetFormattedCounterValue(handle, PDH_FMT, None, ctypes.byref(v))
        if r == 0 and v.CStatus in (0, 1):    # PDH_CSTATUS_VALID_DATA / PDH_CSTATUS_NEW_DATA
            return round(float(v.doubleValue), 1)
    except Exception:
        pass
    return None


def pdh_cpu_temp(zones):
    r"""CPU temperature: the zone whose name contains THRM (this PC: \_TZ.THRM; \_TZ.TZ01 is not the CPU)."""
    for name, kelvin in zones:
        if "thrm" in str(name or "").lower():
            return _kelvin_c(kelvin)
    return None


def pdh_sample():
    """One collection of the PDH query: CPU temperature and utilization, in-process (~1.5 ms).

    Returns {"cpu_c", "util", "perf_pct"} or None when PDH is unavailable. No process is started.
    """
    if not _pdh_open():
        return None
    with _win_lock:
        if not _pdh_collect():
            return None
        disk_idle = _pdh_double(_pdh.get("disk_busy"))
        return {"cpu_c": pdh_cpu_temp(_pdh_zones()),
                "util": _pdh_double(_pdh.get("util")),
                "perf_pct": _pdh_double(_pdh.get("perf")),
                "disk": {"read_bytes_s": _pdh_double(_pdh.get("disk_read")),
                         "write_bytes_s": _pdh_double(_pdh.get("disk_write")),
                         "busy_pct": max(0, min(100, 100 - disk_idle)) if disk_idle is not None else None}}


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        ("physical_total", ctypes.c_uint64), ("physical_available", ctypes.c_uint64),
        ("page_total", ctypes.c_uint64), ("page_available", ctypes.c_uint64),
        ("virtual_total", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64),
        ("extended_available", ctypes.c_uint64),
    ]


def _memory():
    if os.name != "nt":
        return None
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return {"total_bytes": status.physical_total,
            "used_bytes": status.physical_total - status.physical_available}


class _ProcessMemoryCountersEx(ctypes.Structure):
    # PROCESS_MEMORY_COUNTERS_EX: the classic counters plus the working-set split. PrivateUsage
    # (private commit bytes) is the last field both layouts share.
    _fields_ = [
        ("cb", ctypes.c_uint32), ("page_fault_count", ctypes.c_uint32),
        ("peak_working_set_size", ctypes.c_size_t), ("working_set_size", ctypes.c_size_t),
        ("quota_peak_paged_pool_usage", ctypes.c_size_t), ("quota_paged_pool_usage", ctypes.c_size_t),
        ("quota_peak_non_paged_pool_usage", ctypes.c_size_t), ("quota_non_paged_pool_usage", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t), ("peak_pagefile_usage", ctypes.c_size_t),
        ("private_usage", ctypes.c_size_t),
        ("private_working_set_size", ctypes.c_size_t), ("shared_working_set_size", ctypes.c_size_t),
    ]


def _proc_memory(pid):
    """(working set bytes, private bytes) of `pid` via psapi GetProcessMemoryInfo, or None off
    Windows, for an unknown pid, or on any failure (the handle is always closed)."""
    if not pid or os.name != "nt":
        return None
    try:
        PROCESS_QUERY_INFORMATION = 0x0400
        PROCESS_VM_READ = 0x0010
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCountersEx), ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        handle = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid))
        if not handle:
            return None
        try:
            pmc = _ProcessMemoryCountersEx()
            pmc.cb = ctypes.sizeof(pmc)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), ctypes.sizeof(pmc)):
                return None
            return (int(pmc.working_set_size), int(pmc.private_usage))
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return None


def _nvml_open():
    """Open the one NVML handle (GPU temperature). False off Windows or when the driver is absent."""
    with _win_lock:
        if _nvml["open"]:
            return _nvml["ok"]
        _nvml["open"], _nvml["ok"] = True, False
        if os.name != "nt":
            return False
        try:
            class Util(ctypes.Structure):     # nvmlUtilization_t: percent
                _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

            class Mem2(ctypes.Structure):     # nvmlMemory_v2_t (CUDA 12.8): version, total, reserved, free, used
                _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong),
                            ("reserved", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                            ("used", ctypes.c_ulonglong)]

            nv = ctypes.WinDLL("nvml.dll")    # also at C:\Windows\System32\nvml.dll
            nv.nvmlInit_v2()
            h = ctypes.c_void_p()
            nv.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            if nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
                return False
            nv.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            nv.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(Util)]
            nv.nvmlDeviceGetMemoryInfo_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(Mem2)]
            nv.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            class ProcInfoV3(ctypes.Structure):
                _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                            ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]
            class ProcInfoV2(ctypes.Structure):
                _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong)]
            proc_fn = getattr(nv, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            proc_struct = ProcInfoV3
            if proc_fn is None:
                proc_fn = getattr(nv, "nvmlDeviceGetComputeRunningProcesses_v2", None)
                proc_struct = ProcInfoV2
            if proc_fn is not None:
                proc_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(proc_struct)]
            _nvml.update(nv=nv, h=h, UTIL=Util, MEM2=Mem2, PROC_FN=proc_fn, PROC_STRUCT=proc_struct, ok=True)
        except Exception:
            _nvml["ok"] = False
        return _nvml["ok"]


def nvml_gpu_temp():
    """GPU temperature in C from NVML, in-process. None when NVML is unavailable."""
    if not _nvml_open():
        return None
    try:
        t = ctypes.c_uint()
        with _win_lock:
            r = _nvml["nv"].nvmlDeviceGetTemperature(_nvml["h"], 0, ctypes.byref(t))
        return int(t.value) if r == 0 else None
    except Exception:
        return None


def nvml_gpu_card():
    """The /api/stats gpu card from NVML, in-process (~0.1 ms). None when unavailable or a read fails.

    Uses the versioned `nvmlDeviceGetMemoryInfo_v2` only: the old unversioned call reports used and
    free swapped on this PC (440 MiB where 7577 MiB are in use).
    """
    if not _nvml_open():
        return None
    nv, h = _nvml["nv"], _nvml["h"]
    try:
        with _win_lock:
            u = _nvml["UTIL"]()
            if nv.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)) != 0:
                return None
            m = _nvml["MEM2"]()
            m.version = ctypes.sizeof(_nvml["MEM2"]) | (2 << 24)   # NVML_STRUCT_VERSION(Memory, 2)
            if nv.nvmlDeviceGetMemoryInfo_v2(h, ctypes.byref(m)) != 0:
                return None
            t = ctypes.c_uint()
            if nv.nvmlDeviceGetTemperature(h, 0, ctypes.byref(t)) != 0:
                return None
            p = ctypes.c_uint()
            if nv.nvmlDeviceGetPowerUsage(h, ctypes.byref(p)) != 0:
                return None
    except Exception:
        return None
    return gpu_card_from_nvml({"util_gpu": u.gpu, "mem_used_bytes": m.used, "mem_free_bytes": m.free,
                               "temp_c": t.value, "power_mw": p.value})


def nvml_process_vram(pid):
    """Per-process GPU VRAM bytes for `pid` from NVML, or None if unavailable."""
    if not pid or not _nvml_open():
        return None
    proc_fn = _nvml.get("PROC_FN")
    proc_struct = _nvml.get("PROC_STRUCT")
    if proc_fn is None or proc_struct is None:
        return None
    try:
        with _win_lock:
            cnt = ctypes.c_uint(64)
            arr = (proc_struct * 64)()
            r = proc_fn(_nvml["h"], ctypes.byref(cnt), arr)
            if r != 0:
                return None
            target = int(pid)
            for i in range(min(int(cnt.value), 64)):
                if int(arr[i].pid) == target:
                    used = int(arr[i].usedGpuMemory)
                    # NVML_VALUE_NOT_AVAILABLE is 0xFFFFFFFFFFFFFFFF (all 1s)
                    if 0 < used < (1 << 50):
                        return used
                    return None
    except Exception:
        return None
    return None


def _cpu_and_disk():
    """CPU utilization from the one PDH query (no PowerShell process). None when PDH is unavailable."""
    s = pdh_sample()
    if s is None:
        return None, None
    return {"util": s["util"], "perf_pct": s["perf_pct"]}, s["disk"]


# HP firmware command 0x11 reads the tachometers. The file remains preferred when
# the fan controller publishes it, so the proxy only polls WMI as a fallback.
_FAN_READ = r"""
$ErrorActionPreference = 'Stop'
$inst = Get-CimInstance -Namespace root/wmi -ClassName hpqBIntM | Select-Object -First 1
$values = foreach ($index in 0, 1) {
    $inputData = New-CimInstance -Namespace root/wmi -ClassName hpqBDataIn -ClientOnly -Property @{
        Active = $true; Command = [uint32]0x20008; CommandType = [uint32]0x11; Size = [uint32]4
        Sign = [byte[]](0x53,0x45,0x43,0x55); hpqBData = [byte[]]@($index,0,0,0); InstanceName = ''
    }
    $result = Invoke-CimMethod -InputObject $inst -MethodName hpqBIOSInt4 -Arguments @{ InData = $inputData }
    $bytes = $result.OutData.Data
    if ($bytes.Count -lt 4) { throw 'No fan RPM reading' }
    [int]$bytes[2] * 256 + [int]$bytes[3]
}
$values -join ','
"""
_fan_last_poll = float("-inf")
_fan_reading = None


def _fan():
    global _fan_last_poll, _fan_reading
    try:
        if time.time() - os.path.getmtime(FAN_STATUS) <= 15:
            with open(FAN_STATUS) as f:
                data = json.load(f)
            if data.get("rpm1") is not None and data.get("rpm2") is not None:
                return {"cpu_temp_c": data.get("temp"), "fan1_rpm": data["rpm1"], "fan2_rpm": data["rpm2"]}
    except (OSError, ValueError):
        pass
    if os.name != "nt":
        return None
    now = time.monotonic()
    if now - _fan_last_poll < 10:
        return _fan_reading
    _fan_last_poll = now
    try:
        output = subprocess.check_output(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _FAN_READ],
            timeout=3, text=True, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        left, right = map(int, output.strip().split(","))
        _fan_reading = {"cpu_temp_c": None, "fan1_rpm": left, "fan2_rpm": right}
    except (OSError, ValueError, subprocess.SubprocessError):
        _fan_reading = None
    return _fan_reading


def _ac_online():
    """AC line status through GetSystemPowerStatus. True / False / None (unknown). Not Windows: None."""
    if os.name != "nt":
        return None
    try:
        class PowerStatus(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        s = PowerStatus()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return None
        if s.ACLineStatus == 1:
            return True
        if s.ACLineStatus == 0:
            return False
        return None
    except Exception:
        return None


# --------------------------------------------------------------------------- guard (owner's rules)

def guard_new():
    """A fresh guard state. Every field a pure function reads lives here, so the rules are testable."""
    return {
        "cpu_c": None, "gpu_c": None, "ac_online": None,       # last sample, for /api/stats
        "ac_off_since": None, "ac_on_since": None, "ac_unknown_since": None, "ac_blips": 0,
        "cpu_unknown_since": None, "gpu_unknown_since": None,
        "cool_since": None, "absent_since": None, "run_since": None,
        "stop_reason": None, "stop_pending": False,
        "cpu_source": "none", "gpu_source": "none",
        "starts": [], "paused": False,
    }


_guard = guard_new()


def guard_record_start(st, manual, now):
    """Note a start: an automatic one counts toward the cap, a requested one resets it.

    Only automatic starts count, so pressing Start can never use up the guard's restart budget;
    a requested start is a human decision and gives the guard a fresh budget of three.
    """
    if manual:
        st["starts"] = []
        st["paused"] = False
        return
    st["starts"] = [t for t in st["starts"] if now - t < GUARD_RESTART_WINDOW_S] + [now]
    st["paused"] = len(st["starts"]) >= GUARD_MAX_STARTS


def guard_step(st, sample, now, running):
    """One guard second. Returns "stop", "start" or None, and folds the sample into `st`.

    `sample` = {"cpu_c": float|None, "gpu_c": float|None, "ac_online": True|False|None}.
    The stop rules are the owner's: CPU 88 C, GPU 83 C, AC gone > 3 s (shorter drops are blips),
    and a temperature that stays unreadable (fail-safe, like the PC's own watchdog).
    The start rules: after a guard stop, no engine 15 s, AC online 10 s, CPU < 84 C and GPU < 80 C
    for 15 s, and fewer than 3 starts in the last 30 minutes.
    """
    cpu, gpu, ac = sample.get("cpu_c"), sample.get("gpu_c"), sample.get("ac_online")
    st["cpu_c"], st["gpu_c"], st["ac_online"] = cpu, gpu, ac

    # Charger: online, offline, or unknown (three unknown seconds read as offline).
    if ac is True:
        if st["ac_off_since"] is not None:
            if now - st["ac_off_since"] <= GUARD_AC_GRACE_S:
                st["ac_blips"] += 1           # a drop shorter than the rule is one blip
            st["ac_off_since"] = None
        st["ac_unknown_since"] = None
        if st["ac_on_since"] is None:
            st["ac_on_since"] = now
    elif ac is False:
        st["ac_unknown_since"] = None
        st["ac_on_since"] = None
        if st["ac_off_since"] is None:
            st["ac_off_since"] = now
    else:
        st["ac_on_since"] = None
        if st["ac_unknown_since"] is None:
            st["ac_unknown_since"] = now
        if now - st["ac_unknown_since"] >= GUARD_AC_GRACE_S and st["ac_off_since"] is None:
            # Fail-safe: no AC reading for three seconds is treated as AC gone, counted from the first miss.
            st["ac_off_since"] = st["ac_unknown_since"]

    # Temperature readings that fail are unknown, not zero.
    if cpu is None:
        if st["cpu_unknown_since"] is None:
            st["cpu_unknown_since"] = now
    else:
        st["cpu_unknown_since"] = None
    if gpu is None:
        if st["gpu_unknown_since"] is None:
            st["gpu_unknown_since"] = now
    else:
        st["gpu_unknown_since"] = None

    if running:
        if st["run_since"] is None:
            st["run_since"] = now
        st["absent_since"] = None
        st["cool_since"] = None
        if st["stop_pending"]:
            return None                        # already asked for this stop
        reason = None
        if cpu is not None and cpu >= GUARD_CPU_STOP_C:
            reason = {"what": "cpu", "detail": f"CPU {cpu:.1f} C >= {GUARD_CPU_STOP_C:.0f} C", "at": now}
        elif gpu is not None and gpu >= GUARD_GPU_STOP_C:
            reason = {"what": "gpu", "detail": f"GPU {gpu:.1f} C >= {GUARD_GPU_STOP_C:.0f} C", "at": now}
        elif st["ac_off_since"] is not None and now - st["ac_off_since"] > GUARD_AC_GRACE_S:
            reason = {"what": "charger", "detail": f"AC offline for {now - st['ac_off_since']:.0f} s", "at": now}
        elif (now - st["run_since"] >= GUARD_WARMUP_S
              and st["cpu_unknown_since"] is not None and now - st["cpu_unknown_since"] >= GUARD_UNKNOWN_S):
            reason = {"what": "cpu", "detail": f"CPU temperature unknown for {GUARD_UNKNOWN_S:.0f} s", "at": now}
        elif (now - st["run_since"] >= GUARD_WARMUP_S
              and st["gpu_unknown_since"] is not None and now - st["gpu_unknown_since"] >= GUARD_UNKNOWN_S):
            reason = {"what": "gpu", "detail": f"GPU temperature unknown for {GUARD_UNKNOWN_S:.0f} s", "at": now}
        if reason is not None:
            st["stop_reason"] = reason
            st["stop_pending"] = True
            return "stop"
        return None

    # Engine not running.
    st["run_since"] = None
    st["stop_pending"] = False
    if st["absent_since"] is None:
        st["absent_since"] = now
    # The three restart windows are independent: cooling counts even while the charger is gone.
    safe = (cpu is not None and gpu is not None
            and cpu < GUARD_COOL_CPU_C and gpu < GUARD_COOL_GPU_C)
    if safe:
        if st["cool_since"] is None:
            st["cool_since"] = now
    else:
        st["cool_since"] = None
    if st["paused"]:
        st["starts"] = [t for t in st["starts"] if now - t < GUARD_RESTART_WINDOW_S]
        if len(st["starts"]) < GUARD_MAX_STARTS:
            st["paused"] = False           # the 30 minutes are over
    if st["stop_reason"] is None or st["paused"]:
        return None                        # nothing to recover from, or the cap is in force
    if len([t for t in st["starts"] if now - t < GUARD_RESTART_WINDOW_S]) >= GUARD_MAX_STARTS:
        st["paused"] = True
        return None
    if now - st["absent_since"] < GUARD_RESTART_ABSENT_S:
        return None
    if st["ac_on_since"] is None or now - st["ac_on_since"] < GUARD_RESTART_AC_S:
        return None
    if st["cool_since"] is None or now - st["cool_since"] < GUARD_RESTART_COOL_S:
        return None
    return "start"


def guard_sample():
    """One guard sample from the in-process sensors: PDH (CPU), NVML (GPU), GetSystemPowerStatus (AC)."""
    cpu = pdh_sample() or {}
    return {"cpu_c": cpu.get("cpu_c"), "gpu_c": nvml_gpu_temp(), "ac_online": _ac_online()}


def guard_view(st):
    """The `guard` object of /api/stats. `*_source` says where the reading came from: in-process PDH / NVML."""
    return {"cpu_c": st["cpu_c"], "gpu_c": st["gpu_c"], "ac_online": st["ac_online"],
            "ac_blips": st["ac_blips"], "auto_restart": "paused" if st["paused"] else "on",
            "stop_reason": dict(st["stop_reason"]) if st["stop_reason"] else None,
            "cpu_source": st.get("cpu_source", "none"), "gpu_source": st.get("gpu_source", "none")}


def family_from_models(models):
    """External mode: the family of the live engine, from its /v1/models id."""
    try:
        mid = str(models["data"][0]["id"]).lower()
    except Exception:
        return None
    if not mid:
        return None
    return "qwen4" if mid.startswith("qwen4") else "inkling"


def _guard_loop():
    """Owner's guard for the engine this proxy owns. Managed mode only."""
    while True:
        time.sleep(1.0)
        if EXTERNAL:
            continue
        with _lock:
            running = engine_running()
            if not running:
                _engine_ended(running=False)   # recorded within a second; the watchdog is the backstop
            active = running or _guard["stop_reason"] is not None or _guard["stop_pending"]
        if not active:
            continue
        sample = guard_sample()
        with _lock:
            _guard["cpu_source"] = "pdh" if sample["cpu_c"] is not None else "none"
            _guard["gpu_source"] = "nvml" if sample["gpu_c"] is not None else "none"
            action = guard_step(_guard, sample, time.time(), running)
        try:
            if action == "stop":
                if not engine_stop(manual=False).get("ok"):
                    with _lock:
                        _guard["stop_pending"] = False   # the kill failed: ask again next second
            elif action == "start":
                if not engine_start(manual=False, wait=False).get("ok"):
                    with _lock:
                        _guard["absent_since"] = time.time()   # a refusal re-arms the 15 s wait
            elif running:
                with _lock:
                    cfg_now = json.loads(json.dumps(_cfg))
                    last_act = _last_activity_ts
                    eng_busy = bool((_snap.get("engine") or {}).get("busy"))
                    req_active = _live.snapshot().get("active") is not None
                if family_of(cfg_now) == "qwen4":
                    idle_sleep_s = int(qwen4_config(cfg_now).get("idle_sleep_s") or 0)
                    if idle_sleep_s > 0 and not eng_busy and not req_active and (time.time() - last_act) >= idle_sleep_s:
                        engine_stop(manual=True, for_idle_sleep=True)
        except Exception:
            pass


def _ensure_awake_for_request(timeout_s=60.0):
    """Wake an idle-sleeping Qwen4 engine before forwarding an inference request."""
    global _idle_sleeping, _waking, _last_activity_ts
    with _lock:
        if not _idle_sleeping:
            return True, ""
    with _wake_lock:
        with _lock:
            if not _idle_sleeping:
                return True, ""
            g = dict(_guard)
        if g.get("ac_online") is False:
            return False, "engine is in idle sleep and AC power is offline"
        if g.get("cpu_c") is not None and g["cpu_c"] >= 88:
            return False, f"engine is in idle sleep and CPU is hot ({g['cpu_c']} C)"
        with _lock:
            _waking = True
        try:
            res = engine_start(manual=True, wait=True)
            if not res.get("ok"):
                return False, res.get("error") or "failed to wake engine"
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                if _port_alive():
                    with _lock:
                        _idle_sleeping = False
                        _last_activity_ts = time.time()
                    return True, ""
                time.sleep(0.25)
            return False, "engine did not become ready after wake"
        finally:
            with _lock:
                _waking = False


# --------------------------------------------------------------------------- background loops

def _sampler():
    global _external_models_error
    while True:
        eng, up, models = None, False, None
        try:
            eng = _get(ENGINE + "/v1/kv/status")
            up = True
        except Exception:
            up = False
        if EXTERNAL and up:
            # The engine owns its own model list in external mode; the proxy's stored config
            # describes a process it does not manage, so it cannot answer for the model.
            try:
                models = _get(ENGINE + "/v1/models")
                _external_models_error = None
            except Exception as e:
                models = None
                _external_models_error = f"engine /v1/models: {e}"
        gpu, gpu_src = _gpu()
        cpu, disk = _cpu_and_disk()
        fan, memory = _fan(), _memory()
        with _lock:
            _snap.update(engine=eng, models=models, gpu=gpu, gpu_card_source=gpu_src, cpu=cpu, fan=fan, disk=disk, memory=memory,
                         engine_up=up, ts=time.time())
            state = {**_snap, "guard": guard_view(_guard), "idle_sleeping": _idle_sleeping,
                     "waking": _waking, "engine_pid": _proc.pid if _proc else None,
                     "counters": dict(_counters)}
        pid = state["engine_pid"]
        if _live.trace is not None and pid is not None and eng and eng.get("busy"):
            working_set, private_bytes = _proc_memory(pid) or (None, None)
            state["engine"] = {**eng, "process_ws_bytes": working_set,
                               "process_private_bytes": private_bytes,
                               "process_vram_bytes": nvml_process_vram(pid)}
        _live.sample(state, state["ts"])
        time.sleep(1.5)


def _engine_uptime(models):
    """Seconds since the engine started, from the /v1/models `created` stamp (0 if absent)."""
    try:
        created = float(models["data"][0]["created"])
    except Exception:
        return 0
    if created <= 0:
        return 0
    return round(max(0.0, time.time() - created), 1)


def ended_detail(elapsed, code=None, last_line=""):
    """The `ended` reason: how long it ran, its exit code and its last log line when known."""
    msg = f"engine ended after {elapsed:.1f} s"
    if code is not None:
        msg += f" (exit code {code})"
    if last_line:
        msg += f": {last_line}"
    return msg


def _engine_ended(running=None):
    """Record that the engine is gone without a guard stop. Never starts anything. True when set.

    The one restart path is the guard loop, so a crash, a kill by another program and a guard stop
    all end in the same gate. A requested stop clears `_want_running`, so it records nothing.
    `running` is passed in when the caller already knows it (an adopted engine counts as running
    while its port is open, so a busy engine is never declared dead).
    """
    with _lock:
        if running is None:
            running = engine_running()
        if running or _guard["stop_reason"] is not None or not _want_running:
            return False
        now = time.time()
        if _proc is not None and _proc.poll() is not None:
            elapsed = max(0.0, now - _proc_started) if _proc_started else 0.0
            detail = ended_detail(elapsed, _proc.poll(), log_last_line(_log_from))
        elif _adopted:
            elapsed = max(0.0, now - _adopted_at) if _adopted_at else 0.0
            detail = f"engine ended after {elapsed:.1f} s (it was already running when this proxy started)"
        else:
            return False
        _guard["stop_reason"] = {"what": "ended", "detail": detail, "at": now}
        return True


def _watchdog_step():
    """One watchdog pass: record an engine that ended by itself. It never starts one."""
    return _engine_ended()


def _watchdog():
    """Backstop for the crash record; the guard loop is the only thing that starts an engine again."""
    while True:
        time.sleep(5)
        _watchdog_step()


def _engine_prefill(engine):
    """(pos, total) live prefill progress from the engine status feed, sanitized; (0, 0) if absent."""
    try:
        pos = int(engine.get("prefill_pos") or 0)
        total = int(engine.get("prefill_total") or 0)
    except Exception:
        return 0, 0
    return max(pos, 0), max(total, 0)


def _apply_engine_metrics(active, engine):
    if not engine.get("busy") or engine.get("phase") not in ("prefill", "decode"):
        return
    phase = engine["phase"]
    pos, total = _engine_prefill(engine)
    if total:
        active["prompt_tokens"] = active["prompt_tokens_est"] = total
        active["prefill_done_tokens"] = min(pos, total)
    cached = _int_or_none(engine.get("prefill_cached_tokens"))
    if cached is not None and total:
        active["cached_tokens"] = min(max(cached, 0), total)
    rate = _float_or_none(engine.get("prefill_tok_s"))
    if rate is not None and 0 < rate <= 1_000_000:
        active["prefill_tok_s"] = round(rate, 1)
    if phase == "decode":
        active["state"] = "decode"
        active["gen_tokens_est"] = max(active["gen_tokens_est"], int(engine.get("decode_pos") or 0))
        if (engine.get("decode_tok_s") or 0) > 0:
            active["decode_tok_s"] = round(float(engine["decode_tok_s"]), 1)


def _stats():
    with _lock:
        s = dict(_snap)
        c = dict(_counters)
        running = engine_running()
        pid = _proc.pid if _proc else None
        uptime = round(time.time() - _proc_started, 1) if running and _proc_started else 0
        managed = _proc is not None
        cfg = json.loads(json.dumps(_cfg))
        guard = guard_view(_guard)
        family = family_of(cfg)
        models_error = _models_error
        ext_models_error = _external_models_error
        idle_sleeping = _idle_sleeping
        waking = _waking
    eng = s.get("engine") or {}
    models = s.get("models")
    saved = eng.get("prefix_tokens_saved", 0)
    eng_ptok = eng.get("total_prompt_tokens") or 0
    denom = eng_ptok if eng_ptok > 0 else c["prompt_tokens"]
    hit_rate = min(1.0, saved / denom) if denom else 0.0
    s["kv_hit_rate"] = round(hit_rate, 4)
    s["counters"] = c
    s["live_requests"] = _live.snapshot()
    _act = s["live_requests"].get("active")
    if running and (eng.get("busy") or _act is not None) and (time.time() - s.get("ts", 0) > 0.35):
        try:
            eng_live = _get(ENGINE + "/v1/kv/status", timeout=0.8)
            eng = eng_live
            s["engine"] = eng_live
            s["ts"] = time.time()
        except Exception:
            pass
    if _act and s.get("ts", 0) >= _act["started_at"]:
        _apply_engine_metrics(_act, eng)
    if _live.trace is not None:
        s["request_trace"] = {"run_id": _live.trace.run_id, "error": _live.trace.error}
    s["engine_proc"] = {"running": running, "pid": pid, "uptime_s": uptime, "managed": managed}
    # External mode: the process, its model and its uptime belong to whoever started the engine.
    # The stored config stays readable on disk, but it is not a description of the live engine.
    s["external"] = EXTERNAL
    s["engine_port"] = ENGINE_PORT
    s["engine_base"] = ENGINE
    s["config_source"] = "external" if EXTERNAL else "proxy"
    s["guard"] = guard
    s["idle_sleeping"] = idle_sleeping
    s["waking"] = waking
    s["gpu_card_source"] = s.get("gpu_card_source") or "none"
    if EXTERNAL:
        s["config"] = None
        s["engine_proc"] = {"running": running, "pid": None,
                            "uptime_s": _engine_uptime(models) if running else 0, "external": True,
                            "managed": False}
        s["engine_family"] = family_from_models(models) if running else None
        s["models_error"] = ext_models_error
    else:
        s["config"] = cfg
        s["engine_family"] = family
        s["models_error"] = models_error
    s["models"] = models if EXTERNAL else None
    # Engine process RAM for the Metrics memory cards: the pid from the engine_proc resolution
    # above (managed child; an adopted or external engine's pid is unknown here and is skipped).
    # Copied so the snapshot's engine dict is never mutated in place.
    if s.get("engine") is not None:
        eng = dict(eng)
        pid_now = s["engine_proc"].get("pid")
        pmem = _proc_memory(pid_now) if running else None
        eng["process_ws_bytes"], eng["process_private_bytes"] = pmem if pmem else (None, None)
        eng["process_vram_bytes"] = nvml_process_vram(pid_now) if running else None
        s["engine"] = eng
    s["derived"] = {
        "moe_gpu_pct": round(100.0 * eng.get("moe_gpu_slots", 0) / max(1, eng.get("moe_total_experts", 1)), 1),
        "df2_accept_pct": round(100.0 * eng.get("dflash2_accepted", 0) / max(1, eng.get("proposed_draft_tokens_total", eng.get("dflash2_drafts", 0))), 1),
        "context_pct": round(100.0 * eng.get("pos", 0) / max(1, eng.get("max_context", 1)), 2),
    }
    return s


MIME = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
        ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".woff2": "font/woff2",
        ".woff": "font/woff", ".map": "application/json", ".txt": "text/plain"}


def engine_path(path):
    """The engine's path for a request path. `/v1/...` is the engine's own. The Anthropic Messages API also arrives under
    DeepSeek's aliases (`/anthropic/v1/messages`, `/anthropic/messages`) and as `/messages` when a client was given a base
    URL without `/v1` (the AI SDK's anthropic provider does that). The query string is kept."""
    plain, sep, query = path.partition("?")
    # under DeepSeek's `/anthropic` the models list is aliased too; a bare `/models` is not (the Studio page owns it)
    for prefix, names in (("/anthropic/v1/", ("messages", "models")), ("/anthropic/", ("messages", "models")), ("/", ("messages",))):
        rest = plain[len(prefix):] if plain.startswith(prefix) else None
        if rest is not None and any(rest == name or rest.startswith(name + "/") for name in names):
            plain = "/v1/" + rest
            break
    return plain + sep + query


def is_engine_path(p):
    return p.startswith("/v1/") or engine_path(p) != p


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _body(self):
        ln = int(self.headers.get("Content-Length", 0) or 0)
        return self.rfile.read(ln) if ln else b""

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type,Authorization,X-Strata-Session-Id")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/stats":
            return self._send(200, _stats())
        if p == "/api/health":
            with _lock:
                up = _snap["engine_up"]
            return self._send(200, {"engine_up": up, "engine": ENGINE, "running": engine_running(),
                                    "external": EXTERNAL, "engine_port": ENGINE_PORT})
        if p == "/api/config":
            with _lock:
                return self._send(200, {"config": json.loads(json.dumps(_cfg)), "running": engine_running()})
        if p == "/api/models":
            return self._send(200, models_list(force="fresh=1" in self.path))
        if p == "/api/engine/log":
            try:
                with open(LOG_PATH, "rb") as f:
                    f.seek(0, 2)
                    sz = f.tell()
                    f.seek(max(0, sz - 8000))
                    tail = f.read().decode("utf-8", "replace")
                return self._send(200, {"log": tail})
            except Exception:
                return self._send(200, {"log": ""})
        if is_engine_path(p):
            return self._proxy("GET")
        return self._static(p)

    def do_POST(self):
        p = self.path.split("?")[0]
        body = self._body()
        if p == "/api/engine/start":
            return self._send(200, engine_start())
        if p == "/api/engine/stop":
            return self._send(200, engine_stop())
        if p == "/api/engine/sleep":
            return self._send(200, engine_stop(manual=True, for_idle_sleep=True))
        if p == "/api/engine/reload":
            engine_stop()
            time.sleep(1)
            return self._send(200, engine_start())
        if p == "/api/config":
            try:
                upd = json.loads(body or b"{}")
                if not isinstance(upd, dict):
                    raise ValueError("config must be a JSON object")
                restart = bool(upd.pop("restart", False))
                with _lock:
                    merge_config(_cfg, upd)
                    save_cfg()
                    cfg = json.loads(json.dumps(_cfg))
                if restart:
                    engine_stop()
                    time.sleep(1)
                    res = engine_start()
                    return self._send(200, {"ok": True, "config": cfg, "engine": res})
                return self._send(200, {"ok": True, "config": cfg})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if is_engine_path(p):
            return self._proxy("POST", body)
        return self._send(404, {"error": "not found"})

    def _proxy(self, method, body=None):
        global _last_activity_ts
        target = engine_path(self.path)
        tpath = target.split("?")[0]
        rid = None
        est_ptok = 0
        trace = _live.trace
        if method == "POST" and tpath in INFERENCE_PATHS:
            j = {}
            try:
                j = json.loads(body or b"{}")
            except (ValueError, UnicodeError):
                pass
            est_ptok, pchars = _prompt_estimate(j)
            with _lock:
                _counters["requests"] += 1
                _counters["prompt_tokens"] += est_ptok
            rid = _live.start(tpath, est_ptok, pchars,
                              bool(j.get("stream")) if isinstance(j, dict) else False,
                              body=body, headers=_trace_headers(self.headers),
                              session_id=self.headers.get("X-Strata-Session-Id"))
        if method == "POST" and (rid is not None or tpath == "/v1/messages/count_tokens"):
            ok, err = _ensure_awake_for_request()
            if not ok:
                reply = {"error": "engine waking/unavailable", "detail": err}
                if rid is not None:
                    if trace is not None:
                        trace.chunk(rid, 0, json.dumps(reply).encode())
                    _live.finish(rid, http_status=503, error=err)
                return self._send(503, reply)
        with _lock:
            _last_activity_ts = time.time()
        req = urllib.request.Request(ENGINE + target, data=body, method=method)
        # Anthropic clients identify themselves and carry their key in these headers (the engine answers
        # /v1/models in Anthropic's shape when it sees anthropic-version, and accepts x-api-key like a bearer token)
        for h in ("Content-Type", "Accept", "Authorization", "x-api-key", "anthropic-version", "anthropic-beta"):
            if self.headers.get(h):
                req.add_header(h, self.headers[h])
        try:
            resp = urllib.request.urlopen(req, timeout=1200)
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read()
            except Exception as read_error:
                if rid is not None:
                    _live.finish(rid, http_status=e.code, error=str(read_error))
                raise
            finally:
                e.close()
            if rid is not None:
                if trace is not None:
                    trace.response(rid, e.code, _trace_headers(e.headers))
                    trace.chunk(rid, 0, err_body)
                _live.finish(rid, http_status=e.code)
            return self._send(e.code, err_body)
        except Exception as e:
            reply = {"error": "engine unreachable", "detail": str(e)}
            if rid is not None:
                if trace is not None:
                    trace.chunk(rid, 0, json.dumps(reply).encode())
                _live.finish(rid, http_status=502, error=str(e))
            return self._send(502, reply)
        if rid is not None and trace is not None:
            trace.response(rid, resp.status, _trace_headers(resp.headers))
        ct = resp.headers.get("Content-Type", "application/json")
        if "text/event-stream" in ct:
            stream_err = None
            stream_gen_est = 0
            stream_meta = {}
            raw = bytearray()
            seq = 0
            last_write = time.monotonic()
            try:
                self.send_response(resp.status)
                self.send_header("Content-Type", ct)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                for line in resp:
                    if line:
                        if rid is not None and trace is not None:
                            raw.extend(line)
                            if len(raw) >= 65536 or time.monotonic() - last_write >= 1:
                                trace.chunk(rid, seq, raw)
                                seq += 1
                                raw.clear()
                                last_write = time.monotonic()
                        if rid is not None:
                            delta_est = _sse_text_estimate(line)
                            stream_gen_est += delta_est
                            _live.note_chunk(rid, delta_est, now=_now())
                            info = _extract_usage_and_timings(line)
                            if info:
                                stream_meta.update(info)
                                if "prompt_tokens" in info:
                                    _live.set_prompt_tokens(rid, info["prompt_tokens"])
                        self.wfile.write(b"%x\r\n" % len(line) + line + b"\r\n")
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                stream_err = "client disconnected"
            except Exception as e:
                stream_err = str(e)
            finally:
                if rid is not None:
                    if trace is not None:
                        trace.chunk(rid, seq, raw)
                    exact_pt = stream_meta.get("prompt_tokens")
                    exact_ct = stream_meta.get("completion_tokens")
                    _live.finish(
                        rid,
                        http_status=resp.status,
                        error=stream_err or stream_meta.get("stream_error"),
                        prompt_tokens=exact_pt,
                        completion_tokens=exact_ct,
                        cached_tokens=stream_meta.get("cached_tokens"),
                        prefill_tok_s=stream_meta.get("prefill_tok_s"),
                        decode_tok_s=stream_meta.get("decode_tok_s"),
                        metrics=stream_meta,
                    )
                    with _lock:
                        _counters["completion_tokens"] += exact_ct if exact_ct is not None else stream_gen_est
                        if exact_pt is not None:
                            _counters["prompt_tokens"] = max(0, _counters["prompt_tokens"] + (exact_pt - est_ptok))
                resp.close()
        else:
            try:
                data = resp.read()
            except Exception as e:
                if rid is not None:
                    partial = getattr(e, "partial", b"")
                    if trace is not None and isinstance(partial, bytes):
                        trace.chunk(rid, 0, partial)
                    _live.finish(rid, http_status=resp.status, error=str(e))
                resp.close()
                return self._send(502, {"error": "incomplete engine response", "detail": str(e)})
            status = resp.status
            resp.close()
            if rid is not None:
                if trace is not None:
                    trace.chunk(rid, 0, data)
                meta = _extract_usage_and_timings(data)
                meta.update(_extract_usage_and_timings(resp.headers.get("X-Strata-Metrics")))
                exact_pt = meta.get("prompt_tokens")
                exact_ct = meta.get("completion_tokens")
                _live.finish(
                    rid,
                    http_status=status,
                    prompt_tokens=exact_pt,
                    completion_tokens=exact_ct,
                    cached_tokens=meta.get("cached_tokens"),
                    prefill_tok_s=meta.get("prefill_tok_s"),
                    decode_tok_s=meta.get("decode_tok_s"),
                    metrics=meta,
                )
                with _lock:
                    if exact_ct is not None:
                        _counters["completion_tokens"] += exact_ct
                    if exact_pt is not None:
                        _counters["prompt_tokens"] = max(0, _counters["prompt_tokens"] + (exact_pt - est_ptok))
            self._send(status, data, ct)

    def _static(self, p):
        if p == "/":
            p = "/index.html"
        fp = os.path.normpath(os.path.join(STATIC, p.lstrip("/")))
        if not fp.startswith(os.path.abspath(STATIC)) or not os.path.isfile(fp):
            fp = os.path.join(STATIC, "index.html")
            if not os.path.isfile(fp):
                return self._send(404, {"error": "UI not built"})
        with open(fp, "rb") as f:
            data = f.read()
        self._send(200, data, MIME.get(os.path.splitext(fp)[1], "application/octet-stream"))


def main():
    load_cfg()
    _live.trace = RequestTrace(TRACE_PATH)
    _live.trace.open()
    startup = "external" if EXTERNAL else "idle"
    threading.Thread(target=_sampler, daemon=True).start()
    threading.Thread(target=_watchdog, daemon=True).start()
    if not EXTERNAL:
        threading.Thread(target=_guard_loop, daemon=True).start()
        threading.Thread(target=models_list, daemon=True).start()   # so /api/stats has models_error early
        startup = _startup_action()
        if startup == "start":
            threading.Thread(target=lambda: engine_start(), daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[strata-studio] proxy 0.0.0.0:{PORT} -> engine {ENGINE}; static {STATIC}; "
          f"family {family_of(_cfg)}; engine {startup}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
