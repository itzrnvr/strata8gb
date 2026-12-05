#!/usr/bin/env python3
"""Strata Studio proxy + engine manager.

Runs ON the Windows PC. Serves the built UI on 0.0.0.0:8080 (Tailscale-reachable),
manages the strata8gb engine process (load / unload / reload with full config),
proxies /v1/* to the engine (SSE-safe), and exposes live /api/stats.

The engine binary stays a single untouched file; all configuration is passed as
CLI flags by this manager, so main.rs LOC stays minimal. Stdlib only.
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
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
# STRATA_EXTERNAL_ENGINE=1: the engine is started elsewhere (e.g. the Qwen4 server with its own thermal watchdog);
# the proxy only forwards to it and never starts, restarts or stops an engine process.
EXTERNAL = os.environ.get("STRATA_EXTERNAL_ENGINE") == "1"

DEFAULT_CONFIG = {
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

_lock = threading.RLock()
_cfg = dict(DEFAULT_CONFIG)
_proc = None
_proc_started = 0
_want_running = not EXTERNAL
_snap = {"engine": None, "models": None, "gpu": None, "cpu": None, "fan": None, "engine_up": False, "ts": 0}
_counters = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}


def load_cfg():
    global _cfg
    try:
        with open(CONFIG_PATH) as f:
            saved = json.load(f)
        _cfg = {**DEFAULT_CONFIG, **saved}
    except Exception:
        _cfg = dict(DEFAULT_CONFIG)


def save_cfg():
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(_cfg, f, indent=2)
    except Exception:
        pass


def build_args(c):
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


def engine_running():
    if EXTERNAL:
        return bool(_snap.get("engine_up"))
    return _proc is not None and _proc.poll() is None


def engine_start():
    global _proc, _proc_started, _want_running
    if EXTERNAL:
        return {"ok": False, "error": "engine is managed outside the proxy (STRATA_EXTERNAL_ENGINE=1)"}
    with _lock:
        _want_running = True
        if engine_running():
            return {"ok": True, "already": True, "pid": _proc.pid}
        try:
            log = open(LOG_PATH, "ab")
            _proc = subprocess.Popen(build_args(_cfg), stdout=log, stderr=log,
                                     creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            _proc_started = time.time()
        except Exception as e:
            return {"ok": False, "error": str(e)}
    for _ in range(60):
        time.sleep(0.5)
        try:
            urllib.request.urlopen(ENGINE + "/v1/kv/status", timeout=2).read()
            return {"ok": True, "pid": _proc.pid}
        except Exception:
            if _proc.poll() is not None:
                return {"ok": False, "error": "engine exited early; see engine.log"}
    return {"ok": False, "error": "engine did not become healthy in 30s"}


def engine_stop():
    global _proc, _want_running
    if EXTERNAL:
        return {"ok": False, "error": "engine is managed outside the proxy (STRATA_EXTERNAL_ENGINE=1)"}
    with _lock:
        _want_running = False
        if _proc is None:
            subprocess.run(["taskkill", "/F", "/IM", "strata8gb.exe"], capture_output=True)
            return {"ok": True}
        pid = _proc.pid
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        try:
            _proc.wait(timeout=8)
        except Exception:
            pass
        _proc = None
        return {"ok": True, "pid": pid}


def _get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _gpu():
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


def _cpu():
    try:
        ps = ("(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 -MaxSamples 1).CounterSamples.CookedValue; "
              "(Get-Counter '\\Processor Information(_Total)\\% Processor Performance').CounterSamples.CookedValue")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=8).stdout.split()
        vals = [float(x) for x in out if re.match(r"^\d+(\.\d+)?$", x)]
        return {"util": round(vals[0], 1) if vals else None, "perf_pct": round(vals[1], 1) if len(vals) > 1 else None}
    except Exception:
        return None


def _fan():
    try:
        with open(FAN_STATUS) as f:
            d = json.load(f)
        return {"cpu_temp_c": d.get("temp"), "fan1_rpm": d.get("rpm1"), "fan2_rpm": d.get("rpm2")}
    except Exception:
        return None


def _sampler():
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
            except Exception:
                models = None
        gpu, cpu, fan = _gpu(), _cpu(), _fan()
        with _lock:
            _snap.update(engine=eng, models=models, gpu=gpu, cpu=cpu, fan=fan, engine_up=up, ts=time.time())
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


def _watchdog():
    """Self-heal: if the engine should be running but died, restart it."""
    while True:
        time.sleep(5)
        with _lock:
            want = _want_running
            alive = engine_running()
        if want and not alive:
            try:
                engine_start()
            except Exception:
                pass


def _stats():
    with _lock:
        s = dict(_snap)
        c = dict(_counters)
        running = engine_running()
        pid = _proc.pid if _proc else None
        uptime = round(time.time() - _proc_started, 1) if running and _proc_started else 0
        cfg = dict(_cfg)
    eng = s.get("engine") or {}
    models = s.get("models")
    saved = eng.get("prefix_tokens_saved", 0)
    hit_rate = (saved / c["prompt_tokens"]) if c["prompt_tokens"] else 0.0
    s["kv_hit_rate"] = round(hit_rate, 4)
    s["counters"] = c
    s["engine_proc"] = {"running": running, "pid": pid, "uptime_s": uptime}
    # External mode: the process, its model and its uptime belong to whoever started the engine.
    # The stored config stays readable on disk, but it is not a description of the live engine.
    s["external"] = EXTERNAL
    s["engine_port"] = ENGINE_PORT
    s["engine_base"] = ENGINE
    s["config_source"] = "external" if EXTERNAL else "proxy"
    if EXTERNAL:
        s["config"] = None
        s["engine_proc"] = {"running": running, "pid": None,
                            "uptime_s": _engine_uptime(models) if running else 0, "external": True}
    else:
        s["config"] = cfg
    s["models"] = models if EXTERNAL else None
    s["derived"] = {
        "moe_gpu_pct": round(100.0 * eng.get("moe_gpu_slots", 0) / max(1, eng.get("moe_total_experts", 1)), 1),
        "df2_accept_pct": round(100.0 * eng.get("dflash2_accepted", 0) / max(1, eng.get("dflash2_drafts", 0)), 1),
        "context_pct": round(100.0 * eng.get("pos", 0) / max(1, eng.get("max_context", 1)), 2),
    }
    return s


MIME = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
        ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".woff2": "font/woff2",
        ".woff": "font/woff", ".map": "application/json", ".txt": "text/plain"}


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
        self.send_header("Access-Control-Allow-Headers", "Content-Type,Authorization")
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
                return self._send(200, {"config": _cfg, "running": engine_running()})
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
        if p.startswith("/v1/"):
            return self._proxy("GET")
        return self._static(p)

    def do_POST(self):
        p = self.path.split("?")[0]
        body = self._body()
        if p == "/api/engine/start":
            return self._send(200, engine_start())
        if p == "/api/engine/stop":
            return self._send(200, engine_stop())
        if p == "/api/engine/reload":
            engine_stop()
            time.sleep(1)
            return self._send(200, engine_start())
        if p == "/api/config":
            try:
                upd = json.loads(body or b"{}")
                restart = bool(upd.pop("restart", False))
                with _lock:
                    _cfg.update({k: v for k, v in upd.items() if k in DEFAULT_CONFIG})
                    save_cfg()
                if restart:
                    engine_stop()
                    time.sleep(1)
                    res = engine_start()
                    return self._send(200, {"ok": True, "config": _cfg, "engine": res})
                return self._send(200, {"ok": True, "config": _cfg})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if p.startswith("/v1/"):
            return self._proxy("POST", body)
        return self._send(404, {"error": "not found"})

    def _proxy(self, method, body=None):
        if body and self.path.startswith("/v1/"):
            try:
                j = json.loads(body)
                with _lock:
                    _counters["requests"] += 1
                    msgs = j.get("messages")
                    if isinstance(msgs, list):
                        _counters["prompt_tokens"] += sum(len(str(m.get("content", ""))) // 4 for m in msgs)
                    elif j.get("prompt"):
                        _counters["prompt_tokens"] += len(str(j["prompt"])) // 4
            except Exception:
                pass
        req = urllib.request.Request(ENGINE + self.path, data=body, method=method)
        for h in ("Content-Type", "Accept", "Authorization"):
            if self.headers.get(h):
                req.add_header(h, self.headers[h])
        try:
            resp = urllib.request.urlopen(req, timeout=1200)
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read().decode("utf-8", "replace"))
        except Exception as e:
            return self._send(502, {"error": "engine unreachable", "detail": str(e)})
        ct = resp.headers.get("Content-Type", "application/json")
        if "text/event-stream" in ct:
            self.send_response(resp.status)
            self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for line in resp:
                    if line:
                        self.wfile.write(b"%x\r\n" % len(line) + line + b"\r\n")
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                resp.close()
        else:
            data = resp.read()
            resp.close()
            self._send(resp.status, data, ct)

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
    threading.Thread(target=_sampler, daemon=True).start()
    threading.Thread(target=_watchdog, daemon=True).start()
    if _cfg.get("autostart", True) and not EXTERNAL:
        threading.Thread(target=lambda: engine_start(), daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[strata-studio] proxy 0.0.0.0:{PORT} -> engine {ENGINE}; static {STATIC}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
