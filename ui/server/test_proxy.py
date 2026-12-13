#!/usr/bin/env python3
"""Unit tests for ui/server/proxy.py (stdlib unittest only).

Run from the repo root:

    python3 -m unittest ui/server/test_proxy.py
    python3 -m py_compile ui/server/proxy.py

The proxy runs on a Windows PC; everything below runs on any OS. The Windows-only helpers
(nvidia-smi, the thermal-zone counter, GetSystemPowerStatus) answer None off Windows, which is
why the guard rules are written as the pure function `guard_step` and tested here directly.

No test may start a real program. Every test that reaches `engine_start` sets `proxy.EXE` (and
the model) to paths in its own temp directory, and the tests that need a launch to happen mock
`subprocess.Popen`: on the PC the module default binary exists, so an unmocked call would run it.
"""
import hashlib
import importlib.util
import json
import os
import socket
import sqlite3
import struct
import tempfile
import time
import unittest
import zlib
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_proxy(external=False):
    """Import proxy.py by path, so the file works under `python -m unittest <path>` and pytest alike."""
    key = "strata_proxy_under_test" + ("_external" if external else "")
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, "proxy.py"))
    mod = importlib.util.module_from_spec(spec)
    old = os.environ.get("STRATA_EXTERNAL_ENGINE")
    if external:
        os.environ["STRATA_EXTERNAL_ENGINE"] = "1"
    try:
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            os.environ.pop("STRATA_EXTERNAL_ENGINE", None)
        else:
            os.environ["STRATA_EXTERNAL_ENGINE"] = old
    return mod


proxy = _load_proxy()


# --------------------------------------------------------------------------- helpers

def gguf_value(t, v):
    """One GGUF metadata value, encoded the way src/main.rs: Cursor::meta_val reads it."""
    if t == 8:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    if t == 9:
        et, arr = v
        return struct.pack("<IQ", et, len(arr)) + b"".join(gguf_value(et, x) for x in arr)
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
           6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[t]
    return struct.pack(fmt, (1 if v else 0) if t == 7 else v)


def gguf_bytes(pairs, version=3, n_tensors=0):
    """A GGUF header: magic, version, tensor count, kv count, then the key/value pairs."""
    out = bytearray(b"GGUF") + struct.pack("<IQQ", version, n_tensors, len(pairs))
    for key, (t, val) in pairs:
        kb = key.encode("utf-8")
        out += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", t) + gguf_value(t, val)
    return bytes(out)


def step(st, now, running, cpu=50.0, gpu=60.0, ac=True):
    return proxy.guard_step(st, {"cpu_c": cpu, "gpu_c": gpu, "ac_online": ac}, now, running)


# --------------------------------------------------------------------------- command lines

class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = proxy.default_config()

    def test_inkling_is_the_default_family(self):
        self.assertEqual(self.cfg["engine"], "inkling")
        a = proxy.build_args(self.cfg)
        self.assertEqual(a[0], proxy.EXE)
        self.assertNotIn("--qwen4", a)
        self.assertIn("--serve", a)
        self.assertIn("--use-df2", a)
        self.assertIn("--draft-model", a)
        self.assertEqual(a[a.index("--model") + 1], self.cfg["model"])
        self.assertEqual(a[a.index("--max-context") + 1], str(self.cfg["max_context"]))
        self.assertEqual(a[a.index("--kv") + 1], self.cfg["kv"])

    def test_inkling_optional_flags(self):
        cfg = dict(self.cfg, expert_swaps=False, loop_bf16=True, attn_requant="q8_0", gpu_experts=8)
        a = proxy.build_args(cfg)
        for flag in ("--no-expert-swaps", "--loop-bf16", "--attn-requant", "--gpu-experts"):
            self.assertIn(flag, a)

    def test_qwen4_fixed_head(self):
        cfg = dict(self.cfg, engine="qwen4")
        cfg["qwen4"] = dict(cfg["qwen4"], model=r"C:\m\Qwen4-35B-A3B.gguf", max_context=500000, kv="q8_0")
        a = proxy.build_args(cfg)
        self.assertEqual(a[0], proxy.EXE)
        self.assertEqual(a[1], "--qwen4")                      # must be argv[1] (src/main.rs: fn main)
        self.assertEqual(a[2], r"C:\m\Qwen4-35B-A3B.gguf")
        self.assertEqual(a[3:13], ["--serve", "--host", "127.0.0.1", "--port", str(proxy.ENGINE_PORT),
                                   "--ctx", "500000", "--kv", "q8_0", "--mtp"])

    def test_qwen4_no_mtp_and_zero_flags(self):
        cfg = dict(self.cfg, engine="qwen4")
        cfg["qwen4"] = dict(cfg["qwen4"], mtp=False, expert_cache_gb=0, host_cache_gb=0, chunk=0, threads=0)
        a = proxy.build_args(cfg)
        self.assertIn("--no-mtp", a)
        self.assertNotIn("--mtp", a)
        for flag in ("--expert-cache-gb", "--host-cache-gb", "--chunk", "--threads"):
            self.assertNotIn(flag, a)

    def test_qwen4_optional_flags(self):
        cfg = dict(self.cfg, engine="qwen4")
        cfg["qwen4"] = dict(cfg["qwen4"], expert_cache_gb=4.2, host_cache_gb=8, chunk=512, threads=12)
        a = proxy.build_args(cfg)
        self.assertEqual(a[-8:], ["--expert-cache-gb", "4.2", "--host-cache-gb", "8",
                                  "--chunk", "512", "--threads", "12"])

    def test_qwen4_ram_and_vram_limits(self):
        cfg = dict(self.cfg, engine="qwen4")
        cfg["qwen4"] = dict(cfg["qwen4"], vram_limit_gb=4.0, ram_limit_gb=12.0,
                            ram_keep_free_gb=4.0, idle_ram_release_s=120, expert_cache_gb=2.0)
        a = proxy.build_args(cfg)
        self.assertEqual(a[a.index("--vram-limit-gb") + 1], "4")
        self.assertEqual(a[a.index("--ram-limit-gb") + 1], "12")
        self.assertEqual(a[a.index("--ram-keep-free-gb") + 1], "4")
        self.assertEqual(a[a.index("--idle-ram-release-s") + 1], "120")
        self.assertNotIn("--expert-cache-gb", a)
        env = proxy.engine_env(cfg)
        self.assertNotIn("QWEN4_LOCK_FREE_GB", env)

    def test_qwen4_idle_sleep_and_auto_wake(self):
        orig_start, orig_alive = proxy.engine_start, proxy._port_alive
        calls = []
        try:
            proxy.engine_start = lambda manual=True, wait=True: (calls.append((manual, wait)) or {"ok": True})
            proxy._port_alive = lambda: True
            with proxy._lock:
                proxy._idle_sleeping = True
                proxy._waking = False
            ok, err = proxy._ensure_awake_for_request(timeout_s=2.0)
            self.assertTrue(ok, err)
            self.assertEqual(calls, [(True, True)])
            self.assertFalse(proxy._idle_sleeping)
            self.assertFalse(proxy._waking)
        finally:
            proxy.engine_start, proxy._port_alive = orig_start, orig_alive
            with proxy._lock:
                proxy._idle_sleeping = False
                proxy._waking = False

    def test_changing_the_qwen4_block_changes_the_command_line(self):
        cfg = proxy.default_config()
        cfg["engine"] = "qwen4"
        before = proxy.build_args(cfg)
        proxy.merge_config(cfg, {"qwen4": {"kv": "f16", "mtp": False, "max_context": 32768,
                                           "threads": 8, "model": r"C:\other\M.gguf"}})
        after = proxy.build_args(cfg)
        self.assertNotEqual(before, after)
        self.assertEqual(after[2], r"C:\other\M.gguf")
        self.assertEqual(after[after.index("--ctx") + 1], "32768")
        self.assertEqual(after[after.index("--kv") + 1], "f16")
        self.assertIn("--no-mtp", after)
        self.assertEqual(after[after.index("--threads") + 1], "8")

    def test_qwen4_env_and_inkling_env(self):
        cfg = dict(self.cfg, engine="qwen4")
        env = proxy.engine_env(cfg)
        self.assertEqual(env["QWEN4_NO_KVSTAGE"], "1")
        self.assertIn("PATH", env)                      # os.environ is kept
        cfg["qwen4"] = dict(cfg["qwen4"], env={"QWEN4_NO_KVSTAGE": "0", "X": 7})
        env = proxy.engine_env(cfg)
        self.assertEqual(env["QWEN4_NO_KVSTAGE"], "0")
        self.assertEqual(env["X"], "7")
        self.assertIsNone(proxy.engine_env(self.cfg))   # the Inkling family inherits its environment

    def test_unknown_family_falls_back_to_inkling(self):
        self.assertEqual(proxy.family_of({"engine": "llama"}), "inkling")
        self.assertEqual(proxy.family_of({}), "inkling")
        self.assertEqual(proxy.family_of({"engine": "qwen4"}), "qwen4")


class EnginePathTests(unittest.TestCase):
    """The proxy's path mapping: DeepSeek's Anthropic aliases and a base URL without /v1 reach the engine's /v1."""

    def test_the_engines_own_paths_are_untouched(self):
        for p in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens?beta=true", "/v1/models", "/v1/completions"):
            self.assertEqual(proxy.engine_path(p), p)
            self.assertTrue(proxy.is_engine_path(p))

    def test_deepseeks_anthropic_aliases_map_to_v1(self):
        self.assertEqual(proxy.engine_path("/anthropic/v1/messages"), "/v1/messages")
        self.assertEqual(proxy.engine_path("/anthropic/v1/messages?beta=true"), "/v1/messages?beta=true")
        self.assertEqual(proxy.engine_path("/anthropic/messages"), "/v1/messages")
        self.assertEqual(proxy.engine_path("/anthropic/messages/count_tokens"), "/v1/messages/count_tokens")
        self.assertEqual(proxy.engine_path("/anthropic/v1/models"), "/v1/models")
        self.assertEqual(proxy.engine_path("/anthropic/models"), "/v1/models")
        self.assertTrue(proxy.is_engine_path("/anthropic/v1/models"))

    def test_messages_without_v1_maps_to_v1(self):
        self.assertEqual(proxy.engine_path("/messages"), "/v1/messages")
        self.assertEqual(proxy.engine_path("/messages?beta=true"), "/v1/messages?beta=true")
        self.assertEqual(proxy.engine_path("/messages/count_tokens"), "/v1/messages/count_tokens")

    def test_everything_else_is_not_an_engine_path(self):
        for p in ("/", "/api/stats", "/index.html", "/assets/app.js", "/models", "/messagesx", "/v1", "/api"):
            self.assertEqual(proxy.engine_path(p), p, p)
            self.assertFalse(proxy.is_engine_path(p), p)


class DeadProc:
    """A process that has already exited."""

    pid = 4242

    def __init__(self, code=3):
        self.code = code

    def poll(self):
        return self.code


class LifecycleTests(unittest.TestCase):
    """One automatic start path: a crash is recorded, the guard restarts it, the watchdog never starts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "engine.log")
        self.old = (proxy._proc, proxy._proc_started, proxy._want_running, proxy._adopted, proxy._adopted_at,
                    proxy._log_from, proxy.LOG_PATH, proxy._cfg, json.loads(json.dumps(proxy._guard)))
        proxy.LOG_PATH = self.log
        proxy._proc, proxy._proc_started = None, 0
        proxy._want_running, proxy._adopted, proxy._adopted_at = False, False, 0.0
        proxy._log_from = 0
        proxy._cfg = proxy.default_config()
        proxy._guard.update(proxy.guard_new())

    def tearDown(self):
        (proxy._proc, proxy._proc_started, proxy._want_running, proxy._adopted, proxy._adopted_at,
         proxy._log_from, proxy.LOG_PATH, proxy._cfg, guard) = self.old
        proxy._guard.clear()
        proxy._guard.update(guard)
        self.tmp.cleanup()

    def _dead(self, code=3):
        """A proxy-owned engine that exited 12.3 s after its start, after writing one log line."""
        with open(self.log, "wb") as f:
            f.write(b"a line from an older run\n")
        proxy._log_from = os.path.getsize(self.log)
        with open(self.log, "ab") as f:
            f.write(b"Error: Unknown argument '--qwen4'. Pass --help for options.\n")
        proxy._proc, proxy._proc_started = DeadProc(code), time.time() - 12.3
        proxy._want_running = True

    def test_a_crash_records_why_it_ended(self):
        self._dead()
        self.assertIs(proxy._engine_ended(), True)
        reason = proxy._guard["stop_reason"]
        self.assertEqual(reason["what"], "ended")
        self.assertIn("after 12.3 s", reason["detail"])
        self.assertIn("exit code 3", reason["detail"])
        self.assertIn("Unknown argument '--qwen4'", reason["detail"])
        self.assertNotIn("older run", reason["detail"])       # only this run's log line
        self.assertIs(proxy._engine_ended(), False)           # recorded once

    def test_a_requested_stop_is_not_a_crash(self):
        proxy._proc, proxy._want_running, proxy._adopted = None, False, False
        self.assertIs(proxy._engine_ended(), False)
        self.assertIsNone(proxy._guard["stop_reason"])

    def test_a_guard_stop_keeps_its_own_reason(self):
        proxy._guard["stop_reason"] = {"what": "charger", "detail": "AC offline for 4 s", "at": 0}
        proxy._proc, proxy._want_running = DeadProc(1), True
        self.assertIs(proxy._engine_ended(), False)
        self.assertEqual(proxy._guard["stop_reason"]["what"], "charger")

    def test_the_watchdog_records_but_never_starts(self):
        self._dead()
        with mock.patch.object(proxy, "engine_start", side_effect=AssertionError("must not start")):
            self.assertIs(proxy._watchdog_step(), True)
        self.assertEqual(proxy._guard["stop_reason"]["what"], "ended")

    def test_a_crash_restarts_only_after_every_gate(self):
        st = proxy.guard_new()
        st["stop_reason"] = {"what": "ended", "detail": "engine ended after 1.0 s (exit code 3)", "at": 0}
        first = None
        for t in range(0, 40):
            if first is None and step(st, t, False) == "start":
                first = t
        self.assertEqual(first, 15)          # no engine 15 s, AC 10 s, cool 15 s, all from t=0
        self.assertIsNone(step(st, 40, True))  # running again: no second start

    def test_a_crash_does_not_restart_while_the_cap_is_paused(self):
        st = proxy.guard_new()
        for t in (0, 1, 2):
            proxy.guard_record_start(st, manual=False, now=t)      # three automatic starts
        st["stop_reason"] = {"what": "ended", "detail": "engine ended after 1.0 s (exit code 3)", "at": 0}
        self.assertNotIn("start", [step(st, t, False) for t in range(3, 100)])
        proxy.guard_record_start(st, manual=True, now=100)         # the owner presses Start: pause lifted
        self.assertEqual(step(st, 100, False), "start")

    def test_ended_detail_formats_the_reason(self):
        self.assertEqual(proxy.ended_detail(12.34, 3, "Error: nope"),
                         "engine ended after 12.3 s (exit code 3): Error: nope")
        self.assertEqual(proxy.ended_detail(2.0, None), "engine ended after 2.0 s")
        self.assertEqual(proxy.ended_detail(2.0, 1), "engine ended after 2.0 s (exit code 1)")


class AdoptionTests(unittest.TestCase):
    """A proxy started next to a live engine adopts it and never starts a second one."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(64)
        self.old = (proxy._proc, proxy._want_running, proxy._adopted, proxy._adopted_at, proxy._cfg,
                    proxy.ENGINE_HOST, proxy.ENGINE_PORT, json.loads(json.dumps(proxy._guard)))
        proxy.ENGINE_HOST, proxy.ENGINE_PORT = "127.0.0.1", self.srv.getsockname()[1]
        proxy._proc, proxy._want_running, proxy._adopted, proxy._adopted_at = None, False, False, 0.0
        proxy._cfg = proxy.default_config()
        proxy._guard.update(proxy.guard_new())

    def tearDown(self):
        self.srv.close()
        (proxy._proc, proxy._want_running, proxy._adopted, proxy._adopted_at, proxy._cfg,
         proxy.ENGINE_HOST, proxy.ENGINE_PORT, guard) = self.old
        proxy._guard.clear()
        proxy._guard.update(guard)
        self.tmp.cleanup()

    def test_a_live_engine_is_adopted_and_not_started(self):
        with mock.patch.object(proxy, "engine_start", side_effect=AssertionError("must not start")):
            self.assertEqual(proxy._startup_action(), "adopted")
        self.assertIs(proxy.engine_running(), True)
        s = proxy._stats()
        self.assertIs(s["engine_proc"]["running"], True)
        self.assertIs(s["engine_proc"]["managed"], False)

    def test_a_live_adopted_engine_is_never_declared_ended(self):
        self.assertEqual(proxy._startup_action(), "adopted")
        self.assertIs(proxy._engine_ended(), False)
        self.assertIsNone(proxy._guard["stop_reason"])

    def test_stopping_an_adopted_engine_clears_it(self):
        self.assertEqual(proxy._startup_action(), "adopted")
        with mock.patch.object(proxy.subprocess, "run", return_value=None):
            self.assertIs(proxy.engine_stop()["ok"], True)
        self.assertIs(proxy._adopted, False)
        self.srv.close()
        self.assertIs(proxy.engine_running(), False)

    def test_an_adopted_engine_that_dies_gets_the_ended_reason(self):
        self.assertEqual(proxy._startup_action(), "adopted")
        self.srv.close()
        self.assertIs(proxy._engine_ended(), True)
        self.assertEqual(proxy._guard["stop_reason"]["what"], "ended")
        self.assertIn("already running", proxy._guard["stop_reason"]["detail"])

    def test_autostart_waits_for_a_free_port(self):
        self.srv.close()
        proxy._cfg = dict(proxy._cfg, autostart=True)
        self.assertEqual(proxy._startup_action(), "start")     # main() starts the thread, this call does not
        proxy._cfg = dict(proxy._cfg, autostart=False)
        self.assertEqual(proxy._startup_action(), "idle")


class EngineStartPreflightTests(unittest.TestCase):
    """The engine binary and the model must exist, or nothing is spawned and nothing is recorded.

    Every path here is in the test's own temp directory, never the installed binary; the refusal
    tests also patch Popen to an AssertionError, so a regression fails instead of launching.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.old = (proxy.EXE, proxy.LOG_PATH, proxy._cfg, proxy._proc, proxy._proc_started,
                    proxy._want_running, proxy._guard["paused"], list(proxy._guard["starts"]))
        self.exe = os.path.join(d, "engine.exe")
        self.inkling = os.path.join(d, "inkling.gguf")
        self.qwen = os.path.join(d, "qwen.gguf")
        for path in (self.exe, self.inkling, self.qwen):
            open(path, "wb").close()
        proxy.EXE = self.exe
        proxy.LOG_PATH = os.path.join(d, "engine.log")
        cfg = proxy.default_config()
        cfg["model"] = self.inkling
        cfg["qwen4"] = dict(cfg["qwen4"], model=self.qwen)
        proxy._cfg = cfg
        proxy._proc, proxy._proc_started, proxy._want_running = None, 0, False
        proxy._guard["paused"] = False
        proxy._guard["starts"] = []

    def tearDown(self):
        (proxy.EXE, proxy.LOG_PATH, proxy._cfg, proxy._proc, proxy._proc_started,
         proxy._want_running, proxy._guard["paused"], starts) = self.old
        proxy._guard["starts"] = starts
        self.tmp.cleanup()

    def test_missing_binary_refuses_before_spawning(self):
        os.remove(self.exe)
        with mock.patch.object(proxy.subprocess, "Popen",
                               side_effect=AssertionError("Popen must not be called")):
            res = proxy.engine_start(wait=False)
        self.assertIs(res["ok"], False)
        self.assertEqual(res["error"], f"engine binary is missing: {self.exe}")
        self.assertIsNone(proxy._proc)                                   # no process record
        self.assertEqual(proxy._guard["starts"], [])                     # no start attempt

    def test_missing_qwen4_model_refuses(self):
        os.remove(self.qwen)
        proxy._cfg["engine"] = "qwen4"
        with mock.patch.object(proxy.subprocess, "Popen",
                               side_effect=AssertionError("Popen must not be called")):
            res = proxy.engine_start(wait=False)
        self.assertIs(res["ok"], False)
        self.assertEqual(res["error"], f"model file is missing: {self.qwen}")
        self.assertEqual(proxy._guard["starts"], [])

    def test_missing_inkling_model_refuses(self):
        os.remove(self.inkling)
        with mock.patch.object(proxy.subprocess, "Popen",
                               side_effect=AssertionError("Popen must not be called")):
            res = proxy.engine_start(wait=False)
        self.assertIs(res["ok"], False)
        self.assertIn("model file is missing", res["error"])
        self.assertIn(self.inkling, res["error"])
        self.assertEqual(proxy._guard["starts"], [])

    def test_repeated_refusals_never_pause_or_start(self):
        os.remove(self.exe)
        for _ in range(4):
            proxy.engine_start(manual=False, wait=False)
        self.assertEqual(proxy._guard["starts"], [])
        self.assertIs(proxy._guard["paused"], False)

    def test_an_engine_that_exits_reports_the_code_and_the_last_log_line(self):
        class FakeProc:
            pid = 4242

            def poll(self):
                return 1

        log_path = proxy.LOG_PATH
        line = "Error: Unknown argument '--qwen4'. Pass --help for options."

        def fake_popen(args, **kw):
            with open(log_path, "ab") as f:
                f.write((line + "\n").encode())
            return FakeProc()

        with mock.patch.object(proxy.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(proxy.urllib.request, "urlopen", side_effect=OSError("refused")):
            res = proxy.engine_start(wait=True)
        self.assertIs(res["ok"], False)
        self.assertEqual(res["exit_code"], 1)
        self.assertIn("code 1", res["error"])
        self.assertIn("after", res["error"])
        self.assertIn(line, res["error"])

    def test_log_last_line_reads_only_what_this_run_wrote(self):
        with open(proxy.LOG_PATH, "wb") as f:
            f.write(b"a line from an older run\n")
        since = os.path.getsize(proxy.LOG_PATH)
        self.assertEqual(proxy.log_last_line(since), "")
        with open(proxy.LOG_PATH, "ab") as f:
            f.write(b"first new line\nthe last line\n")
        self.assertEqual(proxy.log_last_line(since), "the last line")

    def test_exit_error_names_the_code_and_keeps_the_line(self):
        self.assertEqual(proxy.exit_error(1, 1.23, "Error: Unknown argument '--qwen4'."),
                         "engine exited with code 1 after 1.2 s: Error: Unknown argument '--qwen4'.")
        self.assertIn("code 2", proxy.exit_error(2, 64.0))
        self.assertIn("(see engine.log)", proxy.exit_error(2, 64.0))
        self.assertIn("engine was stopped", proxy.exit_error(None, 2.0, "x"))


# --------------------------------------------------------------------------- GGUF header

class GgufTests(unittest.TestCase):
    def test_reads_string_int_and_float(self):
        data = gguf_bytes([
            ("general.architecture", (8, "qwen4exp")),
            ("qwen4exp.block_count", (4, 40)),
            ("qwen4exp.rope_freq_base", (6, 1000000.0)),
            ("general.alignment", (10, 32)),
            ("general.name", (8, "Qwen4 35B")),
            ("x.flag", (7, True)),
        ])
        meta = proxy.gguf_meta(data)
        self.assertEqual(meta["general.architecture"], "qwen4exp")
        self.assertEqual(meta["qwen4exp.block_count"], 40)
        self.assertAlmostEqual(meta["qwen4exp.rope_freq_base"], 1000000.0, places=1)
        self.assertEqual(meta["general.alignment"], 32)
        self.assertEqual(meta["general.name"], "Qwen4 35B")
        self.assertIs(meta["x.flag"], True)

    def test_version_two_is_accepted(self):
        meta = proxy.gguf_meta(gguf_bytes([("general.architecture", (8, "inkling2_loop"))], version=2))
        self.assertEqual(meta["general.architecture"], "inkling2_loop")

    def test_family_mapping(self):
        self.assertEqual(proxy.family_of_arch("qwen4exp"), "qwen4")
        self.assertEqual(proxy.family_of_arch("inkling2_loop"), "inkling")
        self.assertEqual(proxy.family_of_arch("llama"), "inkling")
        self.assertEqual(proxy.family_of_arch(None), "inkling")

    def test_the_architecture_read_stops_the_parse(self):
        data = bytearray(gguf_bytes([("general.architecture", (8, "qwen4exp"))]))
        struct.pack_into("<Q", data, 16, 2)                       # claim a second kv pair ...
        data += struct.pack("<Q", 3) + b"bad" + struct.pack("<I", 99)   # ... of an unknown type
        with self.assertRaises(ValueError):
            proxy.gguf_meta(bytes(data))
        self.assertEqual(proxy.gguf_meta(bytes(data), want=("general.architecture",))["general.architecture"],
                         "qwen4exp")

    def test_bad_magic(self):
        with self.assertRaises(ValueError):
            proxy.gguf_meta(b"NOPE" + b"\0" * 40)

    def test_truncated_header(self):
        data = gguf_bytes([("general.architecture", (8, "qwen4exp"))])
        with self.assertRaises(proxy.GgufTruncated):
            proxy.gguf_meta(data[:30])

    def test_reads_architecture_from_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            with open(p, "wb") as f:
                f.write(gguf_bytes([("general.architecture", (8, "qwen4exp")),
                                    ("qwen4exp.block_count", (4, 40))]) + b"\0" * 64)
            self.assertEqual(proxy.gguf_arch(p), "qwen4exp")
            self.assertEqual(proxy.family_of_arch(proxy.gguf_arch(p)), "qwen4")

    def test_missing_architecture_is_inkling(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            with open(p, "wb") as f:
                f.write(gguf_bytes([("general.name", (8, "no arch here"))]) + b"\0" * 8)
            self.assertIsNone(proxy.gguf_arch(p))
            self.assertEqual(proxy.family_of_arch(proxy.gguf_arch(p)), "inkling")


# --------------------------------------------------------------------------- config merge

class ConfigTests(unittest.TestCase):
    def test_partial_merge_keeps_the_other_keys(self):
        cfg = proxy.default_config()
        proxy.merge_config(cfg, {"kv": "f16"})
        self.assertEqual(cfg["kv"], "f16")
        self.assertEqual(cfg["max_context"], 8192)
        self.assertEqual(cfg["engine"], "inkling")

    def test_qwen4_block_merges_one_level(self):
        cfg = proxy.default_config()
        proxy.merge_config(cfg, {"engine": "qwen4", "qwen4": {"kv": "q4_0", "mtp": False}})
        self.assertEqual(cfg["engine"], "qwen4")
        self.assertEqual(cfg["qwen4"]["kv"], "q4_0")
        self.assertIs(cfg["qwen4"]["mtp"], False)
        self.assertEqual(cfg["qwen4"]["model"], proxy.QWEN4_DEFAULTS["model"])   # not wiped
        self.assertEqual(cfg["qwen4"]["env"], {"QWEN4_NO_KVSTAGE": "1"})

    def test_env_merges_key_wise(self):
        cfg = proxy.default_config()
        cfg["qwen4"]["env"] = {"QWEN4_NO_KVSTAGE": "1", "QWEN4_KV_DISK_DIR": r"D:\kv",
                               "QWEN4_PLE_CACHE_ROWS": "0"}
        proxy.merge_config(cfg, {"qwen4": {"env": {"QWEN4_NO_KVSTAGE": "1"}}})
        self.assertEqual(cfg["qwen4"]["env"]["QWEN4_KV_DISK_DIR"], r"D:\kv")   # a partial save must not wipe it
        self.assertEqual(cfg["qwen4"]["env"]["QWEN4_PLE_CACHE_ROWS"], "0")
        proxy.merge_config(cfg, {"qwen4": {"env": {"QWEN4_KV_DISK_DIR": ""}}})
        self.assertNotIn("QWEN4_KV_DISK_DIR", cfg["qwen4"]["env"])              # empty deletes

    def test_unknown_keys_are_ignored(self):
        cfg = proxy.default_config()
        proxy.merge_config(cfg, {"nope": 1, "qwen4": {"nope": 2}, "engine": "llama"})
        self.assertNotIn("nope", cfg)
        self.assertNotIn("nope", cfg["qwen4"])
        self.assertEqual(cfg["engine"], "inkling")

    def test_model_dirs_replace(self):
        cfg = proxy.default_config()
        proxy.merge_config(cfg, {"model_dirs": [r"D:\a", "  ", r"E:\b"]})
        self.assertEqual(cfg["model_dirs"], [r"D:\a", r"E:\b"])

    def test_engine_prefill_sanitizes_status_values(self):
        self.assertEqual(proxy._engine_prefill({"prefill_pos": 9412, "prefill_total": 18823}), (9412, 18823))
        self.assertEqual(proxy._engine_prefill({}), (0, 0))
        self.assertEqual(proxy._engine_prefill({"prefill_pos": -5, "prefill_total": "x"}), (0, 0))
        self.assertEqual(proxy._engine_prefill({"prefill_pos": "123", "prefill_total": 456.9}), (123, 456))


class DefaultsTests(unittest.TestCase):
    def test_qwen4_defaults(self):
        q = proxy.DEFAULT_CONFIG["qwen4"]
        self.assertEqual(q["env"], {"QWEN4_NO_KVSTAGE": "1"})
        self.assertEqual((q["max_context"], q["kv"], q["mtp"], q["threads"]), (500000, "q8_0", True, 16))
        self.assertEqual((q["expert_cache_gb"], q["host_cache_gb"], q["chunk"]), (0, 0, 0))

    def test_default_config_is_a_deep_copy(self):
        a, b = proxy.default_config(), proxy.default_config()
        a["qwen4"]["kv"] = "f16"
        self.assertEqual(b["qwen4"]["kv"], "q8_0")


# --------------------------------------------------------------------------- the guard's sensors

class WindowsSensorTests(unittest.TestCase):
    """The guard's numbers are read in-process: no PowerShell, no nvidia-smi, and unknown is never a crash."""

    def test_a_sample_starts_no_program_and_never_raises(self):
        with mock.patch.object(proxy.subprocess, "run", side_effect=AssertionError("no program")), \
                mock.patch.object(proxy.subprocess, "Popen", side_effect=AssertionError("no program")):
            s = proxy.pdh_sample()
            self.assertTrue(s is None or set(s) == {"cpu_c", "util", "perf_pct"})
            t = proxy.nvml_gpu_temp()
            self.assertTrue(t is None or isinstance(t, int))
            self.assertIn(proxy._ac_online(), (True, False, None))

    def test_the_nvml_card_matches_the_old_gpu_card_units(self):
        raw = {"util_gpu": 0, "mem_used_bytes": 7577 * 1048576, "mem_free_bytes": 615 * 1048576,
               "temp_c": 54, "power_mw": 29085}
        card = proxy.gpu_card_from_nvml(raw)
        # 29085 mW = 29.085 W (nvidia-smi's 2-dp print of its own reading lands one hundredth off);
        # memory is bytes -> whole MiB, exactly what the old nvidia-smi card showed.
        self.assertEqual(card, {"util": 0.0, "mem_used_mib": 7577, "mem_free_mib": 615,
                                "temp_c": 54.0, "power_w": 29.09})
        self.assertEqual(set(card), {"util", "mem_used_mib", "mem_free_mib", "temp_c", "power_w"})

    def test_the_gpu_card_reader_starts_no_program(self):
        with mock.patch.object(proxy.subprocess, "run", side_effect=AssertionError("no program")), \
                mock.patch.object(proxy.subprocess, "Popen", side_effect=AssertionError("no program")):
            card = proxy.nvml_gpu_card()      # None off Windows; a real NVML read on the PC, still no process
        self.assertTrue(card is None
                        or set(card) == {"util", "mem_used_mib", "mem_free_mib", "temp_c", "power_w"})

    def test_nvml_is_used_and_nvidia_smi_never_runs_beside_it(self):
        card = {"util": 0.0, "mem_used_mib": 7577, "mem_free_mib": 615, "temp_c": 54.0, "power_w": 29.09}
        with mock.patch.object(proxy, "_nvml_open", return_value=True), \
                mock.patch.object(proxy, "nvml_gpu_card", return_value=card), \
                mock.patch.object(proxy, "_gpu_nvidia_smi", side_effect=AssertionError("must not run")):
            self.assertEqual(proxy._gpu(), (card, "nvml"))
        with mock.patch.object(proxy, "_nvml_open", return_value=True), \
                mock.patch.object(proxy, "nvml_gpu_card", return_value=None), \
                mock.patch.object(proxy, "_gpu_nvidia_smi", side_effect=AssertionError("must not run")):
            self.assertEqual(proxy._gpu(), (None, "none"))

    def test_nvidia_smi_is_only_the_setup_fallback(self):
        card = {"util": 1.0, "mem_used_mib": 2.0, "mem_free_mib": 3.0, "temp_c": 4.0, "power_w": 5.0}
        with mock.patch.object(proxy, "_nvml_open", return_value=False), \
                mock.patch.object(proxy, "_gpu_nvidia_smi", return_value=card):
            self.assertEqual(proxy._gpu(), (card, "nvidia-smi"))
        with mock.patch.object(proxy, "_nvml_open", return_value=False), \
                mock.patch.object(proxy, "_gpu_nvidia_smi", return_value=None):
            self.assertEqual(proxy._gpu(), (None, "none"))

    def test_the_guard_sample_uses_only_in_process_sensors(self):
        with mock.patch.object(proxy, "pdh_sample", return_value={"cpu_c": 58.9, "util": 3.0, "perf_pct": 90.0}), \
                mock.patch.object(proxy, "nvml_gpu_temp", return_value=55), \
                mock.patch.object(proxy, "_ac_online", return_value=None), \
                mock.patch.object(proxy.subprocess, "run", side_effect=AssertionError("no program")):
            self.assertEqual(proxy.guard_sample(), {"cpu_c": 58.9, "gpu_c": 55, "ac_online": None})

    def test_cpu_temperature_is_the_zone_named_thrm(self):
        zones = [(r"\_TZ.THRM", 332.05), (r"\_TZ.TZ01", 293.15)]    # the PC's two zones, 6 Dec 2026
        self.assertEqual(proxy.pdh_cpu_temp(zones), 58.9)
        self.assertIsNone(proxy.pdh_cpu_temp([(r"\_TZ.TZ01", 293.15)]))
        self.assertIsNone(proxy.pdh_cpu_temp([]))
        self.assertIsNone(proxy.pdh_cpu_temp([(r"\_TZ.THRM", 3131.5)]))   # decikelvin, not Kelvin

    def test_kelvin_conversion(self):
        self.assertEqual(proxy._kelvin_c(332.05), 58.9)
        self.assertEqual(proxy._kelvin_c("332.05"), 58.9)
        self.assertIsNone(proxy._kelvin_c(3131.5))
        self.assertIsNone(proxy._kelvin_c("nope"))

    def test_utilization_comes_from_the_same_query(self):
        with mock.patch.object(proxy, "pdh_sample",
                               return_value={"cpu_c": 58.9, "util": 12.5, "perf_pct": 90.0, "disk": {"read_bytes_s": 120}}):
            self.assertEqual(proxy._cpu_and_disk(), ({"util": 12.5, "perf_pct": 90.0}, {"read_bytes_s": 120}))
        with mock.patch.object(proxy, "pdh_sample", return_value=None):
            self.assertEqual(proxy._cpu_and_disk(), (None, None))


# --------------------------------------------------------------------------- guard rules

class GuardStopTests(unittest.TestCase):
    def test_cpu_limit_stops_the_engine(self):
        st = proxy.guard_new()
        self.assertEqual(step(st, 0, True, cpu=87.9), None)
        self.assertEqual(step(st, 1, True, cpu=88.0), "stop")
        self.assertEqual(st["stop_reason"]["what"], "cpu")
        self.assertEqual(set(st["stop_reason"]), {"what", "detail", "at"})

    def test_gpu_limit_stops_the_engine(self):
        st = proxy.guard_new()
        self.assertEqual(step(st, 0, True, gpu=82.9), None)
        self.assertEqual(step(st, 1, True, gpu=83.0), "stop")
        self.assertEqual(st["stop_reason"]["what"], "gpu")

    def test_stop_is_asked_once(self):
        st = proxy.guard_new()
        self.assertEqual(step(st, 0, True, cpu=90.0), "stop")
        self.assertIsNone(step(st, 1, True, cpu=90.0))
        self.assertEqual(step(st, 2, False), None)          # engine gone: stop_pending cleared
        self.assertIsNotNone(st["stop_reason"])

    def test_charger_gone_for_more_than_three_seconds(self):
        st = proxy.guard_new()
        self.assertIsNone(step(st, 0, True, ac=False))
        self.assertIsNone(step(st, 2, True, ac=False))
        self.assertEqual(step(st, 3, True, ac=False), None)   # 3 s is not "more than 3 s"
        self.assertEqual(step(st, 4, True, ac=False), "stop")
        self.assertEqual(st["stop_reason"]["what"], "charger")

    def test_short_charger_drop_is_a_blip(self):
        st = proxy.guard_new()
        step(st, 0, True, ac=False)
        step(st, 1, True, ac=False)
        step(st, 2, True, ac=True)
        self.assertEqual(st["ac_blips"], 1)
        self.assertIsNone(st["stop_reason"])
        step(st, 3, True, ac=False)
        step(st, 4, True, ac=True)
        self.assertEqual(st["ac_blips"], 2)

    def test_long_charger_drop_is_not_a_blip(self):
        st = proxy.guard_new()
        for t in range(0, 6):
            step(st, t, True, ac=False)
        self.assertEqual(st["stop_reason"]["what"], "charger")
        step(st, 6, True, ac=True)
        self.assertEqual(st["ac_blips"], 0)

    def test_unknown_temperature_stops_after_three_seconds(self):
        st = proxy.guard_new()
        for t in range(0, 12):                     # a known reading for the 10 s warm-up
            self.assertIsNone(step(st, t, True))
        self.assertIsNone(step(st, 12, True, cpu=None))
        self.assertIsNone(step(st, 14, True, cpu=None))
        self.assertEqual(step(st, 15, True, cpu=None), "stop")
        self.assertEqual(st["stop_reason"]["what"], "cpu")

    def test_gpu_unknown_also_stops(self):
        st = proxy.guard_new()
        for t in range(0, 11):
            step(st, t, True)
        step(st, 11, True, gpu=None)
        self.assertIsNone(step(st, 13, True, gpu=None))
        self.assertEqual(step(st, 14, True, gpu=None), "stop")
        self.assertEqual(st["stop_reason"]["what"], "gpu")

    def test_unknown_reading_does_not_stop_during_warmup(self):
        st = proxy.guard_new()
        for t in range(0, 10):
            self.assertIsNone(step(st, t, True, cpu=None, gpu=None))
        self.assertEqual(step(st, 10, True, cpu=None, gpu=None), "stop")


class GuardRestartTests(unittest.TestCase):
    def _stopped_by_charger(self):
        """Running with the charger gone from t=0: the stop lands at t=4, absent_since at t=5."""
        st = proxy.guard_new()
        for t in range(0, 5):
            action = step(st, t, True, ac=False)
        self.assertEqual(action, "stop")
        self.assertEqual(step(st, 5, False, ac=False), None)
        return st

    def test_restart_needs_15s_absent_10s_ac_and_15s_cool(self):
        st = self._stopped_by_charger()
        first = None
        for t in range(6, 40):
            if first is None and step(st, t, False, ac=(t >= 10)) == "start":
                first = t
        self.assertEqual(first, 20)      # absent since t=5 + 15 s; AC back at t=10 + 10 s; cool since t=5 + 15 s

    def test_no_restart_without_a_guard_stop(self):
        st = proxy.guard_new()           # e.g. the owner pressed Stop: no reason, no auto start
        for t in range(0, 400):
            self.assertIsNone(step(st, t, False))
        self.assertIsNone(st["stop_reason"])

    def test_restart_waits_for_ac(self):
        st = self._stopped_by_charger()
        actions = [step(st, t, False, ac=False) for t in range(6, 120)]
        self.assertNotIn("start", actions)

    def test_restart_waits_for_cooling(self):
        st = self._stopped_by_charger()
        self.assertIsNone(step(st, 5, False, cpu=85.0))
        first = None
        for t in range(6, 60):
            if first is None and step(st, t, False, cpu=(85.0 if t < 20 else 80.0)) == "start":
                first = t
        self.assertEqual(first, 35)      # under 84 C from t=20, then 15 s, all other gates passed

    def test_three_starts_in_thirty_minutes_pause_the_auto_restart(self):
        st = proxy.guard_new()
        for t in (0, 1, 2):
            proxy.guard_record_start(st, manual=False, now=t)
        self.assertIs(st["paused"], True)
        self.assertEqual(proxy.guard_view(st)["auto_restart"], "paused")
        self.assertEqual(step(st, 10, True, cpu=89.0), "stop")
        first = None
        for t in range(11, 2000):
            if first is None and step(st, t, False) == "start":
                first = t
        self.assertEqual(first, 1800)    # the 30 minutes of the first start run out
        self.assertEqual(proxy.guard_view(st)["auto_restart"], "on")

    def test_a_requested_start_unpauses(self):
        st = proxy.guard_new()
        for t in (0, 1, 2):
            proxy.guard_record_start(st, manual=False, now=t)
        self.assertIs(st["paused"], True)
        proxy.guard_record_start(st, manual=True, now=3)
        self.assertIs(st["paused"], False)
        self.assertEqual(st["starts"], [])          # a requested start resets the automatic-start budget

    def test_view_has_the_contract_keys(self):
        v = proxy.guard_view(proxy.guard_new())
        self.assertEqual(set(v), {"cpu_c", "gpu_c", "ac_online", "ac_blips", "auto_restart", "stop_reason",
                                  "cpu_source", "gpu_source"})
        self.assertEqual(v["auto_restart"], "on")
        self.assertIsNone(v["stop_reason"])
        self.assertEqual((v["cpu_source"], v["gpu_source"]), ("none", "none"))


# --------------------------------------------------------------------------- models on disk

class ModelsTests(unittest.TestCase):
    def _tree(self, d):
        with open(os.path.join(d, "inkling.gguf"), "wb") as f:
            f.write(gguf_bytes([("general.architecture", (8, "inkling2_loop"))]) + b"\0" * 16)
        sub = os.path.join(d, "sub")
        os.makedirs(sub)
        qpath = os.path.join(sub, "qwen.gguf")
        with open(qpath, "wb") as f:
            f.write(gguf_bytes([("general.architecture", (8, "qwen4exp"))]) + b"\0" * 16)
        with open(qpath + ".ple-0-1024.bin", "wb") as f:
            f.write(b"\0" * 8)
        with open(os.path.join(d, "qwen2.gguf"), "wb") as f:
            f.write(gguf_bytes([("general.architecture", (8, "qwen4exp"))]) + b"\0" * 16)
        with open(os.path.join(d, "notes.txt"), "w") as f:
            f.write("not a model")
        return qpath

    def test_scan_finds_every_gguf_recursively(self):
        with tempfile.TemporaryDirectory() as d:
            qpath = self._tree(d)
            res = proxy.scan_models([d])
            self.assertIsNone(res["error"])
            self.assertEqual(res["dirs"], [d])
            names = {m["name"]: m for m in res["models"]}
            self.assertEqual(set(names), {"inkling", "qwen", "qwen2"})
            q = names["qwen"]
            self.assertEqual(q["path"], qpath)
            self.assertEqual(q["id"], hashlib.sha1(qpath.encode("utf-8")).hexdigest())
            self.assertEqual(q["family"], "qwen4")
            self.assertIs(q["sidecar"], True)
            self.assertGreater(q["size_bytes"], 0)
            self.assertGreater(q["modified"], 0)
            self.assertEqual(names["inkling"]["family"], "inkling")
            self.assertIsNone(names["inkling"]["sidecar"])
            self.assertIs(names["qwen2"]["sidecar"], False)

    def test_missing_directory_is_reported_not_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            res = proxy.scan_models([os.path.join(d, "nope"), d])
            self.assertIsNotNone(res["error"])
            self.assertIn("not a directory", res["error"])
            self.assertEqual(len(res["models"]), 3)

    def test_models_list_caches_by_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            cfg = proxy.default_config()
            cfg["model_dirs"] = [d]
            old = proxy._cfg
            try:
                proxy._cfg = cfg
                a = proxy.models_list()
                b = proxy.models_list()
                self.assertEqual(len(a["models"]), 3)
                self.assertIs(a, b)                 # served from the cache
                c = proxy.models_list(force=True)
                self.assertIsNot(c, b)
            finally:
                proxy._cfg = old


# --------------------------------------------------------------------------- stats and external mode

class StatsTests(unittest.TestCase):
    def test_managed_stats_carry_the_new_keys(self):
        old = (proxy._proc, proxy._proc_started, proxy._cfg)
        try:
            proxy._proc, proxy._proc_started = None, 0        # independent of what other tests ran first
            proxy._cfg = proxy.default_config()
            s = proxy._stats()
            self.assertEqual(s["engine_family"], "inkling")
            self.assertEqual(set(s["guard"]),
                             {"cpu_c", "gpu_c", "ac_online", "ac_blips", "auto_restart", "stop_reason",
                              "cpu_source", "gpu_source"})
            self.assertIn("models_error", s)
            self.assertIs(s["engine_proc"]["managed"], False)  # nothing started here
            self.assertIs(s["external"], False)
            self.assertIn("config", s)
            self.assertEqual(s["config"]["engine"], "inkling")
            self.assertIn(s["gpu_card_source"], ("nvml", "nvidia-smi", "none"))
        finally:
            proxy._proc, proxy._proc_started, proxy._cfg = old

    def test_the_gpu_card_source_reaches_stats(self):
        old = dict(proxy._snap)
        try:
            proxy._snap.update(gpu=None, gpu_card_source="nvidia-smi")
            self.assertEqual(proxy._stats()["gpu_card_source"], "nvidia-smi")
            proxy._snap["gpu_card_source"] = None
            self.assertEqual(proxy._stats()["gpu_card_source"], "none")
        finally:
            proxy._snap.clear()
            proxy._snap.update(old)

    def test_proc_memory_is_none_without_a_pid(self):
        self.assertIsNone(proxy._proc_memory(None))
        self.assertIsNone(proxy._proc_memory(0))
        if proxy.os.name != "nt":
            self.assertIsNone(proxy._proc_memory(4242))   # off Windows it never opens a handle

    def test_stats_carry_the_engine_process_memory(self):
        class LiveProc:
            pid = 4242

            def poll(self):
                return None

        old = (proxy._proc, proxy._proc_started, dict(proxy._snap))
        try:
            proxy._proc, proxy._proc_started = LiveProc(), 1.0
            proxy._snap.update(engine={"pos": 10})
            with mock.patch.object(proxy, "_proc_memory", return_value=(111, 222)) as pm:
                s = proxy._stats()
            pm.assert_called_once_with(4242)
            self.assertEqual(s["engine"]["process_ws_bytes"], 111)
            self.assertEqual(s["engine"]["process_private_bytes"], 222)
            self.assertEqual(s["engine"]["pos"], 10)
            self.assertNotIn("process_ws_bytes", proxy._snap["engine"])   # snapshot untouched
            with mock.patch.object(proxy, "_proc_memory", return_value=None):
                s = proxy._stats()
            self.assertIsNone(s["engine"]["process_ws_bytes"])
            self.assertIsNone(s["engine"]["process_private_bytes"])
        finally:
            proxy._proc, proxy._proc_started, snap = old
            proxy._snap.clear()
            proxy._snap.update(snap)

    def test_family_from_the_live_engine_models(self):
        self.assertEqual(proxy.family_from_models({"data": [{"id": "qwen4-35b-a3b"}]}), "qwen4")
        self.assertEqual(proxy.family_from_models({"data": [{"id": "Inkling-2-Mini"}]}), "inkling")
        self.assertIsNone(proxy.family_from_models({"data": []}))
        self.assertIsNone(proxy.family_from_models(None))

    def test_manual_sleep_sets_idle_sleeping_and_wakes_on_request(self):
        old_sleep = proxy._idle_sleeping
        old_want = proxy._want_running
        old_proc = proxy._proc
        try:
            proxy._proc = None
            with mock.patch.object(proxy.subprocess, "run"):
                res = proxy.engine_stop(manual=True, for_idle_sleep=True)
            self.assertIs(res["ok"], True)
            self.assertIs(proxy._idle_sleeping, True)
            self.assertIs(proxy._want_running, False)
            self.assertIs(proxy._stats()["idle_sleeping"], True)

            with mock.patch.object(proxy, "engine_running", side_effect=[False, True]), \
                 mock.patch.object(proxy, "engine_start", return_value={"ok": True, "ready": True}) as start_mock, \
                 mock.patch.object(proxy, "_port_alive", return_value=True):
                ok, err = proxy._ensure_awake_for_request()
            self.assertIs(ok, True)
            self.assertEqual(err, "")
            start_mock.assert_called_once_with(manual=True, wait=True)
        finally:
            proxy._idle_sleeping = old_sleep
            proxy._want_running = old_want
            proxy._proc = old_proc

    def test_kv_disk_env_and_flush_before_idle_sleep(self):
        cfg = {
            "engine": "qwen4",
            "qwen4": {"kv_disk_dir": r"D:\kv-cache", "kv_disk_gb": 128, "env": {"QWEN4_NO_KVSTAGE": "1"}},
        }
        env = proxy.engine_env(cfg)
        self.assertEqual(env["QWEN4_KV_DISK_DIR"], r"D:\kv-cache")
        self.assertEqual(env["QWEN4_KV_DISK_GB"], "128")

        old_sleep = proxy._idle_sleeping
        old_want = proxy._want_running
        old_proc = proxy._proc
        try:
            proxy._proc = None
            with mock.patch.object(proxy, "engine_running", return_value=True), \
                 mock.patch.object(proxy.urllib.request, "urlopen") as url_mock, \
                 mock.patch.object(proxy.subprocess, "run"):
                url_mock.return_value.read.return_value = b'{"ok":true}'
                res = proxy.engine_stop(manual=True, for_idle_sleep=True)
            self.assertIs(res["ok"], True)
            req = url_mock.call_args[0][0]
            self.assertTrue(req.full_url.endswith("/v1/kv/flush"))
        finally:
            proxy._idle_sleeping = old_sleep
            proxy._want_running = old_want
            proxy._proc = old_proc


class ExternalModeTests(unittest.TestCase):
    def setUp(self):
        self.ext = _load_proxy(external=True)

    def test_external_never_starts_or_stops(self):
        self.assertIs(self.ext.EXTERNAL, True)
        for fn in (self.ext.engine_start, self.ext.engine_stop):
            res = fn()
            self.assertIs(res["ok"], False)
            self.assertIn("STRATA_EXTERNAL_ENGINE", res["error"])

    def test_external_stats(self):
        s = self.ext._stats()
        self.assertIs(s["external"], True)
        self.assertIsNone(s["config"])
        self.assertIs(s["engine_proc"]["managed"], False)
        self.assertIs(s["engine_proc"]["external"], True)
        self.assertIsNone(s["engine_family"])          # no live engine in this test


class RealtimeMetricsTests(unittest.TestCase):
    def test_sse_text_estimate_handles_thinking_and_tool_calls(self):
        # Anthropic thinking_delta
        line_think = b'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hello world!"}}'
        self.assertEqual(proxy._sse_text_estimate(line_think), 3)
        # Anthropic input_json_delta
        line_json = b'data: {"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\\"a\\":1234}"}}'
        self.assertEqual(proxy._sse_text_estimate(line_json), 2)
        # OpenAI tool_calls delta
        line_tc = b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read","arguments":"{\\"path\\":\\"/tmp/x\\"}"}}]}}]}'
        self.assertGreater(proxy._sse_text_estimate(line_tc), 0)

    def test_extract_usage_and_timings_openai_and_anthropic(self):
        openai_final = (
            b'data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":45,'
            b'"prefill_tokens_per_second":400.0,"decode_tokens_per_second":30.5},'
            b'"timings":{"prefill_ms":3000.0,"decode_ms":1475.4}}'
        )
        m1 = proxy._extract_usage_and_timings(openai_final)
        self.assertEqual(m1["prompt_tokens"], 1200)
        self.assertEqual(m1["completion_tokens"], 45)
        self.assertEqual(m1["prefill_tok_s"], 400.0)
        self.assertEqual(m1["decode_tok_s"], 30.5)

        anth_start = b'data: {"type":"message_start","message":{"usage":{"input_tokens":850,"output_tokens":0}}}'
        m2 = proxy._extract_usage_and_timings(anth_start)
        self.assertEqual(m2["prompt_tokens"], 850)

        anth_delta = b'data: {"type":"message_delta","usage":{"output_tokens":72}}'
        m3 = proxy._extract_usage_and_timings(anth_delta)
        self.assertEqual(m3["completion_tokens"], 72)

    def test_live_requests_tracks_live_decode_rate_and_exact_completion(self):
        lr = proxy.LiveRequests()
        rid = lr.start("/v1/chat/completions", prompt_tokens_est=100, prompt_chars=400, stream=True, now=10.0)
        lr.set_prompt_tokens(rid, 128)
        lr.note_chunk(rid, gen_est=10, now=11.0)
        lr.note_chunk(rid, gen_est=15, now=11.5)
        lr.note_chunk(rid, gen_est=15, now=12.0)
        snap = lr.snapshot(now=12.0)["active"]
        self.assertEqual(snap["state"], "decode")
        self.assertEqual(snap["prompt_tokens"], 128)
        self.assertEqual(snap["gen_tokens_est"], 40)
        self.assertEqual(snap["decode_tok_s"], 40.0)

        fin = lr.finish(rid, http_status=200, prompt_tokens=128, completion_tokens=42,
                        prefill_tok_s=128.0, decode_tok_s=42.0, now=12.0)
        self.assertEqual(fin["prompt_tokens"], 128)
        self.assertEqual(fin["completion_tokens"], 42)
        self.assertEqual(fin["prefill_tok_s"], 128.0)
        self.assertEqual(fin["decode_tok_s"], 42.0)

    def test_kv_hit_rate_uses_engine_total_prompt_tokens(self):
        old_snap = dict(proxy._snap)
        old_counters = dict(proxy._counters)
        try:
            proxy._counters.update(requests=10, prompt_tokens=50000, completion_tokens=100)
            proxy._snap["engine"] = {"prefix_tokens_saved": 3000, "total_prompt_tokens": 6000}
            s = proxy._stats()
            self.assertEqual(s["kv_hit_rate"], 0.5)
        finally:
            proxy._snap.clear()
            proxy._snap.update(old_snap)
            proxy._counters.update(old_counters)

    def test_proxy_inference_path_counters_and_non_inference_excluded(self):
        self.assertIn("/v1/chat/completions", proxy.INFERENCE_PATHS)
        self.assertIn("/v1/messages", proxy.INFERENCE_PATHS)
        self.assertNotIn("/v1/kv/flush", proxy.INFERENCE_PATHS)
        self.assertNotIn("/v1/messages/count_tokens", proxy.INFERENCE_PATHS)

    def test_error_request_never_computes_prefill_or_decode_rate(self):
        lr = proxy.LiveRequests()
        rid = lr.start("/v1/chat/completions", prompt_tokens_est=20000, prompt_chars=80000, stream=True, now=10.0)
        fin = lr.finish(rid, http_status=502, error="connection refused", now=12.0)
        self.assertEqual(fin["state"], "error")
        self.assertIsNone(fin["prefill_tok_s"])
        self.assertIsNone(fin["decode_tok_s"])

    def test_stats_promotes_active_request_from_engine_decode_phase(self):
        old_snap = dict(proxy._snap)
        old_live_inflight = dict(proxy._live._inflight)
        old_proc = proxy._proc
        try:
            class LiveProc:
                pid = 4242
                def poll(self): return None
            proxy._proc = LiveProc()
            rid = proxy._live.start("/v1/chat/completions", prompt_tokens_est=1000, prompt_chars=4000, stream=True, now=time.time() - 5.0)
            proxy._snap.update(
                ts=time.time(),
                engine_up=True,
                engine={"busy": True, "phase": "decode", "prefill_tok_s": 420.5, "decode_pos": 48, "decode_tok_s": 31.4},
            )
            with mock.patch.object(proxy, "_proc_memory", return_value=None), \
                 mock.patch.object(proxy, "nvml_process_vram", return_value=None):
                s = proxy._stats()
            act = s["live_requests"]["active"]
            self.assertEqual(act["state"], "decode")
            self.assertEqual(act["prefill_tok_s"], 420.5)
            self.assertEqual(act["gen_tokens_est"], 48)
            self.assertEqual(act["decode_tok_s"], 31.4)
        finally:
            proxy._proc = old_proc
            proxy._live.reset()
            proxy._live._inflight.update(old_live_inflight)
            proxy._snap.clear()
            proxy._snap.update(old_snap)

    def test_stats_uses_engine_prefill_tok_s_during_prefill(self):
        old_snap = dict(proxy._snap)
        old_proc = proxy._proc
        try:
            class LiveProc:
                pid = 4242
                def poll(self): return None
            proxy._proc = LiveProc()
            proxy._live.start("/v1/chat/completions", prompt_tokens_est=1000, prompt_chars=4000, stream=True, now=time.time() - 5.0)
            proxy._snap.update(
                ts=time.time(),
                engine_up=True,
                engine={"busy": True, "phase": "prefill", "prefill_pos": 2500, "prefill_total": 5000, "prefill_tok_s": 512.3, "decode_pos": 0},
            )
            with mock.patch.object(proxy, "_proc_memory", return_value=None), \
                 mock.patch.object(proxy, "nvml_process_vram", return_value=None):
                s = proxy._stats()
            act = s["live_requests"]["active"]
            self.assertEqual(act["state"], "prefill")
            self.assertEqual(act["prefill_tok_s"], 512.3)
            self.assertEqual(act["prefill_done_tokens"], 2500)
        finally:
            proxy._proc = old_proc
            proxy._live.reset()
            proxy._snap.clear()
            proxy._snap.update(old_snap)

    def test_cached_hit_extracts_cached_tokens_and_avoids_inflated_rate(self):
        chunk = (
            b'data: {"choices":[],"usage":{"prompt_tokens":36102,"completion_tokens":50,'
            b'"prefill_tokens_per_second":0.0,"decode_tokens_per_second":33.5},'
            b'"timings":{"prefill_ms":130.0,"decode_ms":1492.5,"cached_tokens":36102}}'
        )
        m = proxy._extract_usage_and_timings(chunk)
        self.assertEqual(m["cached_tokens"], 36102)
        lr = proxy.LiveRequests()
        rid = lr.start("/v1/chat/completions", prompt_tokens_est=36102, prompt_chars=144408, stream=True, now=10.0)
        lr.note_chunk(rid, gen_est=5, now=10.2)
        fin = lr.finish(
            rid, http_status=200, prompt_tokens=36102, completion_tokens=50,
            cached_tokens=m.get("cached_tokens"), prefill_tok_s=m.get("prefill_tok_s"),
            decode_tok_s=m.get("decode_tok_s"), now=11.7,
        )
        self.assertEqual(fin["cached_tokens"], 36102)
        self.assertIsNone(fin["prefill_tok_s"])
        self.assertEqual(fin["decode_tok_s"], 33.5)


class RequestTraceTests(unittest.TestCase):
    """Persisted trace rows behind LiveRequests, in a throwaway SQLite database."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "trace.db")
        self.trace = proxy.RequestTrace(self.db_path)
        self._traces = [self.trace]
        self.live = proxy.LiveRequests(trace=self.trace)
        self._old_snap = dict(proxy._snap)
        proxy._snap.update(engine={"busy": False}, trace_test_marker="snap-marker")

    def tearDown(self):
        proxy._snap.clear()
        proxy._snap.update(self._old_snap)
        for trace in self._traces:
            if trace.db is not None:
                trace.db.close()
                trace.db = None
        self._tmp.cleanup()

    def _rows(self, sql, params=()):
        db = sqlite3.connect(self.db_path)
        try:
            return db.execute(sql, params).fetchall()
        finally:
            db.close()

    def _requests(self, run_id=None):
        rows = self._rows(
            """SELECT run_id, request_id, session_id, started_at, ended_at, path, state, http_status, result
               FROM requests WHERE run_id = ? ORDER BY request_id""",
            (run_id or self.trace.run_id,),
        )
        return [
            {
                "run_id": row[0], "request_id": row[1], "session_id": row[2],
                "started_at": row[3], "ended_at": row[4], "path": row[5],
                "state": row[6], "http_status": row[7],
                "result": json.loads(row[8]) if row[8] is not None else None,
            }
            for row in rows
        ]

    def _events(self, rid, run_id=None):
        rows = self._rows(
            """SELECT kind, at, data, system_zlib FROM request_events
               WHERE run_id = ? AND request_id = ? ORDER BY id""",
            (run_id or self.trace.run_id, rid),
        )
        return [
            {
                "kind": kind, "at": at, "data": json.loads(data),
                "system_zlib": system_zlib,
                "system": json.loads(zlib.decompress(system_zlib)) if system_zlib is not None else None,
            }
            for kind, at, data, system_zlib in rows
        ]

    def _assembled(self, rid, direction, run_id=None):
        rows = self._rows(
            """SELECT b.bytes_zlib FROM trace_blocks AS t
               JOIN trace_blobs AS b ON b.digest = t.digest
               WHERE t.run_id = ? AND t.request_id = ? AND t.direction = ?
               ORDER BY t.seq""",
            (run_id or self.trace.run_id, rid, direction),
        )
        return b"".join(zlib.decompress(row[0]) for row in rows)

    def _start(self, now, body=b"{}", session_id="sess-1", stream=True):
        return self.live.start(
            "/v1/chat/completions", prompt_tokens_est=100, prompt_chars=len(body),
            stream=stream, now=now, body=body,
            headers=[("Content-Type", "application/json"), ("X-Strata-Session-Id", session_id)],
            session_id=session_id,
        )

    def test_assembled_request_and_response_bytes_are_lossless(self):
        body = (
            b"\x00\xffprefix"
            + b"\x01" * 32768
            + b"\x02" * 32768
            + bytes(range(256)) * 5
            + b"tail\x00\xff"
        )
        rid = self._start(100.0, body=body)
        first = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\x00\xff'
        second = bytes(range(256)) + b"\x00end"
        self.trace.chunk(rid, 0, first)
        self.trace.chunk(rid, 1, second)
        self.live.finish(rid, http_status=200, now=101.0)
        self.assertIsNone(self.trace.error)
        self.assertEqual(self._assembled(rid, "request"), body)
        self.assertEqual(self._assembled(rid, "response"), first + second)
        request_seqs = [
            row[0] for row in self._rows(
                "SELECT seq FROM trace_blocks WHERE run_id = ? AND request_id = ? AND direction = 'request' ORDER BY seq",
                (self.trace.run_id, rid),
            )
        ]
        self.assertEqual(request_seqs, [0, 1, 2])
        response_seqs = [
            row[0] for row in self._rows(
                "SELECT seq FROM trace_blocks WHERE run_id = ? AND request_id = ? AND direction = 'response' ORDER BY seq",
                (self.trace.run_id, rid),
            )
        ]
        self.assertEqual(response_seqs, [0, 1])

    def test_repeated_request_body_is_stored_as_one_blob(self):
        body = b'{"prompt":"same body"}' + bytes(range(256))
        rids = []
        for i in range(3):
            rid = self._start(100.0 + i, body=body, session_id=f"sess-{i}", stream=False)
            rids.append(rid)
            self.live.finish(rid, http_status=200, prompt_tokens=10, completion_tokens=1, now=100.5 + i)
        blobs = self._rows("SELECT digest, bytes_zlib FROM trace_blobs")
        self.assertEqual(len(blobs), 1)
        self.assertEqual(zlib.decompress(blobs[0][1]), body)
        blocks = self._rows(
            "SELECT request_id, seq, digest FROM trace_blocks WHERE direction = 'request' ORDER BY request_id, seq"
        )
        self.assertEqual([(row[0], row[1]) for row in blocks], [(rid, 0) for rid in rids])
        self.assertEqual(len({row[2] for row in blocks}), 1)
        for rid in rids:
            self.assertEqual(self._assembled(rid, "request"), body)

    def test_state_transitions_snapshot_and_persisted_events(self):
        rid1 = self._start(100.0, body=b'{"n":1}')
        rid2 = self._start(100.25, body=b'{"n":2}')
        snap = self.live.snapshot(now=100.5)
        self.assertEqual(snap["active"]["id"], rid1)
        self.assertEqual(snap["active"]["state"], "prefill")
        self.assertEqual([row["id"] for row in snap["queued"]], [rid2])
        self.assertEqual(snap["queued"][0]["state"], "queued")
        self.assertEqual(snap["recent"], [])

        sample_state = {
            "ts": 100.75,
            "engine": {"busy": True, "phase": "prefill", "prefill_pos": 250,
                       "prefill_total": 500, "prefill_tok_s": 512.34},
        }
        self.live.sample(sample_state, 100.75)
        self.live.note_chunk(rid1, gen_est=4, now=101.0)
        self.live.note_chunk(rid1, gen_est=6, now=101.25)
        snap = self.live.snapshot(now=101.25)
        self.assertEqual(snap["active"]["state"], "decode")
        self.assertEqual(snap["active"]["first_token_s"], 1.0)
        self.assertEqual(snap["active"]["gen_tokens_est"], 10)

        self.trace.chunk(rid1, 0, b"data: hello\n")
        fin1 = self.live.finish(
            rid1, http_status=200, prompt_tokens=500, completion_tokens=10,
            now=102.0, metrics={"decode_tok_s": 10.0},
        )
        self.assertEqual(fin1["state"], "completed")
        snap = self.live.snapshot(now=102.0)
        self.assertEqual(snap["active"]["id"], rid2)
        self.assertEqual(snap["active"]["state"], "prefill")
        self.assertEqual(snap["queued"], [])
        self.assertEqual([row["id"] for row in snap["recent"]], [rid1])

        fin2 = self.live.finish(rid2, http_status=500, now=102.5)
        self.assertEqual(fin2["state"], "error")
        self.assertEqual(fin2["error"], "HTTP 500")
        snap = self.live.snapshot(now=102.5)
        self.assertIsNone(snap["active"])
        self.assertEqual([row["id"] for row in snap["recent"]], [rid2, rid1])

        rows = self._requests()
        self.assertEqual(
            [(row["request_id"], row["session_id"], row["state"]) for row in rows],
            [(rid1, "sess-1", "completed"), (rid2, "sess-1", "error")],
        )
        self.assertTrue(all(row["run_id"] == self.trace.run_id for row in rows))
        self.assertEqual(rows[0]["ended_at"], 102.0)
        self.assertEqual(rows[0]["http_status"], 200)
        self.assertEqual(rows[0]["result"]["id"], rid1)
        self.assertEqual(rows[0]["result"]["state"], "completed")
        self.assertEqual(rows[0]["result"]["prompt_tokens"], 500)
        self.assertEqual(rows[0]["result"]["completion_tokens"], 10)
        self.assertEqual(rows[0]["result"]["engine_metrics"], {"decode_tok_s": 10.0})
        self.assertEqual(rows[1]["result"]["state"], "error")
        self.assertEqual(rows[1]["result"]["http_status"], 500)

        events1 = self._events(rid1)
        self.assertEqual([event["kind"] for event in events1], ["start", "sample", "first_token", "finish"])
        self.assertEqual([event["at"] for event in events1], [100.0, 100.75, 101.0, 102.0])
        self.assertEqual(
            [event["data"]["state"] for event in events1],
            ["prefill", "prefill", "decode", "completed"],
        )
        self.assertIsNone(events1[0]["system_zlib"])
        self.assertEqual(events1[1]["system"], sample_state)
        self.assertEqual(events1[1]["data"]["prefill_tok_s"], 512.3)
        self.assertEqual(events1[1]["data"]["prefill_done_tokens"], 250)
        self.assertEqual(events1[1]["data"]["prompt_tokens"], 500)
        self.assertIsNone(events1[2]["system_zlib"])
        self.assertEqual(events1[3]["system"]["trace_test_marker"], "snap-marker")
        self.assertEqual(events1[3]["system"]["engine"], {"busy": False})
        self.assertEqual(self._assembled(rid1, "response"), b"data: hello\n")

        events2 = self._events(rid2)
        self.assertEqual([event["kind"] for event in events2], ["start", "promoted", "finish"])
        self.assertEqual([event["data"]["state"] for event in events2], ["queued", "prefill", "error"])
        self.assertEqual(events2[1]["at"], 102.0)
        self.assertIsNone(events2[1]["system_zlib"])

    def test_restart_marks_unfinished_rows_interrupted_and_keeps_events(self):
        rid1 = self._start(100.0)
        rid2 = self._start(100.25)
        old_run = self.trace.run_id

        restarted_trace = proxy.RequestTrace(self.db_path)
        self._traces.append(restarted_trace)
        restarted = proxy.LiveRequests(trace=restarted_trace)
        new_body = b'{"new":true}'
        new_rid = restarted.start(
            "/v1/chat/completions", prompt_tokens_est=10, prompt_chars=len(new_body),
            stream=False, now=200.0, body=new_body,
            headers=[("Content-Type", "application/json")], session_id="sess-2",
        )

        rows = self._requests(old_run)
        self.assertEqual(
            [(row["request_id"], row["state"], row["ended_at"], row["result"]) for row in rows],
            [(rid1, "interrupted", None, None), (rid2, "interrupted", None, None)],
        )
        self.assertEqual([event["kind"] for event in self._events(rid1, old_run)], ["start"])
        self.assertEqual([event["kind"] for event in self._events(rid2, old_run)], ["start"])

        new_rows = self._requests(restarted_trace.run_id)
        self.assertEqual(len(new_rows), 1)
        self.assertEqual(new_rows[0]["request_id"], new_rid)
        self.assertEqual(new_rows[0]["session_id"], "sess-2")
        self.assertEqual(new_rows[0]["state"], "prefill")
        self.assertEqual(self._assembled(new_rid, "request", restarted_trace.run_id), new_body)

    def test_more_than_twelve_completions_are_preserved_in_the_trace(self):
        rids = []
        for i in range(15):
            rid = self._start(100.0 + i, body=b'{"same":true}', stream=False)
            rids.append(rid)
            fin = self.live.finish(
                rid, http_status=200, prompt_tokens=10 + i, completion_tokens=1,
                now=100.5 + i, metrics={"i": i},
            )
            self.assertEqual(fin["state"], "completed")

        snap = self.live.snapshot(now=200.0)
        self.assertEqual(len(snap["recent"]), 12)
        self.assertEqual([row["id"] for row in snap["recent"]], list(reversed(rids))[:12])

        rows = self._requests()
        self.assertEqual(len(rows), 15)
        self.assertEqual([row["request_id"] for row in rows], rids)
        self.assertTrue(all(row["state"] == "completed" for row in rows))
        self.assertTrue(all(row["result"] is not None for row in rows))
        self.assertEqual([row["result"]["prompt_tokens"] for row in rows], [10 + i for i in range(15)])
        finish_count = self._rows(
            "SELECT COUNT(*) FROM request_events WHERE run_id = ? AND kind = 'finish'",
            (self.trace.run_id,),
        )[0][0]
        self.assertEqual(finish_count, 15)


class EngineResponseMetricsTests(unittest.TestCase):
    def test_engine_metric_envelope_is_identical_in_header_and_sse_comment(self):
        envelope = {"timings": {
            "engine_request_id": 42, "prompt_tokens": 1000, "completion_tokens": 20,
            "cached_tokens": 900, "uncached_tokens": 100, "prefill_ms": 3000,
            "prefill_work_ms": 2000, "disk_restore_ms": 1000, "prefill_tok_s": 50,
            "decode_ms": 1000, "decode_tok_s": 20,
            "speculation_method": "mtp", "drafts_per_step_cap": 1,
            "drafted_tokens": 14, "accepted_draft_tokens": 6,
            "verify_steps": 14, "verified_positions": 28,
            "verify_ms": 700, "draft_ms": 150, "rollback_ms": 50,
            "draft_acceptance_by_position": [{"tested": 14, "accepted": 6}],
        }}
        payload = json.dumps(envelope)
        for wire in (payload, (": strata-metrics " + payload + "\r\n").encode()):
            with self.subTest(wire=wire):
                self.assertEqual(proxy._extract_usage_and_timings(wire), envelope["timings"])
        self.assertEqual(proxy._extract_usage_and_timings(b": heartbeat\n"), {})

    def test_explicit_missing_prefill_rate_stays_missing(self):
        for cached in (999, 1000):
            timings = {"prompt_tokens": 1000, "cached_tokens": cached,
                       "prefill_ms": 0.9, "prefill_tok_s": 0.0}
            self.assertNotIn("prefill_tok_s", proxy._extract_usage_and_timings({"timings": timings}))


class EnginePrefillMetricsTests(unittest.TestCase):
    """`_apply_engine_metrics` trusts only a rate the engine published for this phase."""

    def _active(self):
        return {
            "state": "prefill", "prompt_tokens": None, "prompt_tokens_est": 1000,
            "gen_tokens_est": 0, "prefill_tok_s": None, "decode_tok_s": None,
        }

    def test_big_restored_prefill_pos_does_not_invent_a_prefill_rate(self):
        active = self._active()
        proxy._apply_engine_metrics(
            active,
            {"busy": True, "phase": "prefill", "prefill_pos": 499000, "prefill_total": 500000},
        )
        self.assertIsNone(active["prefill_tok_s"])
        self.assertEqual(active["prefill_done_tokens"], 499000)
        self.assertEqual(active["prompt_tokens"], 500000)
        self.assertEqual(active["prompt_tokens_est"], 500000)
        self.assertEqual(active["state"], "prefill")

        restored_only = self._active()
        proxy._apply_engine_metrics(
            restored_only,
            {"busy": True, "phase": "prefill", "prefill_pos": 500000},
        )
        self.assertIsNone(restored_only["prefill_tok_s"])
        self.assertNotIn("prefill_done_tokens", restored_only)

    def test_phase_prefill_published_rate_is_accepted(self):
        active = self._active()
        proxy._apply_engine_metrics(
            active,
            {"busy": True, "phase": "prefill", "prefill_pos": 2500, "prefill_total": 5000,
             "prefill_tok_s": 512.34, "decode_pos": 999, "decode_tok_s": 31.4},
        )
        self.assertEqual(active["prefill_tok_s"], 512.3)
        self.assertEqual(active["prefill_done_tokens"], 2500)
        self.assertEqual(active["state"], "prefill")
        self.assertEqual(active["gen_tokens_est"], 0)
        self.assertIsNone(active["decode_tok_s"])

        for bad_rate in (0, -1.0, 1000001, "fast"):
            with self.subTest(prefill_tok_s=bad_rate):
                rejected = self._active()
                proxy._apply_engine_metrics(
                    rejected,
                    {"busy": True, "phase": "prefill", "prefill_pos": 2500,
                     "prefill_total": 5000, "prefill_tok_s": bad_rate},
                )
                self.assertIsNone(rejected["prefill_tok_s"])

        idle = self._active()
        proxy._apply_engine_metrics(
            idle,
            {"busy": False, "phase": "prefill", "prefill_pos": 2500,
             "prefill_total": 5000, "prefill_tok_s": 512.34},
        )
        self.assertIsNone(idle["prefill_tok_s"])


if __name__ == "__main__":
    unittest.main()
