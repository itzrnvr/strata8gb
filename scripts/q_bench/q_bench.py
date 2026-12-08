#!/usr/bin/env python3
"""q_bench.py: the decode speed of the Qwen4 server on seven kinds of work.

The server is strata8gb in serve mode (`strata8gb --qwen4 <model> --serve --port P`). The bench sends its
fixed prompts (prompts.json, next to this file) to POST /v1/chat/completions, not streamed, at one
temperature with sampling on, once per setting of the speculative drafter (an "arm"), and collects what
the server reports of every request.

    python q_bench.py --port 8093 --arms 1,2,7 --out r1.json
    python q_bench.py --selftest      # the whole bench against a fake engine in a thread; nothing on the GPU

An arm is a number of drafts a step (1 to 7), sent as the request field "spec": {"drafts": N}. The arm 0
sends no spec field, so the server runs its own setting. The arm off sends "mtp": false: no drafter.

Every request carries temperature, top_p and top_k, the reasoning effort of its prompt, max_tokens and a
seed that is fixed per prompt, so two runs send the same bytes. Standard library only; run on Python 3.9, 3.13 and 3.14.
"""

import argparse
import contextlib
import hashlib
import http.client
import io
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import sys
import tempfile
import threading
import time
import zlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0"
MODEL_ID = "qwen4-35b-a3b"          # the name the engine gives its model (src/qwen4_serve.rs, MODEL_ID)
KINDS = ["prose", "thinking", "chat", "code", "json", "tool_call", "agent_edit"]
EFFORTS = ("off", "low", "high", "xhigh")   # the engine's own effort words (docs/qwen4-api-format.md)
ROLES = ("system", "developer", "user", "assistant", "tool")
TOP_P = 0.95
TOP_K = 20
MAX_DRAFTS = 7
CHAT_PATH = "/v1/chat/completions"
STATUS_PATH = "/v1/kv/status"       # the engine's status, on the engine and through the Studio proxy
EST_TOK_S = 50                      # only for the time estimate that a plan prints
EST_TOK_S_SLOW = 20                 # the second figure of that estimate: the slow case, a wide check pass
WAIT_AT_LEAST = 15.0                # seconds at least to wait for an engine that may still be generating


class BenchError(Exception):
    """Something that stops the bench before a request is measured."""


# A whole chat completion as the engine writes it. The selftest reads this one, so the field names are the
# engine's own. It is put together from the two unit tests of src/qwen4_api.rs (master): the completion of the
# test of `openai_completion` (with "timings") and the usage object of the test of `add_usage_timings`, which is
# the object the server sends (qwen4_serve.rs adds those four fields). One number differs from that second test:
# prefill_tokens_per_second is 14 here (7 tokens over 0.5 s, as the server computes it), 4 in the test.
ENGINE_FIXTURE = (
    r'{"id":"chatcmpl-qwen4-1","object":"chat.completion","created":7,"model":"qwen4-35b-a3b","choices":[{"index":0,'
    r'"message":{"role":"assistant","content":null,"reasoning_content":"I think","reasoning":"I think","tool_calls":'
    r'[{"id":"call_1","type":"function","function":{"name":"ping","arguments":"{\"n\":1}"}}]},"logprobs":null,'
    r'"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":11,"total_tokens":18,'
    r'"prompt_tokens_details":{"cached_tokens":0,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7},'
    r'"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7,"cached_tokens":0,'
    r'"completion_tokens_details":{"reasoning_tokens":4},"prefill_seconds":0.5,"decode_seconds":1.25,'
    r'"decode_tokens_per_second":8.75,"prefill_tokens_per_second":14},"system_fingerprint":"fp_strata8gb_qwen4",'
    r'"timings":{"prefill_ms":500,"decode_ms":1250,"dflash2_drafted":0,"dflash2_accepted":0}}'
)


def say(text):
    print(text, flush=True)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# -----------------------------------------------------------------------------------------------------------------
# The prompts
# -----------------------------------------------------------------------------------------------------------------

def default_prompts_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")


def prompt_seed(pid):
    """The seed of a prompt when its file gives none: a fixed integer from its id."""
    return 1 + zlib.crc32(pid.encode("utf-8")) % 1000000000


def _finite(v):
    """False for a float that is NaN or infinity. Python's reader of JSON takes the words `NaN` and `Infinity` it
    finds in an answer as such floats, and every count or time they touch would then raise or spoil the table."""
    return not isinstance(v, float) or math.isfinite(v)


def seed_of(value, pid):
    """The seed a request sends: a whole number, as the engine reads the field (`as_i64`)."""
    if value is None:
        return prompt_seed(pid)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not _finite(value) or value != int(value):
        raise BenchError("prompt {}: seed must be a whole number, not {!r}".format(pid, value))
    return int(value)


def load_prompts(path):
    """The prompts of a prompts.json file, checked. Returns (prompts, sha256 of the file).

    A prompt: {id, kind, note, efforts, max_tokens, tools, tool_choice, messages, seed, words}.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
    except (OSError, ValueError) as e:
        raise BenchError("cannot read the prompts file {}: {}".format(path, e))
    try:
        doc = json.loads(raw)
    except ValueError as e:
        raise BenchError("{} is not JSON: {}".format(path, e))
    items = doc.get("prompts") if isinstance(doc, dict) else None
    if not isinstance(items, list) or not items:
        raise BenchError('{}: expected an object with a non-empty list under "prompts"'.format(path))
    prompts, seen = [], set()
    for n, p in enumerate(items):
        pid = p.get("id") if isinstance(p, dict) else None
        where = "{}: prompt {} ({})".format(os.path.basename(path), n, pid)
        if not isinstance(pid, str) or not re.match(r"^[a-z0-9_]{1,40}$", pid or ""):
            raise BenchError(where + ": id must be made of lower case letters, digits and _")
        if pid in seen:
            raise BenchError("{}: the id {} is used twice".format(path, pid))
        seen.add(pid)
        if p.get("kind") not in KINDS:
            raise BenchError("{}: kind {} is not one of {}".format(where, p.get("kind"), ", ".join(KINDS)))
        effort = p.get("reasoning_effort", "off")
        efforts = [effort] if isinstance(effort, str) else effort
        if not isinstance(efforts, list) or not efforts or any(e not in EFFORTS for e in efforts):
            raise BenchError("{}: reasoning_effort must be {} or a list of them".format(where, ", ".join(EFFORTS)))
        max_tokens = p.get("max_tokens", 256)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise BenchError("{}: max_tokens must be a whole number of at least 1".format(where))
        tools = p.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise BenchError("{}: tools must be null or an array".format(where))
        messages = p.get("messages")
        if not isinstance(messages, list) or not messages:
            raise BenchError("{}: messages must be a non-empty array".format(where))
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                raise BenchError("{}: every message needs a role among {}".format(where, ", ".join(ROLES)))
        if not json.dumps([messages, tools], ensure_ascii=False).isascii():
            raise BenchError("{}: the prompt holds a character that is not ASCII".format(where))
        words = p.get("words")
        if isinstance(words, bool) or not isinstance(words, int) or words < 0:
            words = sum(len(str(m.get("content") or "").split()) for m in messages)
        prompts.append({
            "id": pid, "kind": p["kind"], "note": p.get("note") or "", "efforts": list(efforts),
            "max_tokens": max_tokens, "tools": tools, "tool_choice": p.get("tool_choice"),
            "messages": messages, "seed": seed_of(p.get("seed"), pid), "words": words,
        })
    return prompts, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_kinds(text, prompts):
    """The kinds to measure, in the order in which the prompts file has them."""
    have = []
    for p in prompts:
        if p["kind"] not in have:
            have.append(p["kind"])
    text = (text or "").strip().lower().replace(" ", "")
    if text in ("", "all"):
        return have
    wanted = []
    for name in text.split(","):
        if not name:
            continue
        if name not in KINDS:
            raise BenchError("--kinds: {} is not one of {}".format(name, ", ".join(KINDS)))
        if name not in have:
            raise BenchError("--kinds: the prompts file has no prompt of the kind {}".format(name))
        if name not in wanted:
            wanted.append(name)
    if not wanted:
        raise BenchError("--kinds: give at least one kind, or all")
    return [k for k in have if k in wanted]


def units_of(prompts, kinds, limit):
    """What one pass sends: a prompt with two efforts gives two requests. Returns [{rid, pid, kind, effort, ...}]."""
    units, per_kind = [], {}
    for p in prompts:
        if p["kind"] not in kinds:
            continue
        if limit and per_kind.get(p["kind"], 0) >= limit:
            continue
        per_kind[p["kind"]] = per_kind.get(p["kind"], 0) + 1
        for effort in p["efforts"]:
            unit = dict(p)
            unit["pid"] = p["id"]
            unit["effort"] = effort
            unit["rid"] = p["id"] if len(p["efforts"]) == 1 else "{}/{}".format(p["id"], effort)
            units.append(unit)
    return units


# -----------------------------------------------------------------------------------------------------------------
# Arms, bodies, the plan
# -----------------------------------------------------------------------------------------------------------------

def parse_arms(text):
    """'0,1,2,7,off' -> [{arm, drafts, mtp}, ...] in the order given; a repeated arm counts once."""
    arms = []
    for word in (text or "").split(","):
        w = word.strip().lower()
        if not w:
            continue
        if w == "off":
            arm = {"arm": "off", "drafts": None, "mtp": False}
        elif w.isdigit():
            n = int(w)
            if n > MAX_DRAFTS:
                raise BenchError("--arms: {} is not a number of drafts; use 0 to {}, or off".format(w, MAX_DRAFTS))
            arm = {"arm": str(n), "drafts": n if n else None, "mtp": None}
        else:
            raise BenchError("--arms: cannot read {}; use the numbers 0 to {}, separated by commas, or off".format(w, MAX_DRAFTS))
        if all(a["arm"] != arm["arm"] for a in arms):
            arms.append(arm)
    if not arms:
        raise BenchError("--arms: give at least one arm, for example 0,1,2,7")
    return arms


def arm_label(arm):
    if arm["drafts"] is not None:
        return "spec.drafts {} a step".format(arm["drafts"])
    if arm["mtp"] is False:
        return "no drafter (mtp false)"
    return "no spec field, the server's own setting"


def max_tokens_of(unit, cap):
    return min(unit["max_tokens"], cap) if cap else unit["max_tokens"]


def build_body(unit, arm, temp, max_tokens, presence=None):
    """The body of one chat request, exactly as it is sent."""
    body = {"model": MODEL_ID, "messages": unit["messages"]}
    if unit["tools"]:
        body["tools"] = unit["tools"]
        if unit.get("tool_choice") is not None:
            body["tool_choice"] = unit["tool_choice"]
    body["reasoning_effort"] = unit["effort"]
    body["temperature"] = temp
    body["top_p"] = TOP_P
    body["top_k"] = TOP_K
    body["max_tokens"] = max_tokens
    body["seed"] = unit["seed"]
    body["stream"] = False
    if presence is not None:
        body["presence_penalty"] = presence
    if arm["mtp"] is False:
        body["mtp"] = False
    if arm["drafts"] is not None:
        body["spec"] = {"drafts": arm["drafts"]}
    return body


def make_plan(units, arms, repeat, order):
    """[(repeat index, unit, arm)] in the order the requests are sent."""
    plan = []
    for r in range(repeat):
        # every second repeat runs the arms in reverse: with the card's clock dropping under heat, each arm
        # then gets a first and a last place
        arms_now = list(arms) if (r % 2 == 0 or order == "arm") else list(reversed(arms))
        if order == "prompt":
            for unit in units:
                for arm in arms_now:
                    plan.append((r, unit, arm))
        else:
            for arm in arms_now:
                for unit in units:
                    plan.append((r, unit, arm))
    return plan


def dump_bodies(args, units, arms):
    """--dump-body: the exact body of one request, once per arm; nothing is sent."""
    names = {u["rid"] for u in units} | {u["pid"] for u in units}
    if args.dump_body not in names:
        raise BenchError("--dump-body: no request is named {} among: {}".format(
            args.dump_body, ", ".join(sorted(u["rid"] for u in units))))
    for unit in units:
        if args.dump_body not in (unit["rid"], unit["pid"]):
            continue
        for arm in arms:
            body = build_body(unit, arm, args.temp, max_tokens_of(unit, args.max_tokens_cap), args.presence)
            say(json.dumps(body, ensure_ascii=False))
    return 0


# -----------------------------------------------------------------------------------------------------------------
# HTTP
# -----------------------------------------------------------------------------------------------------------------

class Server:
    """The engine over HTTP. A new connection for every call: the engine answers with `Connection: close`."""

    def __init__(self, host, port, timeout):
        self.host, self.port, self.timeout = host, port, timeout
        self.label = "{}:{}".format(host, port)

    def call(self, method, path, body=None, timeout=None):
        """(status, body bytes, seconds). Raises OSError or http.client.HTTPException when there is no answer."""
        data, headers = None, {"Accept": "application/json"}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
        t0 = time.perf_counter()
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, raw, time.perf_counter() - t0
        finally:
            conn.close()

    def status(self):
        """The engine's status (GET /v1/kv/status) as a dictionary."""
        try:
            code, raw, _ = self.call("GET", STATUS_PATH, timeout=15)
        except (OSError, http.client.HTTPException) as e:
            raise BenchError("no answer from the server at {} (GET {}): {}".format(self.label, STATUS_PATH, describe_error(e, 15)))
        if code != 200:
            raise BenchError("the server at {} answered GET {} with HTTP {}".format(self.label, STATUS_PATH, code))
        try:
            doc = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            raise BenchError("the server at {} did not answer JSON to GET {}".format(self.label, STATUS_PATH))
        if not isinstance(doc, dict):
            raise BenchError("the server at {} answered GET {} with something that is not an object".format(self.label, STATUS_PATH))
        return doc


def describe_error(e, timeout):
    """A failed call in words."""
    if isinstance(e, (TimeoutError, socket.timeout)):
        return "timed out: no answer for {} s".format(timeout)
    if isinstance(e, ConnectionRefusedError):
        return "connection refused: nothing listens there, or the engine is down"
    if isinstance(e, (ConnectionResetError, http.client.RemoteDisconnected)):
        return "the connection was closed before an answer arrived ({})".format(type(e).__name__)
    return "{}: {}".format(type(e).__name__, str(e).strip() or "no detail")


def error_message(status, raw):
    """The message of an error body in the engine's shape: {"error": {"message": ..., "type": ...}}."""
    text = raw.decode("utf-8", "replace")
    try:
        doc = json.loads(text)
    except ValueError:
        return text.strip()[:300] or "(an empty body)"
    if isinstance(doc, dict):
        err = doc.get("error")
        if isinstance(err, dict) and err.get("message") is not None:
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        if doc.get("message") is not None:
            return str(doc["message"])
    return json.dumps(doc)[:300]


_SPEC_WORD = re.compile(r"\bspec\b", re.I)


def about_spec(status, raw):
    """Whether an error answer is about the spec field: a 400 whose message names `spec` as a word, as the engine's
    refusals of the field do (`spec.drafts 8: above the 7 this process drafts a step`, `'spec' must be an object`),
    and not only as the start of another word (inspect, speculative). A 400 about something else, such as
    `messages.2: reasoning_content is missing`, does not name it."""
    return status == 400 and bool(_SPEC_WORD.search(error_message(status, raw)))


def send_request(server, body, timeout):
    """Send one chat request: (status, doc, raw, seconds, error). `doc` is None when the body is not JSON."""
    try:
        status, raw, secs = server.call("POST", CHAT_PATH, body, timeout)
    except (OSError, http.client.HTTPException) as e:
        return None, None, b"", 0.0, describe_error(e, timeout)
    try:
        doc = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        doc = None
    return status, doc, raw, secs, None


def wait_idle(server, timeout, tell):
    """After a failed request the engine may still be generating (it notices a gone client only at the end):
    wait until it says that it is idle. Returns True when it is."""
    deadline, delay = time.monotonic() + timeout, 0.5
    tell("   the engine may still be busy with the request that failed: waiting until it is idle (up to {} s)".format(int(timeout)))
    while True:
        try:
            if not server.status().get("busy"):
                return True
        except BenchError:
            return False
        if time.monotonic() >= deadline:
            tell("   the engine still says it is busy after {} s: the next request goes in anyway".format(int(timeout)))
            return False
        time.sleep(delay)
        delay = min(delay * 2, 5.0)


def status_of(server, wait, tell):
    """The engine's status. With `wait` seconds: an engine that is still loading does not listen yet, so
    a refused connection is retried until it does."""
    deadline, told = time.monotonic() + wait, [False]
    while True:
        try:
            return server.status()
        except BenchError:
            if time.monotonic() >= deadline:
                raise
            if not told[0]:
                told[0] = True
                tell("the engine does not answer yet (it may still be loading): waiting up to {} s for it".format(int(wait)))
            time.sleep(min(2.0, max(0.05, deadline - time.monotonic())))


def server_line(server, row):
    """The engine's own line about the request that just answered, from its status: None when it is not this one."""
    try:
        line = server.status().get("last_request")
    except BenchError:
        return None
    p, c = row.get("prompt_tokens"), row.get("completion_tokens")
    if not isinstance(line, str) or p is None or c is None:
        return None
    if "prompt {} tok".format(p) not in line or "; {} tok in".format(c) not in line:
        return None
    return line


# -----------------------------------------------------------------------------------------------------------------
# What a request measured
# -----------------------------------------------------------------------------------------------------------------

def _num(v):
    """A number out of JSON: None, or a finite number. A string that holds a number counts; NaN and infinity
    (`NaN`, `Infinity` in the answer) read as nothing, so that the request is reported as failed."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return v if _finite(v) else None
    if isinstance(v, str):
        try:
            n = float(v)
        except ValueError:
            return None
        return n if _finite(n) else None
    return None


def _count(v):
    """A count out of JSON: a whole number of 0 or more, or None."""
    n = _num(v)
    if n is None or n != int(n) or int(n) < 0:
        return None
    return int(n)


def _first(*values):
    for v in values:
        n = _num(v)
        if n is not None:
            return n
    return None


def read_answer(doc):
    """The numbers of one chat completion, from the fields the engine writes (src/qwen4_serve.rs):
    usage.prompt_tokens, usage.completion_tokens, usage.completion_tokens_details.reasoning_tokens,
    timings.prefill_ms, timings.decode_ms, timings.dflash2_drafted (the drafts the steps tested) and
    timings.dflash2_accepted. The seconds of usage stand in when timings is missing."""
    choices = doc.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    timings = doc.get("timings") if isinstance(doc.get("timings"), dict) else {}
    content, reasoning, calls = message.get("content"), message.get("reasoning_content"), message.get("tool_calls")
    return {
        "resp_id": doc.get("id"),
        "finish_reason": first.get("finish_reason"),
        "prompt_tokens": _count(usage.get("prompt_tokens")),
        "completion_tokens": _count(usage.get("completion_tokens")),
        "reasoning_tokens": _count(details.get("reasoning_tokens")),
        "prefill_ms": _first(timings.get("prefill_ms"), _times(_num(usage.get("prefill_seconds")), 1000.0)),
        "decode_ms": _first(timings.get("decode_ms"), _times(_num(usage.get("decode_seconds")), 1000.0)),
        "drafted": _count(timings.get("dflash2_drafted")),
        "accepted": _count(timings.get("dflash2_accepted")),
        "server_tok_s": _num(usage.get("decode_tokens_per_second")),
        "content_chars": len(content) if isinstance(content, str) else 0,
        "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else 0,
        "tool_calls": len(calls) if isinstance(calls, list) else 0,
    }


def _times(v, factor):
    """v times factor, or None when v is None or the product is not a finite number."""
    if v is None:
        return None
    w = v * factor
    return w if _finite(w) else None


def compute(row):
    """The numbers the bench reports, from what the server sent (None where they cannot be had)."""
    c, p = row.get("completion_tokens"), row.get("prompt_tokens")
    dms, pms = row.get("decode_ms"), row.get("prefill_ms")
    drafted, accepted = row.get("drafted"), row.get("accepted")
    row["tok_s"] = c / (dms / 1000.0) if (c and dms and dms > 0) else None
    row["prefill_tok_s"] = p / (pms / 1000.0) if (p and pms and pms > 0) else None
    whole = (pms + dms) if (pms is not None and dms is not None) else None
    row["req_tok_s"] = c / (whole / 1000.0) if (c and whole and whole > 0) else None
    row["acceptance"] = accepted / drafted if (drafted and accepted is not None) else None
    # tokens kept a pass: the certain token of a pass plus the drafts it accepted. A pass is a completion
    # token minus an accepted one, so the quotient is the tokens a pass commits.
    row["kept_per_pass"] = c / (c - accepted) if (drafted and accepted is not None and c and c - accepted > 0) else None


def new_row(seq, unit, arm, repeat, max_tokens, sent_spec):
    return {
        "i": seq, "rid": unit["rid"], "pid": unit["pid"], "kind": unit["kind"], "effort": unit["effort"],
        "arm": arm["arm"], "drafts": arm["drafts"], "mtp": arm["mtp"], "repeat": repeat,
        "max_tokens": max_tokens, "seed": unit["seed"], "sent_spec": sent_spec,
        "spec_ok": True, "first_status": None, "first_error": None, "status": None, "error": None,
        "started": now_iso(), "wall_ms": None, "resp_id": None, "finish_reason": None,
        "prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None,
        "prefill_ms": None, "decode_ms": None, "drafted": None, "accepted": None,
        "tok_s": None, "kept_per_pass": None, "acceptance": None, "prefill_tok_s": None, "req_tok_s": None,
        "server_tok_s": None, "content_chars": None, "reasoning_chars": None, "tool_calls": None,
        "server_line": None,
    }


def measure(server, args, unit, arm, repeat, seq, tell):
    """One request of the plan, measured. On a 400 whose message is about the spec field, to a request that carries
    it, the same request goes out again without it, and the row says so (spec_ok false). A 400 about anything else
    is a failed request like any other: nothing is sent again."""
    max_tokens = max_tokens_of(unit, args.max_tokens_cap)
    body = build_body(unit, arm, args.temp, max_tokens, args.presence)
    row = new_row(seq, unit, arm, repeat, max_tokens, body.get("spec"))
    status, doc, raw, secs, err = send_request(server, body, args.timeout)
    row["first_status"] = status
    if err is None and "spec" in body and about_spec(status, raw):
        row["spec_ok"] = False
        row["first_error"] = "HTTP 400: {}".format(error_message(status, raw))
        tell("   arm {}: the server refused the spec field ({}); the same request again without it".format(arm["arm"], row["first_error"]))
        del body["spec"]
        status, doc, raw, secs, err = send_request(server, body, args.timeout)
    row["status"] = status
    row["wall_ms"] = round(secs * 1000.0, 3)
    if err is not None:
        row["error"] = err
    elif status != 200:
        row["error"] = "HTTP {}: {}".format(status, error_message(status, raw))
    elif not isinstance(doc, dict):
        row["error"] = "the answer is not a JSON object"
    else:
        row.update(read_answer(doc))
        if row["prompt_tokens"] is None or row["completion_tokens"] is None:
            row["error"] = "the answer has no usage.prompt_tokens or usage.completion_tokens"
        elif row["prefill_ms"] is None or row["decode_ms"] is None:
            row["error"] = "the answer has no timings.prefill_ms or timings.decode_ms"
        elif row["completion_tokens"] == 0:
            row["error"] = "the model produced no token (the answer was empty)"
    compute(row)
    if row["error"] is None:
        row["server_line"] = server_line(server, row)
    elif status is None or status >= 500:
        # a call that failed, or a 5xx: the engine may still be working on that request
        wait_idle(server, max(args.timeout, WAIT_AT_LEAST), tell)
    return row


def warm_request(server, args, unit, arm, tokens, tell):
    """One short request that is not counted: `tokens` at most, on `unit`, in `arm`."""
    tokens = min(tokens, unit["max_tokens"])
    body = build_body(unit, arm, args.temp, tokens, args.presence)
    t0 = time.perf_counter()
    status, doc, raw, secs, err = send_request(server, body, args.timeout)
    if err is None and "spec" in body and about_spec(status, raw):
        del body["spec"]
        status, doc, raw, secs, err = send_request(server, body, args.timeout)
    if err is not None:
        tell("   warm-up for {}: no answer ({})".format(unit["rid"], err))
        wait_idle(server, max(args.timeout, WAIT_AT_LEAST), tell)
    elif status != 200:
        tell("   warm-up for {}: HTTP {}: {}".format(unit["rid"], status, error_message(status, raw)))
        if status >= 500:
            # as after a measured request with a 5xx: the engine may still be working on this one
            wait_idle(server, max(args.timeout, WAIT_AT_LEAST), tell)
    else:
        tell("   warm-up for {}: {} tokens, {:.2f} s (not counted)".format(unit["rid"], tokens, time.perf_counter() - t0))


def warm_up(server, args, units, arms, tell):
    """The one request before the first measured one: the first request after an engine start pays for what
    is brought up on demand, and it should not be the first number of the table."""
    warm_request(server, args, units[0], arms[0], args.warmup, tell)


# -----------------------------------------------------------------------------------------------------------------
# The spec field: does the server read it, and how far does it go?
# -----------------------------------------------------------------------------------------------------------------

def probe_spec(server, args, arms):
    """What the server does with the spec field, learned from requests of one token (None where not known).

    The branch that has the field (issue 120, `spec_drafts` in src/qwen4_api.rs) refuses a value it cannot
    take before the model runs: 0 is never valid, and 8 is above anything a process drafts a step. That
    second refusal names the limit the engine was started with. An older engine ignores a field it does not
    know, so it answers 200 to the first probe.
    """
    info = {"checked": False, "known": None, "process_drafts_max": None, "note": "", "message": ""}
    if not any(a["drafts"] is not None for a in arms):
        info["note"] = "no arm sends the spec field: nothing to check"
        return info
    info["checked"] = True
    base = {"model": MODEL_ID, "messages": [{"role": "user", "content": "ping"}], "reasoning_effort": "off",
            "temperature": args.temp, "top_p": TOP_P, "top_k": TOP_K, "max_tokens": 1, "seed": 1, "stream": False}
    status, doc, raw, secs, err = send_request(server, dict(base, spec={"drafts": 0}), args.timeout)
    if err is not None:
        info["note"] = "the probe request failed, so the spec field is not checked: {}".format(err)
        return info
    if status == 200:
        info["known"] = False
        info["note"] = "the server accepted spec.drafts 0, which is never a valid value: it does not read the spec field"
        return info
    if not about_spec(status, raw):
        info["note"] = "the probe for spec.drafts 0 got HTTP {}: the spec field is not checked".format(status)
        return info
    info["known"] = True
    status, doc, raw, secs, err = send_request(server, dict(base, spec={"drafts": MAX_DRAFTS + 1}), args.timeout)
    if err is not None or status != 400:
        info["note"] = "the probe for spec.drafts {} gave {}: the limit of this engine is not known".format(
            MAX_DRAFTS + 1, err or "HTTP {}".format(status))
        return info
    message = error_message(status, raw)
    info["message"] = message
    found = re.search(r"above the (\d+) this process", message)
    if found:
        info["process_drafts_max"] = int(found.group(1))
    elif "MTP is off" in message:
        info["process_drafts_max"] = 0
    else:
        info["note"] = "the refusal names no limit: {}".format(message)
    return info


def spec_problem(info, arms):
    """Why the arms with a spec field cannot run as asked on this server, in words; None when they can."""
    spec_arms = [a for a in arms if a["drafts"] is not None]
    if not spec_arms:
        return None
    named = ", ".join(a["arm"] for a in spec_arms)
    if info["known"] is False:
        return ("the server does not read the spec field, so arm(s) {} would all run the server's own setting. "
                "Start an engine of the branch that has the field (issue 120), or pass --force to measure the "
                "server's own setting under every arm name".format(named))
    limit = info["process_drafts_max"]
    if limit is None:
        return None
    too_high = [a for a in spec_arms if a["drafts"] > limit]
    if not too_high:
        return None
    high = ", ".join(a["arm"] for a in too_high)
    if limit == 0:
        return ("MTP is off on this server, so every arm with a spec field is refused: arm(s) {}. Start the engine "
                "with --mtp, or pass --force to let them fall back to the server's own setting".format(high))
    want = max(a["drafts"] for a in spec_arms)
    return ("this engine drafts at most {} a step, so arm(s) {} would be refused. Start it with --mtp-drafts {} "
            "(or QWEN4_MTP_DRAFTS={}) to measure them, or pass --force to let them fall back to the server's own "
            "setting (they are then recorded with spec_ok false and left out of the arm's means)".format(limit, high, want, want))


def describe_spec(info):
    if not info["checked"]:
        return info["note"]
    if info["known"] is False:
        return "NOT READ by this server: " + info["note"]
    text = "the server reads it"
    limit = info["process_drafts_max"]
    if limit == 0:
        text += "; MTP is off for a request on this engine"
    elif limit is not None:
        text += "; the engine was started with at most {} draft(s) a step, so the arm 0 is {} a step here".format(limit, limit)
    if info["note"]:
        text += "; " + info["note"]
    return text


# -----------------------------------------------------------------------------------------------------------------
# Means and the table
# -----------------------------------------------------------------------------------------------------------------

def usable(row):
    """A request that ran as asked and has a speed."""
    return not row["error"] and row["spec_ok"] and row.get("tok_s") is not None


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def group(rows):
    """The means of some rows, with their counts."""
    ok = [r for r in rows if usable(r)]
    with_drafts = [r for r in ok if r.get("drafted")]
    drafted = sum(r["drafted"] for r in with_drafts)
    accepted = sum(r["accepted"] for r in with_drafts if r.get("accepted") is not None)
    return {
        "requests": len(rows),
        "n": len(ok),
        "fell_back": sum(1 for r in rows if not r["error"] and not r["spec_ok"]),
        "errors": sum(1 for r in rows if r["error"]),
        "completion_tokens": mean([r["completion_tokens"] for r in ok]),
        "decode_ms": mean([r["decode_ms"] for r in ok]),
        "prompt_tokens": mean([r["prompt_tokens"] for r in ok]),
        "prefill_ms": mean([r["prefill_ms"] for r in ok]),
        "tok_s": mean([r["tok_s"] for r in ok]),
        "kept_per_pass": mean([r["kept_per_pass"] for r in ok]),
        "acceptance": (accepted / drafted) if drafted else None,
        "prefill_tok_s": mean([r["prefill_tok_s"] for r in ok]),
        "req_tok_s": mean([r["req_tok_s"] for r in ok]),
    }


METRICS = ("tok_s", "kept_per_pass", "acceptance", "prefill_tok_s", "req_tok_s")


def summarize(rows, units, arms):
    """The table's numbers: one group per kind and arm (a kind with two efforts also gets one per effort),
    then one line per arm: the mean of its kind means, a kind with two efforts counted once."""
    kinds, efforts_of = [], {}
    for u in units:
        if u["kind"] not in kinds:
            kinds.append(u["kind"])
        efforts_of.setdefault(u["kind"], [])
        if u["effort"] not in efforts_of[u["kind"]]:
            efforts_of[u["kind"]].append(u["effort"])
    by_kind = []
    for kind in kinds:
        efforts = efforts_of[kind]
        scopes = [(None, "all")] + ([(e, e) for e in efforts] if len(efforts) > 1 else [])
        for effort, _ in scopes:
            for arm in arms:
                sel = [r for r in rows if r["kind"] == kind and r["arm"] == arm["arm"]
                       and (effort is None or r["effort"] == effort)]
                if not sel:
                    continue
                g = group(sel)
                g.update({"kind": kind, "effort": effort, "arm": arm["arm"]})
                by_kind.append(g)
    by_arm = []
    for arm in arms:
        tops = [g for g in by_kind if g["effort"] is None and g["arm"] == arm["arm"] and g["n"]]
        g = group([r for r in rows if r["arm"] == arm["arm"]])
        g.update({"arm": arm["arm"], "drafts": arm["drafts"], "label": arm_label(arm), "kinds": len(tops)})
        for key in METRICS:
            g[key] = mean([t[key] for t in tops])
        by_arm.append(g)
    return by_kind, by_arm


def group_label(g):
    if g["effort"] is None:
        return g["kind"]
    return "{} (thinking {})".format(g["kind"], g["effort"])


def f(value, decimals):
    """A number for a column: as many decimals as asked, or a dash."""
    return "-" if value is None else "{:.{}f}".format(value, decimals)


LABEL_W = 26                       # the widest label is "tool_call (thinking high)"
TABLE_HEAD = "{:<26} {:>4} {:>4} {:>4} {:>5}  {:>8}  {:>9}  {:>7}  {:>12}  {:>10}"


def table_row(label, arm, g):
    return TABLE_HEAD.format(label[:LABEL_W], arm, g["n"], g["fell_back"], g["errors"], f(g["tok_s"], 2),
                             f(g["kept_per_pass"], 3), f(g["acceptance"], 3), f(g["prefill_tok_s"], 1), f(g["req_tok_s"], 2))


ARM_LINE = ("arm {:<3} {:>2} kinds {:>3} requests {:>4} fell back {:>4} err  |  tok/s {:>7}  kept/pass {:>6}  "
            "accept {:>6}  prefill tok/s {:>8}  req tok/s {:>7}")


def table_text(by_kind, by_arm):
    """The table as it is printed and as it is kept in the JSON file."""
    lines = ["== by kind and arm: means over the requests that ran as asked (a request that fell back is counted, not averaged)",
             TABLE_HEAD.format("kind", "arm", "n", "fell", "err", "tok/s", "kept/pass", "accept", "prefill tok/s", "req tok/s")]
    for g in by_kind:
        lines.append(table_row(group_label(g), g["arm"], g))
    lines.append("-- per arm: the mean of the kind means above, a kind with two efforts counted once")
    for a in by_arm:
        lines.append(ARM_LINE.format(a["arm"], a["kinds"], a["requests"], a["fell_back"], a["errors"], f(a["tok_s"], 2),
                                     f(a["kept_per_pass"], 3), f(a["acceptance"], 3), f(a["prefill_tok_s"], 1), f(a["req_tok_s"], 2)))
    return "\n".join(lines)


_ROW_COLS = ("{:>4}", "{:>5}", "{:>9}", "{:>7}", "{:>6}", "{:>6}", "{:>11}", "{:>9}", "{:>5}", "{:>9}", "{:<7}")
ROW_HEAD = "{:>4}  {:<22}  {:>4}  {:<4}  " + "  ".join(_ROW_COLS) + "  {}"
ROW_HEAD_TEXT = ROW_HEAD.format("#", "request", "arm", "eff", "max", "ctok", "decode_ms", "tok/s", "kept", "accept",
                                "acc/drafted", "prefill_ms", "ptok", "pre tok/s", "finish", "note")
ROW_LINE = re.compile(r"^\s*\d+\s{2}\S")


def row_text(n, row):
    """One line per request."""
    if row["error"]:
        values = [row["max_tokens"]] + ["-"] * 10
        note = ("HTTP {}, then ".format(row["first_status"]) if not row["spec_ok"] else "") + row["error"]
    else:
        drafted, accepted = row["drafted"], row["accepted"]
        pair = "-" if drafted is None else "{}/{}".format("-" if accepted is None else accepted, drafted)
        values = [row["max_tokens"], row["completion_tokens"], f(row["decode_ms"], 1), f(row["tok_s"], 2),
                  f(row["kept_per_pass"], 3), f(row["acceptance"], 3), pair, f(row["prefill_ms"], 1),
                  row["prompt_tokens"], f(row["prefill_tok_s"], 1), str(row["finish_reason"] or "-")]
        notes = []
        if row["reasoning_tokens"]:
            notes.append("reasoning {} of {} tokens".format(row["reasoning_tokens"], row["completion_tokens"]))
        if row["tool_calls"]:
            notes.append("{} tool call{}".format(row["tool_calls"], "" if row["tool_calls"] == 1 else "s"))
        if not row["spec_ok"]:
            notes.append("fell back: the spec field was refused, this ran without it")
        note = "; ".join(notes)
    return ROW_HEAD.format(n, row["rid"][:22], row["arm"], row["effort"], *values, note).rstrip()


# -----------------------------------------------------------------------------------------------------------------
# The run
# -----------------------------------------------------------------------------------------------------------------

def write_json(path, doc):
    """Write a result file through a temporary one, so that a run that is stopped keeps what it measured."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(doc, handle, indent=1, ensure_ascii=True)
        handle.write("\n")
    os.replace(tmp, path)


def save(doc, path, tell, warned):
    """write_json that does not end the run when the file cannot be written just then."""
    try:
        write_json(path, doc)
    except OSError as e:
        if not warned[0]:
            warned[0] = True
            tell("   cannot write {} ({}): the results stay in memory and are written again at the end".format(path, e))


def print_plan(args, arms, units, plan, prompts_path, sha):
    cap = args.max_tokens_cap
    most = sum(max_tokens_of(u, cap) for _, u, _ in plan)
    words = sum(u["words"] for _, u, _ in plan)
    order = []
    for u in units:
        if all(u["kind"] != k for k, _ in order):
            order.append((u["kind"], 0))
    for u in units:
        order = [(k, n + (1 if k == u["kind"] else 0)) for k, n in order]
    presence = "  presence_penalty {}".format(args.presence) if args.presence is not None else ""
    say("q_bench {}: server {}:{}  arms {}  temperature {} (top_p {}, top_k {}){}".format(
        VERSION, args.host, args.port, ",".join(a["arm"] for a in arms), args.temp, TOP_P, TOP_K, presence))
    say("arms: " + " | ".join("{} = {}".format(a["arm"], arm_label(a)) for a in arms))
    say("prompts: {} (sha256 {}); a pass has {} requests: {}".format(
        prompts_path, sha[:12], len(units), ", ".join("{} {}".format(n, k) for k, n in order)))
    say("plan: {} requests, at most {} completion tokens over about {} prompt words. At {} tok/s the decode alone "
        "is about {} s; at {} tok/s, the slow case, about {} s.".format(
            len(plan), most, words, EST_TOK_S, int(round(most / float(EST_TOK_S))),
            EST_TOK_S_SLOW, int(round(most / float(EST_TOK_S_SLOW)))))
    if args.order == "prompt":
        say("order: each request's arms back to back" + ("; every second repeat runs them in reverse" if args.repeat > 1 else ""))
    else:
        say("order: every request of one arm, then the next arm" + (" (--warm-prompt is off in this order)" if args.warm_prompt else ""))
    if args.warm_prompt and args.order == "prompt":
        warm = sum(min(args.warm_prompt, u["max_tokens"]) for u in units) * args.repeat
        say("uncounted: {} warm-up requests of up to {} tokens, one before each request's arms ({} tokens)".format(
            len(units) * args.repeat, args.warm_prompt, warm))
    if cap:
        say("max_tokens capped at {}".format(cap))


def print_status(st):
    mtp = st.get("mtp", st.get("dflash2_enabled"))
    say("server: model {}, MTP {}, expert slots {} of {}, max context {}, requests before this run {}".format(
        st.get("model", "?"), {True: "on", False: "off"}.get(mtp, "?"), st.get("moe_gpu_slots", "?"),
        st.get("moe_total_experts", "?"), st.get("max_context", "?"), st.get("requests", "?")))


def run_plan(plan, server, args, doc, quiet):
    """Send every request of the plan. Returns why it stopped early, or None."""
    rows, failures, warned = doc["rows"], 0, [False]
    warmed = None
    for repeat, unit, arm in plan:
        # --warm-prompt: the expert store of the engine persists from one request to the next, so the arms that
        # follow the first on a prompt find a warmer store. An uncounted request before each prompt's arms gives
        # the first arm the same start.
        if args.warm_prompt > 0 and args.order == "prompt" and warmed != (repeat, unit["rid"]):
            warmed = (repeat, unit["rid"])
            warm_request(server, args, unit, plan[-1][2], args.warm_prompt, say)
        row = measure(server, args, unit, arm, repeat, len(rows) + 1, say)
        rows.append(row)
        doc["finished"] = now_iso()
        save(doc, args.out, say, warned)
        if not quiet:
            say(row_text(len(rows), row))
        if row["error"]:
            failures += 1
            if failures >= args.max_failures:
                return "{} requests failed in a row (the limit is {}): the rest of the plan is not sent".format(failures, args.max_failures)
        else:
            failures = 0
        if args.pause > 0:
            time.sleep(args.pause)
    return None


def run(args, arms, units, plan, prompts_path, sha, quiet=False):
    """The bench against one server. Returns the exit code."""
    print_plan(args, arms, units, plan, prompts_path, sha)
    if args.dry_run:
        say("dry run: nothing was sent.")
        return 0
    if os.path.exists(args.out) and os.path.getsize(args.out) > 0 and not args.overwrite:
        raise BenchError("{} holds the results of an earlier run: give another --out, or pass --overwrite to replace it. "
                         "Nothing was sent.".format(args.out))
    server = Server(args.host, args.port, args.timeout)
    st = status_of(server, args.wait, say)
    if st.get("busy"):
        say("the engine is busy with a request of someone else: waiting until it is idle (up to {} s)".format(int(args.timeout)))
        deadline = time.monotonic() + args.timeout
        while True:
            time.sleep(1.0)
            st = server.status()
            if not st.get("busy"):
                break
            if time.monotonic() >= deadline:
                raise BenchError("the engine stayed busy for {} s: nothing was sent".format(int(args.timeout)))
    print_status(st)
    info = probe_spec(server, args, arms)
    problem = spec_problem(info, arms)
    if info["checked"]:
        say("spec field: " + describe_spec(info))
    if problem:
        if not args.force:
            raise BenchError(problem + ". Nothing was measured.")
        say("WARNING: " + problem + ". --force was given, so the bench runs anyway.")
    doc = {
        "q_bench": {"version": VERSION, "started": now_iso(), "python": platform.python_version(), "platform": platform.platform()},
        "args": dict(vars(args)),
        "prompts_file": {"path": os.path.abspath(prompts_path), "sha256": sha},
        "request": {"model": MODEL_ID, "temperature": args.temp, "top_p": TOP_P, "top_k": TOP_K,
                    "presence_penalty": args.presence, "stream": False},
        "server": {"host": args.host, "port": args.port, "status_at_start": st},
        "spec": info,
        "arms": [dict(a, label=arm_label(a)) for a in arms],
        "rows": [],
        "finished": None,
        "stop": None,
        "exit_code": None,
    }
    try:
        write_json(args.out, doc)
    except OSError as e:
        raise BenchError("cannot write the result file {}: {}".format(args.out, e))
    say("the results go to {} after every request; Ctrl+C keeps what was measured".format(args.out))
    if args.warmup > 0:
        warm_up(server, args, units, arms, say)
    if not quiet:
        say(ROW_HEAD_TEXT)
    stop, code = None, 0
    try:
        stop = run_plan(plan, server, args, doc, quiet)
    except KeyboardInterrupt:
        stop, code = "interrupted from the keyboard", 130
    rows = doc["rows"]
    if stop and code == 0:
        code = 3
    errors = sum(1 for r in rows if r["error"])
    if errors and code == 0:
        code = 1
    by_kind, by_arm = summarize(rows, units, arms)
    table = table_text(by_kind, by_arm)
    if not quiet:
        if info["known"] is False and any(a["drafts"] is not None for a in arms):
            say("WARNING: the server does not read the spec field: every arm above ran the server's own setting.")
        say("")
        say(table)
        say("")
        say("{} requests: {} ran as asked, {} fell back (counted, not averaged), {} failed{}. The engine's decode time adds up to {:.1f} s.".format(
            len(rows), sum(1 for r in rows if usable(r)), sum(1 for r in rows if not r["spec_ok"]), errors,
            "; " + stop if stop else "", sum(r["decode_ms"] for r in rows if r.get("decode_ms")) / 1000.0))
        say("tok/s = completion tokens over decode seconds | kept/pass = completion tokens over (completion tokens minus "
            "accepted) | accept = accepted over drafted | prefill tok/s = prompt tokens over prefill seconds | "
            "req tok/s = completion tokens over prefill plus decode seconds.")
        say("-- what the engine says it ran: its own line (from /v1/kv/status) for the first request of each arm")
        for arm in arms:
            mine = [r for r in rows if r["arm"] == arm["arm"] and r.get("server_line")]
            say("   arm {:<3} {}".format(arm["arm"], mine[0]["server_line"] if mine else "(no line of this arm)"))
        say("written: {}".format(args.out))
    doc["summary"] = {"by_kind": by_kind, "by_arm": by_arm}
    doc["table"] = table
    doc["stop"] = stop
    doc["finished"] = now_iso()
    doc["exit_code"] = code
    write_json(args.out, doc)
    return code


def build_parser():
    p = argparse.ArgumentParser(
        prog="q_bench.py",
        description="Decode speed of the Qwen4 server (strata8gb --qwen4 <model> --serve) on seven kinds of work, at one "
                    "temperature with sampling on, for several settings of the speculative drafter.",
        epilog="An arm is a number of drafts a step (1 to 7), sent as \"spec\": {\"drafts\": N}. The arm 0 sends no spec "
               "field (the server's own setting). The arm off sends \"mtp\": false (no drafter). --selftest runs the whole "
               "bench against a fake engine in a thread of this process.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="where the engine listens (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8093, help="the engine's port (default 8093)")
    p.add_argument("--arms", default="1,2,7", help="the arms, separated by commas: 0, the numbers 1 to 7, off (default 1,2,7)")
    p.add_argument("--temp", type=float, default=0.6, help="the temperature of every request (default 0.6)")
    p.add_argument("--kinds", default="all", help="the kinds to measure, separated by commas, or all (default all)")
    p.add_argument("--repeat", type=int, default=1, help="how many times the whole plan is sent (default 1)")
    p.add_argument("--max-tokens-cap", type=int, default=None, help="lower every prompt's max_tokens to at most this")
    p.add_argument("--out", default="bench_results.json", help="the JSON file of the results (default bench_results.json)")
    p.add_argument("--timeout", type=float, default=600, help="seconds a request may take (default 600)")
    p.add_argument("--wait", type=float, default=0.0,
                   help="seconds to wait for an engine that is still loading and does not listen yet (default 0: none)")
    p.add_argument("--prompts", default=default_prompts_path(), help="the prompts file (default prompts.json next to this script)")
    p.add_argument("--order", choices=("prompt", "arm"), default="prompt",
                   help="prompt: each request's arms back to back (default; the fairest against the card's clock dropping "
                        "with heat) | arm: every request of one arm, then the next arm")
    p.add_argument("--limit", type=int, default=None, help="at most this many prompts of each kind")
    p.add_argument("--presence", type=float, default=None,
                   help="send presence_penalty with this value; without it the server uses 1.5 with thinking off and 0 with it on")
    p.add_argument("--warm-prompt", type=int, default=0,
                   help="tokens of one uncounted request before each request's arms (default 0: none): the engine's "
                        "expert store persists across requests, so the arms after the first find a warmer store")
    p.add_argument("--pause", type=float, default=0.0, help="seconds to wait between two requests (default 0)")
    p.add_argument("--warmup", type=int, default=32, help="tokens of one uncounted request before the first measured one (0 for none)")
    p.add_argument("--max-failures", type=int, default=3, help="stop after this many failed requests in a row (default 3)")
    p.add_argument("--overwrite", action="store_true", help="replace the result file of an earlier run (the default is to stop)")
    p.add_argument("--force", action="store_true",
                   help="run although the server does not read the spec field, or drafts fewer than an arm asks")
    p.add_argument("--dry-run", action="store_true", help="print the plan and send nothing")
    p.add_argument("--dump-body", metavar="REQUEST",
                   help="print the exact body of one request (for example chat_2 or tool_call_1/high), once per arm; send nothing")
    p.add_argument("--selftest", action="store_true", help="run the whole bench against a fake engine in a thread and check the numbers")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # the Windows console is not UTF-8
    except (AttributeError, ValueError):
        pass
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest(args)
    try:
        if args.repeat < 1:
            raise BenchError("--repeat must be 1 or more")
        if not args.timeout > 0:
            raise BenchError("--timeout must be above 0")
        if args.wait < 0:
            raise BenchError("--wait must be 0 or more")
        if args.max_tokens_cap is not None and args.max_tokens_cap < 1:
            raise BenchError("--max-tokens-cap must be 1 or more")
        if args.limit is not None and args.limit < 1:
            raise BenchError("--limit must be 1 or more")
        if args.max_failures < 1:
            raise BenchError("--max-failures must be 1 or more")
        if not args.temp >= 0:
            raise BenchError("--temp must be 0 or more")
        if args.port < 1 or args.port > 65535:
            raise BenchError("--port must be from 1 to 65535")
        if args.pause < 0 or args.warmup < 0 or args.warm_prompt < 0:
            raise BenchError("--pause, --warmup and --warm-prompt must be 0 or more")
        prompts, sha = load_prompts(args.prompts)
        kinds = parse_kinds(args.kinds, prompts)
        arms = parse_arms(args.arms)
        units = units_of(prompts, kinds, args.limit)
        if not units:
            raise BenchError("no prompt is left with these kinds and this limit")
        if args.dump_body is not None:
            return dump_bodies(args, units, arms)
        plan = make_plan(units, arms, args.repeat, args.order)
        return run(args, arms, units, plan, args.prompts, sha)
    except BenchError as e:
        sys.stderr.write("q_bench: {}\n".format(e))
        return 2


# -----------------------------------------------------------------------------------------------------------------
# A fake engine for the selftest: the server's format, with numbers made up from the request
# -----------------------------------------------------------------------------------------------------------------

def _f32(x):
    """A number as the engine's f32 timings come out: seven digits, then widened."""
    return struct.unpack("f", struct.pack("f", x))[0]


# the engine's refusal of an assistant turn that drops its reasoning (CHAT_REASONING_MISSING in src/qwen4_api.rs):
# a 400 that has nothing to do with the spec field
REASONING_MISSING = ("reasoning_content is missing. This assistant turn was produced with thinking on, so its reasoning "
                     "must be passed back: send the message as the response gave it, reasoning_content included.")


class FakeEngine:
    """Answers like the Qwen4 server of strata8gb, with numbers made up from the request.

    mode "spec":    reads `spec` as the branch of issue 120 does: it can only lower what the process drafts
    mode "ignore":  an older engine: a field it does not know is ignored
    mode "reject":  refuses every request that carries `spec`
    A first message that starts with "[tag]" asks for a fault: fail-500, http-400 (a refusal that is not about spec),
    http-429, garbage, drop, no-timings, usage-timings, bad-usage, nan-count, inf-time, empty, short, sleep-N;
    "fixture" answers with the engine's own unit test.
    `busy_after_5xx` (seconds, 0 for none): after a 5xx the engine stays busy for that long, as one that still
    generates for a client that is gone; `idle_at` notes when it went idle. `refuse_message`, when set, answers
    every request with a 400 that carries it.
    """

    def __init__(self, mode="spec", drafts_max=7, mtp=True):
        self.mode = mode
        self.mtp = mtp
        self.drafts_max = drafts_max if mtp else 0
        self.no_status = False
        self.busy_after_5xx = 0.0
        self.idle_at = []
        self.refuse_message = None       # set to answer every request with a 400 carrying this message
        self.lock = threading.Lock()
        self.posts = []     # every POST /v1/chat/completions, in order: {body, json, status, text, n, t}
        self.gets = []
        self.busy = False
        self.n = 0
        self.last = ""
        self.total_prompt = 0
        self.total_completion = 0

    @staticmethod
    def error(kind, message):
        return json.dumps({"error": {"message": message, "type": kind}})

    def status(self):
        with self.lock:
            return {
                "status": "ok", "model": MODEL_ID, "busy": self.busy, "pos": 0, "max_context": 65536,
                "kv_format": "q8_0", "kv_vram_bytes": 0, "kv_host_bytes": 0, "zha_enabled": False, "zha_chunks_built": 0,
                "session_reuse": False, "active_tokens": 0, "checkpoints": [], "parked_sessions": [],
                "park_budget_bytes": 0, "prefix_hits": 0, "prefix_tokens_saved": 0, "moe_gpu_slots": 1929,
                "moe_total_experts": 5120, "moe_swaps": 0, "free_vram_bytes": 0, "dflash2_enabled": self.mtp,
                "dflash2_vram_bytes": 0, "dflash2_drafts": 0, "dflash2_accepted": 0, "dflash2_rounds": 0,
                "mtp": self.mtp, "requests": self.n, "total_prompt_tokens": self.total_prompt,
                "total_completion_tokens": self.total_completion, "last_request": self.last,
            }

    def drafts_for(self, body):
        """(drafts a step, the refusal as error text or None), the way spec_drafts decides."""
        use_mtp = body["mtp"] if isinstance(body.get("mtp"), bool) else self.mtp
        top = self.drafts_max if use_mtp else 0
        if "spec" not in body or self.mode == "ignore":
            return top, None
        if self.mode == "reject":
            return top, self.error("invalid_request_error", "unknown field: spec")
        spec = body["spec"]
        if spec is None:
            return top, None
        if not isinstance(spec, dict):
            return top, self.error("invalid_request_error",
                                   "'spec' must be an object with a `drafts` field, not {}".format(json.dumps(spec)))
        value = spec.get("drafts")
        if value is None:
            return top, None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
            return top, self.error("invalid_request_error", "spec.drafts: must be an integer, not {}".format(json.dumps(value)))
        n = int(value)
        if n < 1:
            return top, self.error("invalid_request_error", "spec.drafts {}: must be 1 or more".format(n))
        if n > top:
            if top == 0:
                return top, self.error("invalid_request_error", 'spec.drafts {}: MTP is off for this request (the server was '
                                                             'started without --mtp, or the request\'s "mtp" is false)'.format(n))
            return top, self.error("invalid_request_error", "spec.drafts {}: above the {} this process drafts a step (--mtp-drafts at "
                                                     "load); a request can only lower it".format(n, top))
        return n, None

    def numbers(self, body, drafts):
        """The numbers of the answer, all of them fixed by the request: the same body gets the same answer."""
        messages = body["messages"]
        text = "".join(str(m.get("content") or "") for m in messages if isinstance(m, dict))
        # the effort is part of the hash, so the same prompt thinks and writes at its own speeds
        h = zlib.crc32((text + "|" + str(body.get("reasoning_effort"))).encode("utf-8", "replace"))
        tools = body.get("tools") or []
        prompt_tokens = max(1, len(text) // 5 + 20 * len(messages) + 90 * len(tools))
        max_tokens = int(body.get("max_tokens") or 8192)
        if text.startswith("[empty]"):
            completion = 0
        elif text.startswith("[short]"):
            completion = min(max_tokens, 23 + h % 40)
        else:
            completion = max(1 if max_tokens else 0, max_tokens - h % 17)
        prefill_s = _f32(prompt_tokens * 0.00031)
        passes = 0
        if not self.mtp or body.get("mtp") is False or drafts == 0 or completion == 0:
            # no drafter: one row a step, about 21.5 ms (the logs of 6 Dec)
            drafted = accepted = 0
            ms = 21.5 + (h % 7) * 0.1
        else:
            # a chain: a position is taken with p, the next with p times 0.78, and so on. A pass costs about
            # 8.5 ms a row more, as on 6 Dec. The completion is the passes plus the accepted drafts plus the last token.
            p = 0.50 + (h % 9) * 0.02
            tested = (1.0 - 0.78 ** drafts) / (1.0 - 0.78)
            per_pass = p * tested
            passes = int(round((completion - 1) / (1.0 + per_pass)))
            accepted = completion - 1 - passes
            drafted = int(round(passes * tested))
            ms = 21.5 + 8.5 * drafts + (h % 13) * 0.12
        steps = passes if passes else completion
        decode_s = _f32(steps * ms / 1000.0)
        reasoning = completion if body.get("reasoning_effort") in ("low", "high", "xhigh") else 0
        return prompt_tokens, completion, reasoning, prefill_s, decode_s, drafted, accepted

    def answer(self, raw, n):
        """(status, text): what the engine would answer, in its format."""
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return 400, self.error("invalid_request_error", "missing 'messages'")
        first = body["messages"][0].get("content")
        found = re.match(r"^\[([a-z0-9-]+)\]", first) if isinstance(first, str) else None
        tag = found.group(1) if found else ""
        if tag == "fixture":
            return 200, ENGINE_FIXTURE
        if tag == "fixture-drafted":
            return 200, ENGINE_FIXTURE.replace('"dflash2_drafted":0,"dflash2_accepted":0', '"dflash2_drafted":5,"dflash2_accepted":3')
        if tag == "garbage":
            return 200, "this is not json"
        if tag == "drop":
            return None, ""
        if tag.startswith("sleep-"):
            time.sleep(float(tag[6:]))
        if tag == "fail-500":
            return 500, self.error("api_error", "request {}: failed: simulated failure".format(n))
        if tag == "http-400":
            return 400, self.error("invalid_request_error", "messages.0: " + REASONING_MISSING)
        if tag == "http-429":
            return 429, self.error("rate_limit_error", "the engine is busy")
        if self.refuse_message is not None:
            return 400, self.error("invalid_request_error", self.refuse_message)
        drafts, refusal = self.drafts_for(body)
        if refusal is not None:
            return 400, refusal
        prompt_tokens, completion, reasoning, prefill_s, decode_s, drafted, accepted = self.numbers(body, drafts)
        message = {"role": "assistant", "content": "x" * min(completion, 40)}
        if body.get("tools") and completion > 20:
            message["content"] = None
            message["tool_calls"] = [{"id": "call_" + "0" * 24, "type": "function",
                                      "function": {"name": body["tools"][0]["function"]["name"], "arguments": "{}"}}]
        finish = "tool_calls" if message.get("tool_calls") else ("length" if completion and completion >= int(body.get("max_tokens") or 0) else "stop")
        payload = {
            "id": "chatcmpl-qwen4-{}".format(n), "object": "chat.completion", "created": 1700000000,
            "model": body.get("model") or MODEL_ID,
            "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt_tokens, "completion_tokens": completion, "total_tokens": prompt_tokens + completion,
                "prompt_tokens_details": {"cached_tokens": 0, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": prompt_tokens},
                "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": prompt_tokens, "cached_tokens": 0,
                "completion_tokens_details": {"reasoning_tokens": reasoning},
                "prefill_seconds": prefill_s, "decode_seconds": decode_s,
                "decode_tokens_per_second": (completion / decode_s) if decode_s else 0.0,
                "prefill_tokens_per_second": (prompt_tokens / prefill_s) if prefill_s else 0.0,
            },
            "system_fingerprint": "fp_strata8gb_qwen4",
            "timings": {"prefill_ms": prefill_s * 1e3, "decode_ms": decode_s * 1e3,
                        "dflash2_drafted": drafted, "dflash2_accepted": accepted},
        }
        if tag in ("no-timings", "usage-timings"):
            del payload["timings"]
        if tag == "no-timings":
            for key in ("prefill_seconds", "decode_seconds", "decode_tokens_per_second", "prefill_tokens_per_second"):
                payload["usage"].pop(key)
        if tag == "bad-usage":
            payload["usage"].pop("completion_tokens")
        if tag == "nan-count":
            payload["usage"]["completion_tokens"] = float("nan")        # written as JSON's `NaN`
        elif tag == "inf-time":
            payload["usage"]["decode_seconds"] = float("inf")           # written as JSON's `Infinity`
            payload["timings"]["decode_ms"] = float("inf")
        with self.lock:
            self.total_prompt += prompt_tokens
            self.total_completion += completion
            top = self.drafts_max
            self.last = "request {}: prompt {} tok, prefill {:.2f}s ({:.0f} tok/s); {} tok in {:.2f}s ({:.1f} tok/s){}{}".format(
                n, prompt_tokens, prefill_s, (prompt_tokens / prefill_s) if prefill_s else 0.0, completion, decode_s,
                (completion / decode_s) if decode_s else 0.0,
                "; MTP {}/{} drafts accepted".format(accepted, drafted) if drafted else "",
                "; spec.drafts {} a step".format(drafts) if drafts != top else "")
        return 200, json.dumps(payload)

    def chat(self, raw):
        """One POST /v1/chat/completions: (status, text), with None for a connection that is simply closed."""
        with self.lock:
            self.busy = True
            self.n += 1
            n = self.n
            post = {"body": raw, "json": None, "status": None, "text": "", "n": n, "t": time.perf_counter()}
            self.posts.append(post)
            try:
                post["json"] = json.loads(raw.decode("utf-8"))
            except ValueError:
                post["json"] = None
        try:
            status, text = self.answer(raw, n)
        except Exception as e:            # what the fake cannot answer ends the selftest loudly
            status, text = 500, self.error("api_error", "the fake engine broke: {!r}".format(e))
        post["status"], post["text"] = status, text
        with self.lock:
            self.busy = False
        if self.busy_after_5xx and status is not None and status >= 500:
            # what the engine does after a 5xx: it may go on generating for a client that is gone. The fake says it
            # is busy for `busy_after_5xx` seconds more, and notes when it went idle.
            with self.lock:
                self.busy = True
            threading.Timer(self.busy_after_5xx, self._go_idle).start()
        return status, text

    def _go_idle(self):
        with self.lock:
            self.busy = False
        self.idle_at.append(time.perf_counter())


class _FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status, text):
        data = text.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_GET(self):
        engine = self.server.engine
        with engine.lock:
            engine.gets.append(self.path)
        if self.path in ("/v1/kv/status", "/health") and not engine.no_status:
            self._send(200, json.dumps(engine.status()))
        else:
            self._send(404, engine.error("not_found_error", "no route for GET " + self.path))

    def do_POST(self):
        engine = self.server.engine
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            if self.path != CHAT_PATH:
                return self._send(404, engine.error("not_found_error", "no route for POST " + self.path))
            status, text = engine.chat(raw)
            if status is not None:
                self._send(status, text)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        self.close_connection = True


class _FakeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _Fake(object):
    """A fake engine that listens on a free port of this process: `with _Fake("spec") as fake:`."""

    def __init__(self, mode="spec", drafts_max=7, mtp=True):
        self.engine = FakeEngine(mode, drafts_max, mtp)

    def __enter__(self):
        self.server = _FakeServer(("127.0.0.1", 0), _FakeHandler)
        self.server.engine = self.engine
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True, name="q-bench-fake-engine").start()
        self.port = self.server.server_address[1]
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        return False


class _LateFake(_Fake):
    """A fake engine that starts listening 0.8 s after the port is known, like an engine that is still loading."""

    def __enter__(self):
        self.server = _FakeServer(("127.0.0.1", 0), _FakeHandler, bind_and_activate=False)
        self.server.engine = self.engine
        self.server.socket.bind(("127.0.0.1", 0))
        self.port = self.server.socket.getsockname()[1]
        self.started = [False]
        self.timer = threading.Timer(0.8, self._start)
        self.timer.start()
        return self

    def _start(self):
        if not self.started[0]:
            self.started[0] = True
            self.server.socket.listen()
            threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True, name="q-bench-fake-engine").start()

    def __exit__(self, *exc):
        self.timer.cancel()
        self._start()
        return _Fake.__exit__(self, *exc)


# -----------------------------------------------------------------------------------------------------------------
# The selftest
# -----------------------------------------------------------------------------------------------------------------

def _wire_engine(reply, pieces=1):
    """One connection answered on the wire as the engine does it (`respond` in src/qwen4_serve.rs): HTTP/1.1,
    `Connection: close`, the body, then the socket is closed. Returns (port, what arrived)."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    arrived = []

    def serve():
        conn, _ = listener.accept()
        data = b""
        while b"\r\n\r\n" not in data:
            data += conn.recv(65536)
        head, _, body = data.partition(b"\r\n\r\n")
        length = int(re.search(rb"content-length: *(\d+)", head.lower()).group(1))
        while len(body) < length:
            body += conn.recv(65536)
        arrived.append(head)
        arrived.append(body)
        size = max(1, (len(reply) + pieces - 1) // pieces)
        for at in range(0, len(reply), size):
            conn.sendall(reply[at:at + size])
            time.sleep(0.01)
        conn.close()
        listener.close()

    threading.Thread(target=serve, daemon=True, name="q-bench-wire-engine").start()
    return port, arrived


class Checks(object):
    """What the selftest counted, and what failed."""

    def __init__(self):
        self.total, self.failed = 0, []

    def that(self, ok, what):
        self.total += 1
        if not ok:
            self.failed.append(what)
            say("     FAIL: " + what)
        return bool(ok)

    def eq(self, got, want, what):
        return self.that(got == want, "{}: got {}, want {}".format(what, _short(got), _short(want)))

    def near(self, got, want, what):
        if got is None or want is None:
            return self.that(got is want or got == want, "{}: got {!r}, want {!r}".format(what, got, want))
        return self.that(abs(got - want) <= 1e-9 * max(1.0, abs(want)), "{}: got {!r}, want {!r}".format(what, got, want))


def _short(value):
    text = repr(value)
    return text if len(text) <= 90 else text[:87] + "..."


def _run(argv):
    """main(argv) with its output captured: (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_prompts(path, items):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"prompts": items}, handle, indent=1)


def _item(pid, text, max_tokens=16, **extra):
    prompt = {"id": pid, "kind": "chat", "reasoning_effort": "off", "max_tokens": max_tokens, "tools": None,
              "messages": [{"role": "user", "content": text}]}
    prompt.update(extra)
    return prompt


def _tag(post):
    body = post["json"]
    try:
        found = re.match(r"^\[([a-z0-9-]+)\]", body["messages"][0]["content"])
    except (TypeError, KeyError, IndexError, AttributeError):
        return ""
    return found.group(1) if found else ""


def _is_probe(post):
    body = post["json"]
    try:
        return body["messages"][0]["content"] == "ping"
    except (TypeError, KeyError, IndexError, AttributeError):
        return False


def _check_rows(C, doc, engine, prompts_path, temp, cap, presence, skip):
    """Every row against the request the fake got and the answer it gave, and every body against the
    prompts file, read here with json and not through the bench."""
    with open(prompts_path, "r", encoding="utf-8") as handle:
        by_id = {p["id"]: p for p in json.load(handle)["prompts"]}
    posts = [p for p in engine.posts if not _is_probe(p)]
    at = skip
    for r in doc["rows"]:
        where = "row {} ({} arm {})".format(r["i"], r["rid"], r["arm"])
        if not C.that(at < len(posts), where + " was sent once"):
            return
        post = posts[at]
        at += 1
        if not r["spec_ok"]:
            C.eq(post["status"], 400, where + ": the first try got 400")
            C.that(post["json"] is not None and "spec" in post["json"], where + ": the first try carried spec")
            post = posts[at]
            at += 1
        body = post["json"]
        p = by_id[r["pid"]]
        C.eq(body["messages"], p["messages"], where + ": the messages are the prompt's")
        C.eq("tools" in body, bool(p["tools"]), where + ": tools are sent when the prompt has them")
        if p["tools"]:
            C.eq(body["tools"], p["tools"], where + ": the tools are the prompt's")
        C.eq(body["temperature"], temp, where + ": temperature")
        C.eq(body["top_p"], 0.95, where + ": top_p")
        C.eq(body["top_k"], 20, where + ": top_k")
        C.eq(body["reasoning_effort"], r["effort"], where + ": reasoning_effort")
        C.eq(body["reasoning_effort"], p["reasoning_effort"] if isinstance(p["reasoning_effort"], str)
             else r["effort"], where + ": the effort is one of the prompt's")
        C.eq(body["max_tokens"], min(p["max_tokens"], cap) if cap else p["max_tokens"], where + ": max_tokens")
        C.eq(body["seed"], p.get("seed", prompt_seed(r["pid"])), where + ": the seed is the prompt's")
        C.eq(body["stream"], False, where + ": not streamed")
        C.eq(body["model"], MODEL_ID, where + ": the model")
        C.eq(body.get("spec"), {"drafts": r["drafts"]} if (r["drafts"] is not None and r["spec_ok"]) else None,
             where + ": the spec field" + ("" if r["spec_ok"] else " (left out the second time)"))
        C.eq(body.get("mtp"), r["mtp"], where + ": the mtp field")
        C.eq(body.get("presence_penalty"), presence, where + ": presence_penalty")
        C.eq(sorted(body), sorted(["model", "messages", "reasoning_effort", "temperature", "top_p", "top_k", "max_tokens",
                                   "seed", "stream"] + (["tools"] if p["tools"] else [])
                                   + (["spec"] if (r["drafts"] is not None and r["spec_ok"]) else [])
                                   + (["mtp"] if r["mtp"] is False else []) + (["presence_penalty"] if presence is not None else [])),
             where + ": the body has these fields and no others")
        C.eq(post["status"], r["status"], where + ": the status")
        if r["error"]:
            continue
        payload = json.loads(post["text"])
        C.eq(payload["id"], r["resp_id"], where + ": the answer's id")
        usage, timings = payload["usage"], payload.get("timings", {})
        pre = timings.get("prefill_ms", usage.get("prefill_seconds", 0) * 1000.0)
        dec = timings.get("decode_ms", usage.get("decode_seconds", 0) * 1000.0)
        drafted, accepted = timings.get("dflash2_drafted"), timings.get("dflash2_accepted")
        ptok, ctok = usage["prompt_tokens"], usage["completion_tokens"]
        C.eq(r["prompt_tokens"], ptok, where + ": prompt_tokens")
        C.eq(r["completion_tokens"], ctok, where + ": completion_tokens")
        C.eq(r["drafted"], drafted, where + ": drafted")
        C.eq(r["accepted"], accepted, where + ": accepted")
        C.near(r["prefill_ms"], pre, where + ": prefill_ms")
        C.near(r["decode_ms"], dec, where + ": decode_ms")
        C.near(r["tok_s"], ctok / (dec / 1000.0) if dec else None, where + ": tok/s")
        C.near(r["prefill_tok_s"], ptok / (pre / 1000.0) if pre else None, where + ": prefill tok/s")
        C.near(r["req_tok_s"], ctok / ((pre + dec) / 1000.0) if (pre + dec) else None, where + ": req tok/s")
        C.eq(r["finish_reason"], payload["choices"][0]["finish_reason"], where + ": finish_reason")
        if usage.get("decode_tokens_per_second") is not None and r["tok_s"]:
            C.that(abs(r["server_tok_s"] - r["tok_s"]) <= 1e-4 * r["tok_s"],
                   where + ": tok/s agrees with the engine's own decode_tokens_per_second")
        if drafted:
            C.near(r["kept_per_pass"], ctok / (ctok - accepted), where + ": tokens kept a pass")
            C.near(r["acceptance"], accepted / drafted, where + ": acceptance")
        else:
            C.eq((r["kept_per_pass"], r["acceptance"]), (None, None), where + ": no drafts, so no kept a pass")
        C.that("prompt {} tok".format(ptok) in (r["server_line"] or "") and "; {} tok in".format(ctok) in (r["server_line"] or ""),
               where + ": the engine's own line was read back")
    C.eq(at, len(posts), "every request the fake got is one row")


def _check_summary(C, doc, arms):
    """The means of the JSON summary against a second computation from the rows."""
    rows = doc["rows"]
    tops = []
    C.eq([s["arm"] for s in doc["summary"]["by_kind"]], arms * len({(s["kind"], s["effort"]) for s in doc["summary"]["by_kind"]}),
         "a group for every kind and arm") if doc["summary"]["by_kind"] else None
    for s in doc["summary"]["by_kind"]:
        what = "summary ({} effort {} arm {})".format(s["kind"], s["effort"], s["arm"])
        sel = [r for r in rows if r["kind"] == s["kind"] and r["arm"] == s["arm"] and (s["effort"] is None or r["effort"] == s["effort"])]
        ok = [r for r in sel if not r["error"] and r["spec_ok"] and r["tok_s"] is not None]
        C.eq(s["requests"], len(sel), what + " requests")
        C.eq(s["n"], len(ok), what + " n")
        C.eq(s["fell_back"], sum(1 for r in sel if not r["error"] and not r["spec_ok"]), what + " fell back")
        C.eq(s["errors"], sum(1 for r in sel if r["error"]), what + " errors")
        for key in ("tok_s", "kept_per_pass", "prefill_tok_s", "req_tok_s"):
            C.near(s[key], statistics.fmean([r[key] for r in ok if r[key] is not None]) if any(r[key] is not None for r in ok) else None,
                   what + " " + key)
        drafted = sum(r["drafted"] for r in ok if r["drafted"])
        accepted = sum(r["accepted"] for r in ok if r["drafted"])
        C.near(s["acceptance"], (accepted / drafted) if drafted else None, what + " acceptance")
        if s["effort"] is None and ok:
            tops.append(s)
    C.eq([a["arm"] for a in doc["summary"]["by_arm"]], arms, "one line per arm, in the order given")
    for a in doc["summary"]["by_arm"]:
        mine = [t for t in tops if t["arm"] == a["arm"]]
        C.eq(a["kinds"], len(mine), "arm {}: the kinds that answered".format(a["arm"]))
        for key in METRICS:
            values = [t[key] for t in mine if t[key] is not None]
            C.near(a[key], statistics.fmean(values) if values else None, "arm {} {}: the mean of the kind means".format(a["arm"], key))


def _check_table(C, text, doc):
    """The printed table against the JSON: every number of the summary is on its line."""
    table = doc["table"]
    C.that(table in text, "the table of the output is the table of the JSON file")
    lines = table.splitlines()
    C.eq(lines[1], TABLE_HEAD.format("kind", "arm", "n", "fell", "err", "tok/s", "kept/pass", "accept", "prefill tok/s", "req tok/s"),
         "the head of the table")
    for s in doc["summary"]["by_kind"]:
        label = group_label(s)
        mine = [l for l in lines[2:] if l[:LABEL_W] == label[:LABEL_W].ljust(LABEL_W)
                and l[LABEL_W + 1:LABEL_W + 5] == s["arm"].rjust(4)]
        if C.eq(len(mine), 1, "one table line for {} arm {}".format(label, s["arm"])):
            for value in (str(s["n"]), str(s["fell_back"]), str(s["errors"]), f(s["tok_s"], 2), f(s["kept_per_pass"], 3),
                          f(s["acceptance"], 3), f(s["prefill_tok_s"], 1), f(s["req_tok_s"], 2)):
                C.that(value in mine[0], "{} arm {}: the line prints {}".format(label, s["arm"], value))
    for a in doc["summary"]["by_arm"]:
        mine = [l for l in lines if l.startswith("arm {} ".format(a["arm"]).rstrip() + " ") or l.startswith("arm " + a["arm"] + " ")]
        if C.eq(len(mine), 1, "one line per arm: {}".format(a["arm"])):
            C.eq(mine[0], ARM_LINE.format(a["arm"], a["kinds"], a["requests"], a["fell_back"], a["errors"], f(a["tok_s"], 2),
                                          f(a["kept_per_pass"], 3), f(a["acceptance"], 3), f(a["prefill_tok_s"], 1), f(a["req_tok_s"], 2)),
                 "arm {}: the line is the summary".format(a["arm"]))


def _excerpt(text, keep_rows=6):
    """The bench's output with most request rows left out: the head, some rows, the table."""
    lines = text.splitlines()
    head_at = next((i for i, l in enumerate(lines) if l == ROW_HEAD_TEXT), len(lines))
    table_at = next((i for i, l in enumerate(lines) if l.startswith("== by kind")), len(lines))
    middle = lines[head_at + 1:table_at]
    rows = [l for l in middle if ROW_LINE.match(l)]
    rest = [l for l in middle if not ROW_LINE.match(l)]
    out = lines[:head_at + 1] + rows[:keep_rows]
    if len(rows) > keep_rows:
        out.append("   ... ({} more request rows)".format(len(rows) - keep_rows))
    return "\n".join(out + rest + lines[table_at:])


def selftest(args):
    """The whole bench against fake engines in threads of this process, and its numbers checked."""
    prompts_path = args.prompts
    tmp = tempfile.mkdtemp(prefix="q_bench_selftest_")
    checks = Checks()
    say("q_bench.py {} selftest: fake engines in threads of this process, on free ports of 127.0.0.1; nothing else is sent".format(VERSION))
    say("prompts: {}".format(prompts_path))
    shown = []
    count = [0]

    def scenario(title, body):
        first, before = len(checks.failed), checks.total
        text = body()
        count[0] += 1
        state = "ok" if len(checks.failed) == first else "FAILED"
        say("[{}] {} -- {}, {} checks".format(count[0], title, state, checks.total - before))
        if text:
            shown.append(text)

    try:
        def whole():
            with _Fake("spec", drafts_max=7) as fake:
                out = os.path.join(tmp, "whole.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0,1,2", "--max-tokens-cap", "32", "--prompts", prompts_path])
                doc = _load(out)
                rows = doc["rows"]
                C = checks
                C.eq((code, err), (0, ""), "the whole bench ends with exit code 0 and nothing on stderr")
                C.eq(len(rows), 72, "72 rows: 24 requests in three arms")
                C.eq(doc["exit_code"], 0, "the JSON file holds the exit code")
                C.eq((doc["spec"]["checked"], doc["spec"]["known"], doc["spec"]["process_drafts_max"]), (True, True, 7),
                     "the probes: the field is read, the engine drafts at most 7 a step")
                C.that("spec field: the server reads it; the engine was started with at most 7 draft(s) a step" in text,
                       "the output says what it learned of the spec field")
                C.that("plan: 72 requests, at most 2304 completion tokens" in text, "the plan prints the request and token counts (72 times the cap of 32)")
                C.eq([(r["rid"], r["arm"]) for r in rows[:3]], [("prose_1", "0"), ("prose_1", "1"), ("prose_1", "2")],
                     "the arms of one request go out back to back")
                kinds_seen = []
                for r in rows:
                    if r["kind"] not in kinds_seen:
                        kinds_seen.append(r["kind"])
                C.eq(kinds_seen, KINDS, "the kinds come in the order of the file")
                C.that(all(usable(r) for r in rows), "every request ran as asked")
                probes = [p for p in fake.engine.posts if _is_probe(p)]
                C.eq([p["status"] for p in probes], [400, 400], "two probes of one token, both refused")
                C.that("spec.drafts 0: must be 1 or more" in probes[0]["text"] and "spec.drafts 8: above the 7 this process drafts a step" in probes[1]["text"],
                       "each probe was refused for its own reason")
                C.eq([p["json"]["max_tokens"] for p in probes], [1, 1], "the probes ask for one token")
                first = [p for p in fake.engine.posts if not _is_probe(p)][0]
                C.eq((first["json"]["max_tokens"], first["json"]["messages"]), (32, _load(prompts_path)["prompts"][0]["messages"]),
                     "the warm-up is one uncounted request: the first prompt, 32 tokens")
                C.that("warm-up for prose_1: 32 tokens" in text, "the output names the warm-up")
                C.eq(len(fake.engine.posts), 75, "two probes, one warm-up and 72 requests reached the engine")
                C.eq(len(fake.engine.gets), 73, "one status read at the start and one after every request")
                _check_rows(checks, doc, fake.engine, prompts_path, 0.6, 32, None, skip=1)
                _check_summary(checks, doc, ["0", "1", "2"])
                _check_table(checks, text, doc)
                for r in rows:
                    line = r["server_line"] or ""
                    if r["drafts"]:
                        checks.that("spec.drafts {} a step".format(r["drafts"]) in line,
                                    "row {}: the engine's line names the arm's drafts".format(r["i"]))
                    else:
                        checks.that("spec.drafts" not in line, "row {}: no spec note on the arm 0".format(r["i"]))
                C.eq(sorted({r["rid"] for r in rows if r["kind"] == "tool_call"}),
                     ["tool_call_1/high", "tool_call_1/off", "tool_call_2/high", "tool_call_2/off", "tool_call_3/high", "tool_call_3/off"],
                     "tool_call goes out thinking off and thinking on")
                C.eq(sorted({r["effort"] for r in rows if r["kind"] in ("thinking", "agent_edit")}), ["high"], "thinking and agent_edit run at effort high")
                C.eq(sorted({r["effort"] for r in rows if r["kind"] in ("prose", "chat", "code", "json")}), ["off"], "the other kinds run thinking off")
                C.eq(len([l for l in text.splitlines() if ROW_LINE.match(l)]), 72, "one line per request in the output")
                pair = {(s["effort"], s["arm"]): s["tok_s"] for s in doc["summary"]["by_kind"] if s["kind"] == "tool_call" and s["effort"]}
                C.that(len(pair) == 6 and all(pair[("off", a)] != pair[("high", a)] for a in ("0", "1", "2")),
                       "tool_call thinking off and thinking high have lines of their own")
                lines = [l for l in text.splitlines() if ROW_LINE.match(l)]
                C.that(all("reasoning 18 of 18 tokens" in l for l in lines if l[31:39] == "thinking"), "a thinking row says how much of the answer was reasoning")
                C.that(all("1 tool call" in l for l in lines if l[31:39] == "tool_call"), "a tool_call row counts the tool calls")
                C.that(all("reasoning" not in l for l in lines if l[31:39] in ("prose    ", "chat     ")), "a row with thinking off has no reasoning note")
                C.that(text.isascii() and err.isascii(), "the output is ASCII")
                C.that("written: " + out in text, "the output names the result file")
                for key in ("tok_s", "kept_per_pass", "acceptance", "prefill_tok_s", "req_tok_s"):
                    values = [a[key] for a in doc["summary"]["by_arm"]]
                    C.that(all(v is not None for v in values), "every arm has a {} in its line".format(key))
                one = [a for a in doc["summary"]["by_kind"] if a["effort"] is None and a["arm"] == "2" and a["kind"] == "prose"][0]
                C.eq((one["n"], one["requests"], one["fell_back"], one["errors"]), (3, 3, 0, 0), "prose in arm 2: three requests, three answers")
                tool = [a for a in doc["summary"]["by_kind"] if a["kind"] == "tool_call"]
                C.eq([(a["arm"], a["effort"], a["n"]) for a in tool],
                     [("0", None, 6), ("1", None, 6), ("2", None, 6), ("0", "off", 3), ("1", "off", 3), ("2", "off", 3),
                      ("0", "high", 3), ("1", "high", 3), ("2", "high", 3)],
                     "tool_call: the line of the kind for each arm, then one per effort")
                return _excerpt(text)

        scenario("all seven kinds, arms 0,1,2, max_tokens capped at 32, against an engine that reads the spec field", whole)

        def repeats():
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "repeat.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1,2", "--kinds", "prose,chat", "--repeat", "2",
                                        "--max-tokens-cap", "16", "--warmup", "0", "--prompts", prompts_path])
                doc = _load(out)
                checks.eq((code, err), (0, ""), "two repeats end well")
                got = [(r["repeat"], r["rid"], r["arm"]) for r in doc["rows"]]
                want = []
                for rep in (0, 1):
                    for rid in ("prose_1", "prose_2", "prose_3", "chat_1", "chat_2", "chat_3"):
                        for arm in (["1", "2"] if rep == 0 else ["2", "1"]):
                            want.append((rep, rid, arm))
                checks.eq(got, want, "the second repeat runs every request's arms in reverse")
                checks.that("every second repeat runs them in reverse" in text, "the plan says so")
                _check_rows(checks, doc, fake.engine, prompts_path, 0.6, 16, None, skip=0)
                _check_summary(checks, doc, ["1", "2"])
                checks.that(all(s["n"] == 6 for s in doc["summary"]["by_kind"]), "three prompts times two repeats in every kind and arm")
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "byarm.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1,2", "--kinds", "prose", "--order", "arm",
                                        "--repeat", "2", "--warmup", "0", "--max-tokens-cap", "16", "--prompts", prompts_path])
                rows = _load(out)["rows"]
                checks.eq((code, err), (0, ""), "--order arm ends well")
                checks.eq([(r["repeat"], r["arm"]) for r in rows], [(0, "1")] * 3 + [(0, "2")] * 3 + [(1, "1")] * 3 + [(1, "2")] * 3,
                           "--order arm sends every request of one arm, then the next arm")
                checks.that("order: every request of one arm, then the next arm" in text, "the plan says so")

        scenario("--repeat 2 with the arms reversed on the second pass; --order arm", repeats)

        def fallback():
            with _Fake("spec", drafts_max=2) as fake:
                out = os.path.join(tmp, "fallback.json")
                argv = ["--port", str(fake.port), "--out", out, "--arms", "1,2,7", "--kinds", "prose", "--max-tokens-cap", "16",
                        "--warmup", "0", "--prompts", prompts_path]
                code, text, err = _run(argv)
                checks.eq(code, 2, "an arm above the engine's limit is refused before anything is measured")
                checks.that("this engine drafts at most 2 a step, so arm(s) 7 would be refused" in err and "Nothing was measured" in err,
                            "and the reason is said")
                checks.eq(len(fake.engine.posts), 2, "only the two probes were sent")
                checks.that(not os.path.exists(out), "no result file without a measurement")
                code, text, err = _run(argv + ["--force"])
                doc = _load(out)
                rows = doc["rows"]
                checks.eq((code, err), (0, ""), "with --force the bench runs and ends well")
                checks.eq(len(rows), 9, "nine requests: three prompts in three arms")
                fell = [r for r in rows if not r["spec_ok"]]
                checks.eq([(r["rid"], r["arm"]) for r in fell], [("prose_1", "7"), ("prose_2", "7"), ("prose_3", "7")],
                          "arm 7 fell back on every request")
                checks.that(all(r["first_status"] == 400 and r["status"] == 200 and "above the 2 this process drafts a step" in r["first_error"] for r in fell),
                            "a 400 to the spec field, then the same request without it")
                checks.that(all(r["drafts"] == 7 and r["sent_spec"] == {"drafts": 7} and r["tok_s"] is not None for r in fell),
                            "the rows keep the arm they asked for and the speed they got")
                checks.that(all("fell back: the spec field was refused, this ran without it" in l for l in text.splitlines() if ROW_LINE.match(l) and l[33:37] == "   7"),
                            "the request line says that it fell back")
                _check_rows(checks, doc, fake.engine, prompts_path, 0.6, 16, None, skip=0)
                _check_summary(checks, doc, ["1", "2", "7"])
                _check_table(checks, text, doc)
                seven = [s for s in doc["summary"]["by_kind"] if s["arm"] == "7"]
                checks.that(seven and all(s["n"] == 0 and s["fell_back"] == 3 and s["tok_s"] is None and s["requests"] == 3 for s in seven),
                            "a request that fell back is counted under its arm and left out of the means")
                arm7 = [a for a in doc["summary"]["by_arm"] if a["arm"] == "7"][0]
                checks.eq((arm7["kinds"], arm7["requests"], arm7["fell_back"], arm7["errors"], arm7["tok_s"]), (0, 3, 3, 0, None),
                          "the line of arm 7")
                checks.that("WARNING: this engine drafts at most 2 a step" in text, "the output warns")
                checks.that(re.search(r"^arm 7\s+0 kinds\s+3 requests\s+3 fell back\s+0 err\s+\|\s+tok/s\s+-\s+kept/pass\s+-", text, re.M) is not None,
                            "the table shows arm 7 as not measured")
                checks.eq(doc["exit_code"], 0, "falling back is not a failure of the run")
            with _Fake("spec", mtp=False) as fake:
                out = os.path.join(tmp, "nomtp.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1", "--kinds", "chat", "--limit", "1",
                                        "--warmup", "0", "--prompts", prompts_path])
                checks.eq(code, 2, "with MTP off on the engine a spec arm is refused before anything is measured")
                checks.that("MTP is off on this server" in err, "and the reason is said")
                before = len(fake.engine.posts)
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0,off", "--kinds", "chat", "--limit", "1",
                                        "--warmup", "0", "--max-tokens-cap", "16", "--prompts", prompts_path])
                doc = _load(out)
                checks.eq((code, err), (0, ""), "the arms 0 and off run on an engine without MTP")
                checks.eq(doc["spec"]["checked"], False, "no arm sends spec: no probe")
                checks.eq([p for p in fake.engine.posts[before:] if _is_probe(p)], [], "no probe reached the engine in that run")
                _check_rows(checks, doc, fake.engine, prompts_path, 0.6, 16, None, skip=0)
                off = [r for r in doc["rows"] if r["arm"] == "off"]
                checks.that(len(off) == 1 and off[0]["drafted"] == 0 and off[0]["kept_per_pass"] is None and off[0]["acceptance"] is None,
                            "without a drafter there is no tokens-kept-a-pass")
            path = os.path.join(tmp, "refused400.json")
            _write_prompts(path, [_item("r_400", "[http-400] refused for another reason", 16), _item("r_ok", "[ok] the one after", 16)])
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "refused400_out.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1", "--prompts", path, "--warmup", "0"])
                doc = _load(out)
                rows = {r["pid"]: r for r in doc["rows"]}
                sent = [p for p in fake.engine.posts if not _is_probe(p)]
                refused = "HTTP 400: messages.0: " + REASONING_MISSING
                checks.eq((code, err), (1, ""), "a 400 that is not about the spec field: the request fails and the run goes on")
                checks.eq([(_tag(p), p["status"]) for p in sent], [("http-400", 400), ("ok", 200)],
                          "each request was sent once: no second try without spec")
                checks.that(len(sent) == 2 and "spec" in sent[0]["json"], "and the refused one carried the spec field")
                checks.eq((rows["r_400"]["spec_ok"], rows["r_400"]["first_status"], rows["r_400"]["first_error"], rows["r_400"]["status"]),
                          (True, 400, None, 400), "the row does not say that it fell back")
                checks.eq(rows["r_400"]["error"], refused, "it keeps the engine's message")
                checks.eq((rows["r_400"]["tok_s"], rows["r_ok"]["error"]), (None, None), "it has no speed; the request after it measures")
                line = [l for l in text.splitlines() if ROW_LINE.match(l) and "r_400" in l]
                checks.that(len(line) == 1 and line[0].rstrip().endswith(refused) and "fell back" not in line[0],
                            "the request line says what went wrong, and not that it fell back")
                one = [s for s in doc["summary"]["by_kind"] if s["effort"] is None]
                checks.that(len(one) == 1 and (one[0]["n"], one[0]["fell_back"], one[0]["errors"], one[0]["requests"]) == (1, 0, 1, 2),
                            "counted as a failure, not as a fallback")
                checks.that("2 requests: 1 ran as asked, 0 fell back (counted, not averaged), 1 failed" in text, "the end of the output counts them")
                checks.that(doc["table"] in text, "and the table is printed")
            with _Fake("spec", 7) as fake:
                # a message that has the letters of the word inside another one does not name the field either
                fake.engine.refuse_message = "the template could not inspect the messages"
                out = os.path.join(tmp, "word400.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1", "--kinds", "chat", "--limit", "1",
                                        "--warmup", "0", "--max-tokens-cap", "16", "--prompts", prompts_path])
                doc = _load(out)
                sent = [p for p in fake.engine.posts if not _is_probe(p)]
                checks.eq(code, 1, "a 400 whose message holds the letters of `spec` inside another word (inspect): a failed request, no fallback")
                checks.eq(len(sent), 1, "the request was sent once, without a second try")
                checks.that(all(r["spec_ok"] and r["first_status"] == 400 and r["status"] == 400 and "inspect the messages" in r["error"]
                               for r in doc["rows"]), "the row keeps the message and does not say that it fell back")

        scenario("an engine that drafts at most 2 a step: refused, then with --force the 400 fallback; a 400 that is not about the spec field; an engine without MTP; the arm off", fallback)

        def ignoring():
            with _Fake("ignore") as fake:
                out = os.path.join(tmp, "ignore.json")
                argv = ["--port", str(fake.port), "--out", out, "--arms", "1,2", "--kinds", "chat", "--limit", "1",
                        "--max-tokens-cap", "16", "--warmup", "0", "--prompts", prompts_path]
                code, text, err = _run(argv)
                checks.eq(code, 2, "an engine that ignores the spec field is refused before anything is measured")
                checks.that("does not read the spec field" in err, "and the reason is said")
                checks.eq([p["status"] for p in fake.engine.posts], [200], "one probe, answered 200: the engine took spec.drafts 0")
                code, text, err = _run(argv + ["--force"])
                doc = _load(out)
                checks.eq((code, err), (0, ""), "with --force the bench runs and ends well")
                checks.eq(doc["spec"]["known"], False, "the JSON file says the field is not read")
                checks.that("spec field: NOT READ by this server" in text and "WARNING: the server does not read the spec field" in text,
                            "the output warns before and after the requests")
                checks.eq([(r["arm"], r["spec_ok"]) for r in doc["rows"]], [("1", True), ("2", True)], "two rows that ran as the engine's own setting")
                _check_rows(checks, doc, fake.engine, prompts_path, 0.6, 16, None, skip=0)

        scenario("an older engine that ignores the spec field (it answers 200, not 400)", ignoring)

        def rejecting():
            with _Fake("reject") as fake:
                out = os.path.join(tmp, "reject.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0,1", "--kinds", "chat", "--limit", "1",
                                        "--warmup", "0", "--max-tokens-cap", "16", "--prompts", prompts_path])
                doc = _load(out)
                checks.eq((code, err), (0, ""), "an engine that refuses every spec field: the bench runs and ends well")
                checks.eq((doc["spec"]["known"], doc["spec"]["process_drafts_max"]), (True, None), "the field is known, the limit is not")
                probes = [p for p in fake.engine.posts if _is_probe(p)]
                checks.eq([p["status"] for p in probes], [400, 400], "two probes, both refused")
                row = [r for r in doc["rows"] if r["arm"] == "1"][0]
                checks.eq((row["first_status"], row["spec_ok"], row["status"]), (400, False, 200), "arm 1: a 400, then the request without spec")
                checks.that("unknown field: spec" in row["first_error"], "the refusal's message is kept")
                plain = [r for r in doc["rows"] if r["arm"] == "0"][0]
                checks.eq((plain["spec_ok"], plain["first_status"], plain["status"]), (True, 200, 200), "arm 0: one request, as sent")

        scenario("an engine that answers 400 to every request with a spec field", rejecting)

        def fixture():
            path = os.path.join(tmp, "fixture.json")
            _write_prompts(path, [_item("x_plain", "[fixture] the engine's own unit test", 64), _item("x_drafted", "[fixture-drafted] the same with drafts", 64)])
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "fixture_out.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", path, "--warmup", "0", "--max-tokens-cap", "48"])
                doc = _load(out)
                rows = {r["pid"]: r for r in doc["rows"]}
                plain, drafted = rows["x_plain"], rows["x_drafted"]
                checks.eq((code, err), (0, ""), "the engine's own completion reads without an error")
                checks.eq(json.loads([p for p in fake.engine.posts if _tag(p) == "fixture"][0]["text"]), json.loads(ENGINE_FIXTURE),
                          "the fake sent the fixture as it is")
                what = "the fixture of the engine"
                checks.eq((plain["resp_id"], plain["finish_reason"], plain["prompt_tokens"], plain["completion_tokens"]), ("chatcmpl-qwen4-1", "tool_calls", 7, 11), what + ": id, finish, tokens")
                checks.eq((plain["reasoning_tokens"], plain["content_chars"], plain["reasoning_chars"], plain["tool_calls"]), (4, 0, 7, 1), what + ": reasoning tokens, content, the text \"I think\", one tool call")
                checks.near(plain["tok_s"], 8.8, what + ": tok/s is 11 tokens over 1.25 s")
                checks.near(plain["prefill_tok_s"], 14.0, what + ": prefill tok/s is 7 over 0.5 s")
                checks.near(plain["req_tok_s"], 11 / 1.75, what + ": the whole request")
                checks.near(plain["decode_ms"], 1250.0, what + ": decode_ms")
                checks.eq((plain["drafted"], plain["accepted"], plain["kept_per_pass"], plain["acceptance"]), (0, 0, None, None), what + ": no drafts, no kept a pass")
                checks.near(drafted["kept_per_pass"], 11 / 8, "the same with 3 of 5 drafts accepted: kept a pass is 11 over 8")
                checks.near(drafted["acceptance"], 0.6, "and acceptance is 3 over 5")
                checks.eq(drafted["sent_spec"], None, "the arm 0 sends no spec")
                checks.that("x_plain" in text and "8.80" in text and "14.0" in text, "the request line prints the numbers")
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "kept.json")
                argv = ["--port", str(fake.port), "--out", out, "--arms", "0", "--kinds", "chat", "--limit", "1", "--warmup", "0", "--prompts", prompts_path]
                code, text, err = _run(argv)
                checks.eq(code, 0, "a first run writes its result file")
                first = _load(out)
                sent = len(fake.engine.posts)
                code, text, err = _run(argv)
                checks.eq(code, 2, "a second run with the same --out is stopped")
                checks.that("holds the results of an earlier run" in err and "--overwrite" in err, "and says what to do")
                checks.eq(len(fake.engine.posts), sent, "nothing was sent")
                checks.eq(_load(out), first, "the first run's file is as it was")
                code, text, err = _run(argv + ["--overwrite"])
                checks.eq(code, 0, "with --overwrite the file is replaced")

        scenario("a completion exactly as the engine's unit test writes it; a result file is not replaced without --overwrite", fixture)

        def warm_prompts():
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "warmprompt.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1,2", "--kinds", "prose,chat,tool_call",
                                        "--limit", "1", "--warmup", "0", "--warm-prompt", "8", "--max-tokens-cap", "16", "--prompts", prompts_path])
                doc = _load(out)
                rows = doc["rows"]
                checks.eq((code, err), (0, ""), "a run with --warm-prompt ends well")
                posts = [p for p in fake.engine.posts if not _is_probe(p)]
                groups = ["prose_1", "chat_1", "tool_call_1/off", "tool_call_1/high"]
                checks.eq(len(posts), 4 * 3, "four prompts: one warm-up and two arms each")
                checks.eq(len(rows), 8, "eight measured rows: the warm-ups are not rows")
                at = 0
                for rid in groups:
                    warm, first, second = posts[at], posts[at + 1], posts[at + 2]
                    at += 3
                    checks.eq((warm["json"]["max_tokens"], warm["json"]["spec"]), (8, {"drafts": 2}), rid + ": a warm-up of 8 tokens in the last arm")
                    checks.eq((first["json"]["spec"], second["json"]["spec"]), ({"drafts": 1}, {"drafts": 2}), rid + ": then the arms 1 and 2")
                    checks.that(all(p["json"]["messages"] == first["json"]["messages"] for p in (warm, second)), rid + ": all three carry the prompt")
                    checks.that(warm["n"] < first["n"] < second["n"], rid + ": the warm-up went first")
                checks.eq([r["rid"] for r in rows], [rid for rid in groups for _ in (0, 1)], "the rows are the measured requests only")
                checks.eq(len([l for l in text.splitlines() if ROW_LINE.match(l)]), 8, "and their lines")
                checks.that("uncounted: 4 warm-up requests of up to 8 tokens, one before each request's arms (32 tokens)" in text, "the plan counts them")
                plan_text = _run(["--port", str(fake.port), "--out", out + "x", "--arms", "0", "--kinds", "chat", "--limit", "1",
                                  "--warm-prompt", "8", "--order", "arm", "--dry-run"])[1]
                checks.that("--warm-prompt is off in this order" in plan_text and "uncounted:" not in plan_text,
                            "--order arm says that --warm-prompt is off: " + [l for l in plan_text.splitlines() if l.startswith("order:")][0])

        scenario("--warm-prompt: an uncounted request before each request's arms", warm_prompts)

        def loading():
            # the fake binds its port and listens 0.8 s later. What a client sees before that differs by system:
            # a refused connection (Windows) or one that only completes once the port listens (macOS). --wait covers both.
            with _LateFake("spec", 7) as fake:
                out = os.path.join(tmp, "late.json")
                started = time.perf_counter()
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--kinds", "chat", "--limit", "1",
                                        "--warmup", "0", "--max-tokens-cap", "16", "--wait", "10", "--prompts", prompts_path])
                took = time.perf_counter() - started
                checks.eq((code, err), (0, ""), "with --wait the bench waits for an engine that starts listening late, then runs")
                checks.that(took >= 0.8, "it waited for the port to listen ({:.2f} s)".format(took))
                checks.eq(len(fake.engine.posts), 1, "one request reached the engine")
            with _Fake("spec", 7) as fake:
                code, text, err = _run(["--port", str(fake.port), "--out", os.path.join(tmp, "wait0.json"), "--arms", "0", "--kinds", "chat",
                                        "--limit", "1", "--warmup", "0", "--wait", "-1", "--prompts", prompts_path])
                checks.that(code == 2 and "--wait must be 0 or more" in err, "a negative --wait is refused")

        scenario("--wait: an engine that starts listening after the bench was started", loading)

        def wire():
            # the engine's reply on the wire, built the way respond() writes it, with a completion of 70 KB
            unit = units_of(load_prompts(prompts_path)[0], ["prose"], None)[0]
            body = build_body(unit, parse_arms("2")[0], 0.6, 512)
            sent = json.dumps(body, ensure_ascii=False).encode("utf-8")
            doc = json.loads(ENGINE_FIXTURE)
            doc["choices"][0]["message"]["content"] = "The answer. " * 6000
            text = json.dumps(doc, ensure_ascii=False)
            refusal = json.dumps({"error": {"message": "spec.drafts 7: above the 2 this process drafts a step (--mtp-drafts at load); "
                                                      "a request can only lower it", "type": "invalid_request_error"}})
            checks.that(len(text) > 70000, "the completion is {} bytes".format(len(text)))

            def reply(status, payload):
                data = payload.encode("utf-8")
                head = ("HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n"
                        "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, "
                        "anthropic-version\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n").format(status, len(data))
                return head.encode("ascii") + data

            for pieces in (1, 7):
                port, arrived = _wire_engine(reply("200 OK", text), pieces)
                status, raw, secs = Server("127.0.0.1", port, 5).call("POST", CHAT_PATH, body)
                checks.eq((status, raw), (200, text.encode("utf-8")), "the engine's HTTP/1.1 reply is read whole, sent in {} piece(s)".format(pieces))
                checks.eq(arrived[1], sent, "and the request body arrived as it was built")
                checks.eq(arrived[0].split(b"\r\n")[0], b"POST /v1/chat/completions HTTP/1.1", "the request line")
                lowered = arrived[0].lower()
                checks.that(b"content-type: application/json" in lowered and ("content-length: %d" % len(sent)).encode() in lowered,
                            "the two headers the engine reads")
            port, arrived = _wire_engine(reply("400 Bad Request", refusal))
            status, raw, secs = Server("127.0.0.1", port, 5).call("POST", CHAT_PATH, dict(body, spec={"drafts": 7}))
            checks.eq(status, 400, "a refusal on the wire: 400")
            checks.eq(error_message(status, raw), json.loads(refusal)["error"]["message"], "its message is read whole")
            checks.eq(re.search(r"above the (\d+) this process", error_message(status, raw)).group(1), "2", "and the probe's pattern finds the limit")

        scenario("the engine's reply on the wire: HTTP/1.1, Connection: close, a 70 KB body in pieces, a 400", wire)

        def unreachable():
            probe = socket.socket()
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
            probe.close()
            out = os.path.join(tmp, "none.json")
            code, text, err = _run(["--port", str(port), "--out", out, "--arms", "0", "--prompts", prompts_path])
            checks.eq(code, 2, "nothing listens on the port: exit code 2")
            checks.that("no answer from the server at 127.0.0.1:{} (GET /v1/kv/status): connection refused".format(port) in err,
                            "and the reason is said: " + err.strip())
            checks.that(not os.path.exists(out), "no result file")
            with _Fake("spec", 7) as fake:
                fake.engine.no_status = True
                code, text, err = _run(["--port", str(fake.port), "--out", out + "2", "--arms", "0", "--prompts", prompts_path])
                checks.eq(code, 2, "a server that does not answer the status path: exit code 2")
                checks.that("answered GET /v1/kv/status with HTTP 404" in err, "and the reason is said")
            return "   " + err.strip()

        scenario("no engine on the port; a server that is not the engine", unreachable)

        def faults():
            path = os.path.join(tmp, "faults.json")
            _write_prompts(path, [
                _item("f_ok", "[ok] a plain answer"),
                _item("f_500", "[fail-500] the engine fails on this one"),
                _item("f_garbage", "[garbage] the answer is not JSON"),
                _item("f_drop", "[drop] the engine closes the connection"),
                _item("f_usage", "[usage-timings] only the usage object carries the times"),
                _item("f_notimings", "[no-timings] neither timings nor seconds in the usage"),
                _item("f_badusage", "[bad-usage] the usage has no completion count"),
                _item("f_429", "[http-429] too many requests"),
                _item("f_empty", "[empty] the model produces nothing"),
                _item("f_nan", "[nan-count] the completion count is NaN"),
                _item("f_inf", "[inf-time] the decode time is Infinity"),
            ])
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "faults_out.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", path,
                                        "--max-tokens-cap", "24", "--warmup", "0", "--max-failures", "10"])
                doc = _load(out)
                rows = {r["pid"]: r for r in doc["rows"]}
                checks.eq((code, err), (1, ""), "a run in which requests failed ends with exit code 1")
                checks.eq(rows["f_ok"]["error"], None, "a plain answer measures")
                checks.that("HTTP 500: request" in rows["f_500"]["error"] and "simulated failure" in rows["f_500"]["error"],
                            "a 500 is kept with the engine's message")
                checks.eq(rows["f_garbage"]["error"], "the answer is not a JSON object", "an answer that is not JSON")
                checks.eq(rows["f_drop"]["error"], "the connection was closed before an answer arrived (RemoteDisconnected)",
                          "a connection that is closed")
                checks.eq(rows["f_notimings"]["error"], "the answer has no timings.prefill_ms or timings.decode_ms", "no timings")
                checks.eq(rows["f_badusage"]["error"], "the answer has no usage.prompt_tokens or usage.completion_tokens", "no completion count")
                checks.that(rows["f_429"]["error"].startswith("HTTP 429: the engine is busy"), "a 429 is kept")
                checks.eq(rows["f_empty"]["error"], "the model produced no token (the answer was empty)", "an empty answer")
                checks.eq(rows["f_nan"]["error"], "the answer has no usage.prompt_tokens or usage.completion_tokens",
                          "a count of NaN reads as no count: the request is reported as failed")
                checks.eq(rows["f_nan"]["completion_tokens"], None, "and nothing of it is kept in the row")
                checks.eq(rows["f_inf"]["error"], "the answer has no timings.prefill_ms or timings.decode_ms",
                          "a decode time of Infinity reads as no time: the request is reported as failed")
                checks.eq(rows["f_inf"]["decode_ms"], None, "and nothing of it is kept either")
                with open(out, "r", encoding="utf-8") as handle:
                    written = handle.read()
                checks.that("NaN" not in written and "Infinity" not in written, "the result file holds no NaN and no Infinity")
                checks.that(all(r["tok_s"] is None for pid, r in rows.items() if pid != "f_ok" and pid != "f_usage"),
                            "a failed request has no speed")
                payload = json.loads([p for p in fake.engine.posts if _tag(p) == "usage-timings"][0]["text"])
                usage = payload["usage"]
                checks.near(rows["f_usage"]["tok_s"], usage["completion_tokens"] / usage["decode_seconds"],
                            "the seconds of the usage object stand in for a missing timings: tok/s")
                checks.near(rows["f_usage"]["req_tok_s"], usage["completion_tokens"] / (usage["decode_seconds"] + usage["prefill_seconds"]),
                            "and for the whole request")
                checks.eq((rows["f_usage"]["drafted"], rows["f_usage"]["kept_per_pass"]), (None, None), "no counters without timings")
                kind = [s for s in doc["summary"]["by_kind"] if s["effort"] is None][0]
                checks.eq((kind["n"], kind["errors"], kind["requests"]), (2, 9, 11), "the summary counts two answers and nine failures")
                checks.that("11 requests: 2 ran as asked, 0 fell back (counted, not averaged), 9 failed" in text, "the end of the output counts them")
                _check_table(checks, text, doc)
            path2 = os.path.join(tmp, "failrun.json")
            _write_prompts(path2, [_item("g_fail1", "[fail-500] one"), _item("g_fail2", "[fail-500] two"),
                                   _item("g_fail3", "[fail-500] three"), _item("g_ok", "[ok] never sent")])
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "failrun_out.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", path2, "--max-failures", "2",
                                        "--max-tokens-cap", "8", "--warmup", "0"])
                doc = _load(out)
                checks.eq(code, 3, "stopped after two failures in a row: exit code 3")
                checks.eq([r["pid"] for r in doc["rows"]], ["g_fail1", "g_fail2"], "the third request was not sent")
                checks.that("2 requests failed in a row (the limit is 2)" in doc["stop"] and doc["stop"] in text, "the output says why it stopped")
                checks.that(doc["table"] in text and doc["summary"]["by_kind"], "the table is printed and kept for what was measured")
                checks.that(len(fake.engine.posts) == 2, "two requests reached the engine")
            path3 = os.path.join(tmp, "sleep.json")
            _write_prompts(path3, [_item("t_sleep", "[sleep-1] the engine takes a second"), _item("t_ok", "[ok] the one after")])
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "sleep_out.json")
                started = time.perf_counter()
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", path3, "--timeout", "0.3",
                                        "--max-tokens-cap", "8", "--warmup", "0"])
                took = time.perf_counter() - started
                rows = _load(out)["rows"]
                checks.eq(code, 1, "a timed-out request: the run goes on and ends with exit code 1")
                checks.eq(rows[0]["error"], "timed out: no answer for 0.3 s", "the first request timed out")
                checks.eq(rows[1]["error"], None, "the request after it measures")
                checks.that(took >= 0.9, "the bench waited for the engine to go idle after the timeout ({:.2f} s)".format(took))
                checks.that("waiting until it is idle" in text, "and says so")
                checks.eq(len(fake.engine.posts), 2, "the timed-out request was not sent again")
            path4 = os.path.join(tmp, "warm500.json")
            _write_prompts(path4, [_item("w_fail", "[fail-500] the warm-up request fails", 16), _item("w_ok", "[ok] the one after", 16)])
            with _Fake("spec", 7) as fake:
                fake.engine.busy_after_5xx = 0.3        # after the 500 the engine says it is busy for 0.3 s more
                out = os.path.join(tmp, "warm500_out.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", path4])
                doc = _load(out)
                sent = [p for p in fake.engine.posts if not _is_probe(p)]
                checks.eq((code, err), (1, ""), "a warm-up answered with a 500 does not stop the run")
                checks.eq(len(doc["rows"]), 2, "the two measured requests are the rows; the warm-up is not one")
                checks.eq([(_tag(p), p["status"]) for p in sent], [("fail-500", 500), ("fail-500", 500), ("ok", 200)],
                          "the warm-up on the first prompt, then the two measured requests, each once")
                checks.that("warm-up for w_fail: HTTP 500: request 1: failed: simulated failure" in text, "the output names the failed warm-up")
                checks.that("the engine may still be busy with the request that failed: waiting until it is idle" in text,
                            "and says that it waits for an idle engine before it goes on")
                checks.that(fake.engine.idle_at and sent[1]["t"] >= fake.engine.idle_at[0],
                            "the request after the failed warm-up went in after the engine said it was idle")

        scenario("failed requests: 500, a closed connection, no JSON, no timings, a 429, an empty answer, NaN and Infinity; a warm-up answered with a 500; stopping after failures in a row; a timeout", faults)

        def arguments():
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "never.json")
                bad = [(["--arms", "8"], "0 to 7"), (["--arms", "x"], "cannot read"), (["--arms", ","], "at least one arm"),
                       (["--kinds", "nope"], "not one of"), (["--max-tokens-cap", "0"], "1 or more"), (["--repeat", "0"], "1 or more"),
                       (["--timeout", "0"], "above 0"), (["--limit", "0"], "1 or more"), (["--max-failures", "0"], "1 or more"),
                       (["--dump-body", "nope"], "no request is named"), (["--port", "70000"], "1 to 65535")]
                for argv, words in bad:
                    code, text, err = _run(argv + ["--port", str(fake.port)] if "--port" not in argv else argv + ["--out", out, "--prompts", prompts_path])
                    checks.that(code == 2 and words in err, "the arguments {} are refused: {}".format(" ".join(argv), err.strip()))
                checks.eq((fake.engine.posts, fake.engine.gets), ([], []), "a refused command sends nothing")
                checks.that(not os.path.exists(out), "and writes no result file")
                broken = os.path.join(tmp, "broken.json")
                for items, words in [
                    ([_item("a", "x"), _item("a", "y")], "used twice"),
                    ([_item("b", "x", kind="sonnet")], "not one of"),
                    ([_item("c", "x", reasoning_effort="medium")], "must be off, low, high, xhigh"),
                    ([_item("d", "x", max_tokens=0)], "at least 1"),
                    ([_item("e", "caf\u00e9")], "not ASCII"),
                    ([_item("f", "x", tools={"a": 1})], "null or an array"),
                    ([{"id": "g", "kind": "chat", "messages": []}], "non-empty array"),
                    ([{"id": "h", "kind": "chat", "messages": [{"role": "robot", "content": "x"}]}], "role among"),
                    ([_item("i", "x", seed=1.5)], "whole number"),
                    ([_item("j", "x", seed=float("nan"))], "whole number"),
                    ([_item("k", "x", seed=float("inf"))], "whole number"),
                ]:
                    _write_prompts(broken, items)
                    code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", broken])
                    checks.that(code == 2 and words in err, "a prompts file is refused ({}): {}".format(words, err.strip()))
                with open(broken, "w", encoding="utf-8") as handle:
                    handle.write("{not json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", broken])
                checks.that(code == 2 and "is not JSON" in err, "a file that is not JSON")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--prompts", broken + ".missing"])
                checks.that(code == 2 and "cannot read the prompts file" in err, "a file that is not there")
                checks.eq((fake.engine.posts, fake.engine.gets), ([], []), "a refused prompts file sends nothing")

        scenario("arguments and prompts files that cannot be used", arguments)

        def planning():
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "plan.json")
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "1,2,7", "--dry-run", "--prompts", prompts_path])
                checks.eq((code, err), (0, ""), "a dry run ends well")
                checks.that("plan: 72 requests, at most 27648 completion tokens" in text and "dry run: nothing was sent" in text,
                            "the dry run prints the plan and sends nothing")
                checks.that("At 50 tok/s the decode alone is about 553 s; at 20 tok/s, the slow case, about 1382 s" in text,
                            "the plan estimates the decode at 50 tok/s and at 20 tok/s, the slow case")
                checks.that("1 = spec.drafts 1 a step | 2 = spec.drafts 2 a step | 7 = spec.drafts 7 a step" in text, "the arms are named")
                checks.that("3 prose, 3 thinking, 3 chat, 3 code, 3 json, 6 tool_call, 3 agent_edit" in text, "the requests of a pass, by kind")
                checks.eq((fake.engine.posts, fake.engine.gets), ([], []), "nothing reached the engine")
                checks.that(not os.path.exists(out), "and no result file is written")
                code, text, err = _run(["--port", str(fake.port), "--out", out + "2", "--arms", "0,off", "--kinds", "tool_call,prose",
                                        "--limit", "1", "--warmup", "0", "--max-tokens-cap", "9", "--presence", "0", "--prompts", prompts_path])
                doc = _load(out + "2")
                checks.eq([(r["rid"], r["arm"]) for r in doc["rows"]],
                          [("prose_1", "0"), ("prose_1", "off"), ("tool_call_1/off", "0"), ("tool_call_1/off", "off"),
                           ("tool_call_1/high", "0"), ("tool_call_1/high", "off")],
                          "--kinds and --limit: one prompt of each kind, in the order of the file, both arms back to back")
                _check_rows(checks, doc, fake.engine, prompts_path, 0.6, 9, 0.0, skip=0)
                checks.eq(doc["request"]["presence_penalty"], 0.0, "the JSON file names the presence penalty that was sent")

        scenario("--dry-run; --kinds with --limit; --presence", planning)

        def bodies():
            with _Fake("spec", 7) as fake:
                code, text, err = _run(["--dump-body", "chat_2", "--arms", "2", "--prompts", prompts_path])
                checks.eq((code, err), (0, ""), "--dump-body ends well")
                checks.eq(text.count("\n"), 1, "one body for one arm")
                body = json.loads(text)
                with open(prompts_path, "r", encoding="utf-8") as handle:
                    source = {p["id"]: p for p in json.load(handle)["prompts"]}
                checks.eq(body, {"model": MODEL_ID, "messages": source["chat_2"]["messages"], "reasoning_effort": "off",
                                 "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 256, "seed": source["chat_2"]["seed"],
                                 "stream": False, "spec": {"drafts": 2}}, "the body of chat_2 in arm 2")
                code, text, err = _run(["--dump-body", "tool_call_1/high", "--arms", "0", "--prompts", prompts_path])
                body = json.loads(text)
                checks.eq((len(text.strip().splitlines()), "tools" in body, body["reasoning_effort"], "spec" in body),
                          (1, True, "high", False), "the body of tool_call_1/high in arm 0: tools, effort high, no spec")
                checks.eq([t["function"]["name"] for t in body["tools"]], ["get_weather"], "the prompt's tools")
                code, text, err = _run(["--dump-body", "agent_edit_1", "--arms", "off", "--max-tokens-cap", "100", "--prompts", prompts_path])
                body = json.loads(text)
                checks.eq((body["mtp"], "spec" in body, body["max_tokens"], body["reasoning_effort"]), (False, False, 100, "high"),
                          "the body of agent_edit_1 in the arm off, capped")
                checks.that(len(text) > 20000, "the long prompt goes out whole")
                checks.eq((fake.engine.posts, fake.engine.gets), ([], []), "--dump-body sends nothing")
                code, text, err = _run(["--dump-body", "tool_call_2", "--arms", "1", "--prompts", prompts_path])
                checks.eq([json.loads(l)["reasoning_effort"] for l in text.strip().splitlines()], ["off", "high"],
                          "a prompt with two efforts gives two bodies")

        scenario("--dump-body: the exact bodies", bodies)

        def prompts_file():
            with open(prompts_path, "r", encoding="utf-8") as handle:
                raw = handle.read()
            data = json.loads(raw)
            items = data["prompts"]
            checks.eq(raw.isascii(), True, "prompts.json is ASCII")
            checks.eq(data["kinds"], KINDS, "the seven kinds, in their order")
            counts = {}
            for p in items:
                counts[p["kind"]] = counts.get(p["kind"], 0) + 1
            checks.eq(counts, {k: 3 for k in KINDS}, "three prompts in every kind")
            checks.eq(len({p["id"] for p in items}), 21, "every id is its own")
            checks.eq(len({p["seed"] for p in items}), 21, "every seed is its own")
            want_effort = {"prose": "off", "thinking": "high", "chat": "off", "code": "off", "json": "off", "tool_call": ["off", "high"], "agent_edit": "high"}
            want_max = {"prose": 512, "thinking": 512, "chat": 256, "code": 512, "json": 256, "tool_call": 256, "agent_edit": 512}
            fields = ["id", "kind", "note", "reasoning_effort", "max_tokens", "tools", "words", "seed", "messages"]
            for p in items:
                where = p["id"]
                checks.eq(sorted(p), sorted(fields), where + ": its fields")
                checks.that(p["id"].startswith(p["kind"] + "_"), where + ": the id names its kind")
                checks.eq(p["reasoning_effort"], want_effort[p["kind"]], where + ": the reasoning effort")
                checks.eq(p["max_tokens"], want_max[p["kind"]], where + ": max_tokens")
                checks.eq(bool(p["tools"]), p["kind"] == "tool_call", where + ": tools go with the tool_call kind only")
                checks.eq(p["messages"][-1]["role"], "user", where + ": it ends with a user message")
                checks.that(all(m["role"] in ("system", "user", "assistant") and isinstance(m["content"], str) and m["content"].strip()
                                for m in p["messages"]), where + ": every message is text with a role the engine renders")
                checks.eq(p["words"], sum(len(m["content"].split()) for m in p["messages"]), where + ": words counts the messages")
                checks.that(isinstance(p["seed"], int) and not isinstance(p["seed"], bool) and 1 <= p["seed"] < 2 ** 31,
                            where + ": the seed is an integer the engine reads")
                if p["kind"] == "tool_call":
                    checks.that(1 <= len(p["tools"]) <= 2, where + ": one or two tools")
                    for t in p["tools"]:
                        checks.eq((t["type"], sorted(t["function"])), ("function", ["description", "name", "parameters"]),
                                  where + ": the OpenAI shape of a tool")
                        checks.eq(t["function"]["parameters"].get("type"), "object", where + ": the parameters are an object schema")
                if p["kind"] == "agent_edit":
                    checks.that(3000 <= p["words"] <= 5000, "{}: {} words, inside the 3,000 to 5,000 asked".format(where, p["words"]))
                    body = p["messages"][-1]["content"]
                    fence = {"agent_edit_1": "```python", "agent_edit_2": "```rust", "agent_edit_3": "```js"}[where]
                    checks.eq(body.count(fence), 1, where + ": one source file in a code fence")
            return "   agent_edit prompts: " + ", ".join("{} {} words".format(p["id"], p["words"]) for p in items if p["kind"] == "agent_edit")

        scenario("prompts.json itself", prompts_file)

        def busy():
            with _Fake("spec", 7) as fake:
                fake.engine.busy = True
                threading.Timer(0.8, lambda: setattr(fake.engine, "busy", False)).start()
                out = os.path.join(tmp, "busy.json")
                started = time.perf_counter()
                code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--kinds", "chat", "--limit", "1",
                                        "--warmup", "0", "--max-tokens-cap", "8", "--prompts", prompts_path])
                checks.eq((code, err), (0, ""), "a busy engine is waited for, then the bench runs")
                checks.that("the engine is busy with a request of someone else: waiting until it is idle" in text, "and says so")
                checks.that(time.perf_counter() - started >= 0.8, "it really waited ({:.2f} s)".format(time.perf_counter() - started))
                checks.eq(len(fake.engine.posts), 1, "one request reached the engine, after the wait")

        scenario("an engine that is busy when the bench starts", busy)

        def interrupted():
            with _Fake("spec", 7) as fake:
                out = os.path.join(tmp, "interrupt.json")
                real = measure
                seen = [0]

                def third_raises(*pos, **key):
                    seen[0] += 1
                    if seen[0] == 3:
                        raise KeyboardInterrupt
                    return real(*pos, **key)

                globals()["measure"] = third_raises
                try:
                    code, text, err = _run(["--port", str(fake.port), "--out", out, "--arms", "0", "--kinds", "chat",
                                            "--warmup", "0", "--max-tokens-cap", "8", "--prompts", prompts_path])
                finally:
                    globals()["measure"] = real
                doc = _load(out)
                checks.eq(code, 130, "Ctrl+C ends the run with exit code 130")
                checks.eq(len(doc["rows"]), 2, "the two requests measured before it are kept")
                checks.eq(doc["stop"], "interrupted from the keyboard", "the JSON file says why the run ended")
                checks.that(doc["table"] in text and "written: " + out in text, "the table is printed and the file is written")
                checks.eq(doc["summary"]["by_kind"][0]["n"], 2, "the means are over the two requests")

        scenario("Ctrl+C in the middle of a run", interrupted)

        failed = checks.failed
        for text in shown:
            say("")
            say(text)
        say("")
        say("checked: the request bodies (messages, tools, effort, sampling, max_tokens, seed, spec, mtp, nothing else); every number of "
            "every row against the answer the engine gave; the means of the table against a second computation; the table text; the "
            "probes of the spec field, the 400 fallback, and a 400 that is not about the field; counts of NaN and Infinity, failed "
            "requests, a warm-up answered with a 500, timeouts and stopping; the arguments; the plan; prompts.json itself.")
        if failed:
            say("SELFTEST FAILED: {} of {} checks, in {} scenarios:".format(len(failed), checks.total, count[0]))
            for what in failed[:40]:
                say("   " + what)
            return 1
        say("SELFTEST OK: {} checks in {} scenarios (Python {}, {}).".format(checks.total, count[0], platform.python_version(), platform.system()))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
