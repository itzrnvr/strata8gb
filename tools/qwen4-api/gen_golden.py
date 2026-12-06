#!/usr/bin/env python3
"""Reference prompts of the model's chat template for the unit tests of the API module (src/qwen4_api.rs).

Runs docs/qwen4-chat-template.jinja with Jinja the way the reference implementation does (trim_blocks and lstrip_blocks
on, `raise_exception` defined, Jinja's own `tojson`) on fixed conversations, and writes
tests/fixtures/qwen4_api/golden.json: for every case the messages, the tools, the settings, and the rendered prompt
(or the error the template raises). The Rust code must reproduce every prompt byte for byte.

usage: python3 tools/qwen4-api/gen_golden.py          (needs Jinja2)
"""
import json
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
import pathlib

root = pathlib.Path(__file__).resolve().parents[2]
source = (root / "docs" / "qwen4-chat-template.jinja").read_text(encoding="utf-8")


def raise_exception(message):
    raise Exception(message)



class GenerationExtension(Extension):
    """The template's `{% generation %}...{% endgeneration %}` tag marks the assistant's own tokens for the training
    loss mask (the reference implementation's AssistantTracker). Rendering it is the plain body."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)                                                   # the tag itself
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.add_extension(GenerationExtension)
env.globals["raise_exception"] = raise_exception
template = env.from_string(source)

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city (today & <tomorrow>).", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
                                     "opts": {"type": "object", "properties": {"a": {"type": "string"}}}}, "required": ["city"]}}}
BARE = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}
CALL_A = {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "metric": True, "opts": {"a": "x<y"}}}}
CALL_B = {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Zürich & <co>", "q": ""}}}
CALL_EMPTY = {"id": "call_e", "type": "function", "function": {"name": "ping", "arguments": {}}}

cases = [
    ("plain-off", {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], "tools": None, "add_generation_prompt": True},
     {"reasoning_effort": "off"}),
    ("plain-high", {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], "tools": None, "add_generation_prompt": True},
     {"reasoning_effort": "high"}),
    ("plain-default", {"messages": [{"role": "user", "content": "Hi"}], "tools": None, "add_generation_prompt": True}, {}),
    ("tools-off", {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER], "add_generation_prompt": True},
     {"reasoning_effort": "off"}),
    ("tools-high", {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER, BARE], "add_generation_prompt": True},
     {"reasoning_effort": "high"}),
    ("tool-turns", {"messages": [
        {"role": "user", "content": "Weather in Paris and Zürich?"},
        {"role": "assistant", "content": "", "tool_calls": [CALL_A, CALL_B]},
        {"role": "tool", "tool_call_id": "call_b", "content": "{\"ok\": true, \"t\": 21}"},
        {"role": "tool", "tool_call_id": "call_a", "content": "text result 'quoted'"},
        {"role": "assistant", "content": "It is 21 degrees."},
        {"role": "user", "content": "Thanks"}], "tools": [WEATHER], "add_generation_prompt": True}, {"reasoning_effort": "off"}),
    ("tool-unsorted", {"messages": [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": None, "tool_calls": [CALL_EMPTY]},
        {"role": "tool", "tool_call_id": "call_x", "content": "one"},
        {"role": "tool", "tool_call_id": "call_y", "content": "two"}], "tools": [BARE], "add_generation_prompt": True}, {"reasoning_effort": "off"}),
    ("reasoning-replay", {"messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "I think <deeply> about 'this'", "content": "A1"},
        {"role": "user", "content": "Q2"}], "tools": None, "add_generation_prompt": True}, {"reasoning_effort": "high"}),
    ("reasoning-replay-off", {"messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "I think about it", "content": "A1"},
        {"role": "user", "content": "Q2"}], "tools": None, "add_generation_prompt": True}, {"reasoning_effort": "off"}),
    ("reasoning-preserve-false", {"messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "r1", "content": "A1"},
        {"role": "user", "content": "Q2"}], "tools": None, "add_generation_prompt": True}, {"reasoning_effort": "high", "preserve_thinking": False}),
    ("reasoning-preserve-false-kept", {"messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "r1", "content": "", "tool_calls": [CALL_EMPTY]},
        {"role": "tool", "tool_call_id": "call_e", "content": "pong"}], "tools": [BARE], "add_generation_prompt": True}, {"reasoning_effort": "high", "preserve_thinking": False}),
    ("blocks-and-developer", {"messages": [
        {"role": "developer", "content": [{"type": "text", "text": "Dev rule"}]},
        {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": " again"}]}], "tools": None, "add_generation_prompt": True},
     {"enable_thinking": True}),
    # tojson beyond ASCII, content that is not a string, reasoning blocks, a call without the function wrapper
    ("tool-nonascii", {"messages": [{"role": "user", "content": "Hi"}], "tools": [
        {"type": "function", "function": {"name": "grüße", "description": "Ünïcode 中文 😀 & <x>", "parameters": {"type": "object", "properties": {}}}}],
        "add_generation_prompt": True}, {"reasoning_effort": "off"}),
    ("content-not-a-string", {"messages": [{"role": "user", "content": 42}], "tools": None, "add_generation_prompt": True}, {"reasoning_effort": "off"}),
    ("reasoning-blocks", {"messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": [{"type": "text", "text": "one "}, {"type": "summary", "text": "two"}, " three"], "content": "A1"}],
        "tools": None, "add_generation_prompt": True}, {"reasoning_effort": "high"}),
    ("tool-call-flat", {"messages": [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "ping", "arguments": {"n": 2}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "pong"}], "tools": [BARE], "add_generation_prompt": True}, {"reasoning_effort": "off"}),
]
errors = [
    ("conflict-on", {"messages": [{"role": "user", "content": "Hi"}], "tools": None, "add_generation_prompt": True}, {"enable_thinking": True, "reasoning_effort": "off"}),
    ("conflict-off", {"messages": [{"role": "user", "content": "Hi"}], "tools": None, "add_generation_prompt": True}, {"enable_thinking": False, "reasoning_effort": "high"}),
    ("bad-effort", {"messages": [{"role": "user", "content": "Hi"}], "tools": None, "add_generation_prompt": True}, {"reasoning_effort": "medium"}),
    ("bad-role", {"messages": [{"role": "robot", "content": "Hi"}], "tools": None, "add_generation_prompt": True}, {}),
    ("bad-arguments", {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "ping", "arguments": "not-a-dict"}}]}], "tools": [BARE], "add_generation_prompt": True}, {}),
    ("bad-content-part", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "file", "file": "x"}]}],
        "tools": None, "add_generation_prompt": True}, {}),
]

# Random cases: the template is the authority, so 60 deterministic conversations cover the combinations the hand-written
# cases do not (reasoning arrays, image parts, -not- a string content, calls whose ids do not resolve, preserve_thinking,
# no tools). A random case that the template rejects is kept as an error case: the Rust code must raise the same message.
import random  # noqa: E402

rng = random.Random(20261206)
TOOL_POOL = [
    WEATHER,
    BARE,
    {"type": "function", "function": {"name": "grüße", "description": "Ünïcode 中文 😀 & <x>", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}},
]


def rand_content(rng):
    k = rng.randrange(5)
    if k == 0:
        return rng.choice(["Hi", "Hello\nworld", "Zürich & <co>", ""])
    if k == 1:
        return [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    if k == 2:
        return [{"type": "text", "text": "Look "}, {"type": "image", "source": {"type": "base64", "data": "x"}}]
    if k == 3:
        return [{"type": "text", "text": "lead"}, "tail"]
    return rng.choice([42, True, {"a": 1}])


def rand_messages(rng):
    msgs = []
    for _ in range(rng.randrange(1, 6)):
        role = rng.choice(["user", "user", "assistant", "assistant", "system", "developer", "tool", "tool"])
        if role in ("system", "developer", "user"):
            msgs.append({"role": role, "content": rand_content(rng)})
        elif role == "assistant":
            m = {"role": "assistant", "content": rng.choice(["", "ok", None])}
            r = rng.random()
            if r < 0.4:
                m["reasoning_content"] = rng.choice(["r", "r <x> & 'q'", ["t1", {"type": "summary", "text": "s2"}], 7])
            elif r < 0.5:
                m["reasoning"] = rng.choice(["rr", ["x"], None])
            if rng.random() < 0.5:
                calls = []
                for c in range(rng.randrange(1, 3)):
                    calls.append({"id": "c%d" % c, "type": "function", "function": {
                        "name": rng.choice(["ping", "get_weather"]),
                        "arguments": {"city": rng.choice(["Paris", "Zürich & <co>"]), "n": rng.randrange(5),
                                      "ok": rng.choice([True, False]), "opt": {"a": rng.randrange(3)}}}})
                m["tool_calls"] = calls
            msgs.append(m)
        else:
            m = {"role": "tool", "content": rng.choice(["res", '{"ok": true}', [{"type": "text", "text": "part"}], None])}
            if rng.random() < 0.9:
                m["tool_call_id"] = rng.choice(["c0", "c1", "nope"])
            msgs.append(m)
    return msgs


for i in range(60):
    tools = rng.choice([None, None, [BARE], [WEATHER], [WEATHER, BARE], TOOL_POOL])
    settings = {}
    if rng.random() < 0.6:
        settings["reasoning_effort"] = rng.choice(["xhigh", "high", "low", "off"])
    if rng.random() < 0.3:
        settings["enable_thinking"] = rng.choice([True, False])
    if rng.random() < 0.3:
        settings["preserve_thinking"] = rng.choice([True, False])
    cases.append(("random-%02d" % i, {"messages": rand_messages(rng), "tools": tools, "add_generation_prompt": True}, settings))

out = []
for name, args, kwargs in cases:
    item = {"name": name, "messages": args["messages"], "tools": args["tools"], "add_generation_prompt": args["add_generation_prompt"], "settings": kwargs}
    try:
        item["prompt"] = template.render(**args, **kwargs)
    except Exception as e:  # a random case may hit one of the template's errors: keep its message
        item["error"] = str(e)
    out.append(item)
for name, args, kwargs in errors:
    item = {"name": name, "messages": args["messages"], "tools": args["tools"], "add_generation_prompt": args["add_generation_prompt"], "settings": kwargs}
    try:
        template.render(**args, **kwargs)
        item["error"] = None
    except Exception as e:  # the template's own message
        item["error"] = str(e)
    out.append(item)

dest = root / "tests" / "fixtures" / "qwen4_api" / "golden.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("golden.json:", len(out), "cases ->", dest.relative_to(root))
for item in out:
    tag = "error" if item.get("error") else "%d chars" % len(item["prompt"])
    print("  %-30s %s" % (item["name"], tag if not item.get("error") else item["error"][:70]))
