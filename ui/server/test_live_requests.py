#!/usr/bin/env python3
"""Unit tests for the proxy-side live-request registry in ui/server/proxy.py.

Run from ui/server:

    python3 -m unittest test_live_requests -v

Importing proxy.py is side-effect free (the server and its threads start only under
`if __name__ == "__main__":`), so these tests load it by path like test_proxy.py does
and drive the registry with a fake clock (`now=` on every method). No socket, engine
process or server is started.
"""
import importlib.util
import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_proxy():
    key = "strata_proxy_live_test"
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, "proxy.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


proxy = _load_proxy()


class TestSseEstimate(unittest.TestCase):
    def test_openai_chat_chunk(self):
        line = (b'data: {"id":"c1","object":"chat.completion.chunk",'
                b'"choices":[{"index":0,"delta":{"content":"Hello world"},"finish_reason":null}]}\n')
        self.assertEqual(proxy._sse_text_estimate(line), len("Hello world") // 4)

    def test_openai_reasoning_and_completion_text(self):
        chunk = {"choices": [{"delta": {"reasoning_content": "thinking aloud"}}]}
        self.assertEqual(proxy._sse_text_estimate("data: " + json.dumps(chunk)),
                         len("thinking aloud") // 4)
        comp = {"choices": [{"text": "plain completion text"}]}
        self.assertEqual(proxy._sse_text_estimate(json.dumps(comp)),
                         len("plain completion text") // 4)

    def test_anthropic_content_block_delta(self):
        line = ('data: {"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"Hello world"}}')
        self.assertEqual(proxy._sse_text_estimate(line), len("Hello world") // 4)

    def test_non_text_lines_estimate_zero(self):
        self.assertEqual(proxy._sse_text_estimate(b""), 0)
        self.assertEqual(proxy._sse_text_estimate(b": ping\n"), 0)
        self.assertEqual(proxy._sse_text_estimate(b"event: message_delta\n"), 0)
        self.assertEqual(proxy._sse_text_estimate(b"data: [DONE]\n"), 0)
        self.assertEqual(proxy._sse_text_estimate(b"data: not json\n"), 0)
        stop = 'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}'
        self.assertEqual(proxy._sse_text_estimate(stop), 0)


class TestPromptEstimate(unittest.TestCase):
    def test_messages_match_counters(self):
        j = {"messages": [{"role": "user", "content": "abcd"}, {"role": "user", "content": "abcdefgh"}]}
        toks, chars = proxy._prompt_estimate(j)
        self.assertEqual((toks, chars), (1 + 2, 4 + 8))

    def test_prompt_string_and_empty(self):
        self.assertEqual(proxy._prompt_estimate({"prompt": "abcdefgh"}), (2, 8))
        self.assertEqual(proxy._prompt_estimate({}), (0, 0))
        self.assertEqual(proxy._prompt_estimate(None), (0, 0))


class TestUsageParsing(unittest.TestCase):
    def test_completion_and_output_tokens(self):
        self.assertEqual(proxy._usage_completion_tokens(b'{"usage":{"completion_tokens":42}}'), 42)
        self.assertEqual(proxy._usage_completion_tokens('{"usage":{"output_tokens":7}}'), 7)
        self.assertEqual(proxy._usage_completion_tokens(b'{"choices":[]}'), None)
        self.assertEqual(proxy._usage_completion_tokens(b'not json'), None)


class TestLiveRequests(unittest.TestCase):
    def setUp(self):
        self.reg = proxy.LiveRequests()

    def test_prefill_to_decode_sets_first_token_s(self):
        rid = self.reg.start("/v1/chat/completions", 100, 400, True, now=10.0)
        snap = self.reg.snapshot(now=11.0)
        self.assertEqual(snap["active"]["state"], "prefill")
        self.assertIsNone(snap["active"]["first_token_s"])
        self.assertEqual(snap["active"]["elapsed_s"], 1.0)
        self.assertTrue(self.reg.note_chunk(rid, 3, now=12.5))
        active = self.reg.snapshot(now=20.0)["active"]
        self.assertEqual(active["state"], "decode")
        self.assertEqual(active["first_token_s"], 2.5)
        self.assertEqual(active["elapsed_s"], 10.0)
        self.assertEqual(active["gen_tokens_est"], 3)
        self.assertTrue(self.reg.note_chunk(rid, 2, now=13.0))  # first_token_at unchanged
        active = self.reg.snapshot(now=20.0)["active"]
        self.assertEqual(active["first_token_s"], 2.5)
        self.assertEqual(active["gen_tokens_est"], 5)

    def test_envelope_chunk_keeps_prefill(self):
        rid = self.reg.start("/v1/messages", 100, 400, True, now=10.0)
        self.assertTrue(self.reg.note_chunk(rid, 0, now=19.0))  # SSE envelope: no token text
        active = self.reg.snapshot(now=20.0)["active"]
        self.assertEqual(active["state"], "prefill")
        self.assertIsNone(active["first_token_s"])
        self.assertEqual(active["gen_tokens_est"], 0)

    def test_completion_moves_to_recent_and_clears_active(self):
        rid = self.reg.start("/v1/messages", 10, 40, False, now=0.0)
        self.reg.note_chunk(rid, 4, now=2.0)
        done = self.reg.finish(rid, http_status=200, now=8.0)
        self.assertEqual(done["state"], "completed")
        self.assertEqual(done["wall_s"], 8.0)
        self.assertEqual(done["first_token_s"], 2.0)
        snap = self.reg.snapshot(now=100.0)
        self.assertIsNone(snap["active"])
        self.assertEqual(snap["queued"], [])
        self.assertEqual([r["id"] for r in snap["recent"]], [rid])
        self.assertEqual(snap["recent"][0]["elapsed_s"], 8.0)  # frozen at completion
        self.assertIsNone(self.reg.finish(rid, http_status=200, now=9.0))  # idempotent

    def test_queued_second_promotes_after_first_completes(self):
        a = self.reg.start("/v1/chat/completions", 1, 4, False, now=0.0)
        b = self.reg.start("/v1/chat/completions", 2, 8, False, now=1.0)
        snap = self.reg.snapshot(now=2.0)
        self.assertEqual(snap["active"]["id"], a)
        self.assertEqual([r["id"] for r in snap["queued"]], [b])
        self.assertEqual(snap["queued"][0]["state"], "queued")
        self.reg.finish(a, http_status=200, now=5.0)
        snap = self.reg.snapshot(now=6.0)
        self.assertEqual(snap["active"]["id"], b)
        self.assertEqual(snap["active"]["state"], "prefill")
        self.assertEqual(snap["queued"], [])

    def test_non_stream_completion_parses_usage(self):
        rid = self.reg.start("/v1/completions", 8, 32, False, now=0.0)
        body = b'{"choices":[{"text":"hi"}],"usage":{"completion_tokens":42,"prompt_tokens":8}}'
        done = self.reg.finish(rid, http_status=200,
                               completion_tokens=proxy._usage_completion_tokens(body), now=3.0)
        self.assertEqual(done["gen_tokens_est"], 42)
        self.assertEqual(done["completion_tokens_est"], 42)
        self.assertEqual(done["first_token_s"], 3.0)  # buffered: filled at completion

    def test_error_finish_records_status_and_text(self):
        rid = self.reg.start("/v1/chat/completions", 1, 4, True, now=0.0)
        done = self.reg.finish(rid, http_status=502, error="engine unreachable", now=1.0)
        self.assertEqual(done["state"], "error")
        self.assertEqual(done["http_status"], 502)
        self.assertEqual(done["error"], "engine unreachable")
        rid2 = self.reg.start("/v1/chat/completions", 1, 4, False, now=2.0)
        done2 = self.reg.finish(rid2, http_status=400, now=3.0)
        self.assertEqual(done2["state"], "error")
        self.assertEqual(done2["error"], "HTTP 400")
        self.assertEqual([r["id"] for r in self.reg.snapshot(now=4.0)["recent"]], [rid2, rid])

    def test_recent_capped_at_12_newest_first(self):
        for i in range(14):
            rid = self.reg.start("/v1/chat/completions", 0, 0, False, now=float(i * 2))
            self.reg.finish(rid, http_status=200, now=float(i * 2 + 1))
        recent = self.reg.snapshot(now=100.0)["recent"]
        self.assertEqual(len(recent), 12)
        self.assertEqual([r["id"] for r in recent], list(range(14, 2, -1)))


class TestStatsIntegration(unittest.TestCase):
    def setUp(self):
        proxy._live.reset()
        self.addCleanup(proxy._live.reset)

    def test_stats_includes_live_requests_and_preserves_prior_keys(self):
        prior = {"engine", "models", "gpu", "gpu_card_source", "cpu", "fan", "engine_up", "ts",
                 "kv_hit_rate", "counters", "engine_proc", "external", "engine_port",
                 "engine_base", "config_source", "guard", "derived"}
        rid = proxy._live.start("/v1/chat/completions", 100, 400, True, now=proxy._now())
        stats = proxy._stats()
        self.assertTrue(prior.issubset(stats.keys()), sorted(prior - set(stats)))
        live = stats["live_requests"]
        self.assertEqual(set(live), {"active", "queued", "recent"})
        self.assertEqual(live["active"]["id"], rid)
        self.assertEqual(live["active"]["path"], "/v1/chat/completions")
        self.assertEqual(live["active"]["prompt_tokens_est"], 100)
        self.assertTrue(live["active"]["stream"])
        self.assertIn("elapsed_s", live["active"])
        self.assertIn("first_token_s", live["active"])
        proxy._live.finish(rid, http_status=200, now=proxy._now())
        live = proxy._stats()["live_requests"]
        self.assertIsNone(live["active"])
        self.assertEqual(live["recent"][0]["id"], rid)


if __name__ == "__main__":
    unittest.main()
