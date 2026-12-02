# Generative chat benchmark (regular-use conditions): chat template, ~1.4K-token context,
# an ORIGINAL essay request (no replay of the prompt), temp 0.7. Prints timings + text head.
import json, sys, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
notes = open(r"D:\strata8gb\bench\prose.txt", encoding="utf-8").read()
msgs = [
    {"role": "system", "content": "You are a thoughtful assistant. Answer in clear, specific prose."},
    {"role": "user", "content": "Here are background notes I gathered:\n\n" + notes},
    {"role": "assistant", "content": "Got it. The notes describe Elif Brant's three-number census of Halvmork (visible, breathing, civic populations) and why each institution preferred a different count."},
    {"role": "user", "content": "Without repeating the notes, write an original 350-word essay on why counting people is politically contested, with two examples from fields other than demography."},
]
body = json.dumps({"model": "inkling", "messages": msgs, "max_tokens": 350, "temperature": 0.7,
                   "top_p": 0.95, "stream": False, "enable_thinking": False}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=600) as r:
    d = json.loads(r.read().decode())
t = d.get("timings", {})
u = d.get("usage", {})
text = d["choices"][0]["message"].get("content") or ""
print("prompt_tokens", u.get("prompt_tokens"), "completion", u.get("completion_tokens"),
      "cached", u.get("cached_tokens"), "prefill_ms", round(t.get("prefill_ms", 0), 1),
      "decode_ms", round(t.get("decode_ms", 0), 1),
      "tok/s", round(u.get("completion_tokens", 0) / (t.get("decode_ms", 1) / 1000.0), 2))
print("accepted/drafted:", d.get("spec"), d.get("dflash2"), d.get("timings", {}).get("drafts"))
print("WORDS", len(text.split()), "DISTINCT", len(set(w.lower() for w in text.split())))
print(text[:420].replace("\n", " "))
