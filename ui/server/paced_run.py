#!/usr/bin/env python3
"""Paced long-context runner: prefill a big prompt in chunks via the server with KV
prefix-reuse, inserting cool-down pauses so the GPU stays under the 83C guard WITHOUT
changing any power/fan policy. Then measures decode at the full context.
Usage: python paced_run.py --ids FILE --chunk 2048 --max-new 32 --tag NAME [--port 8091]
"""
import argparse
import json
import subprocess
import time
import urllib.request

AP = argparse.ArgumentParser()
AP.add_argument("--ids", required=True)
AP.add_argument("--chunk", type=int, default=2048)
AP.add_argument("--max-new", type=int, default=32)
AP.add_argument("--tag", required=True)
AP.add_argument("--port", type=int, default=8091)
AP.add_argument("--cool-hi", type=float, default=78.0)
AP.add_argument("--cool-lo", type=float, default=72.0)
A = AP.parse_args()

BASE = f"http://127.0.0.1:{A.port}"


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=4).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


def cool():
    while gpu_temp() > A.cool_lo:
        time.sleep(3)


def post(prompt_ids, max_new):
    body = json.dumps({"prompt": prompt_ids, "max_tokens": max_new, "temperature": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.loads(r.read().decode())


def main():
    ids = [int(x) for x in open(A.ids).read().replace("\n", ",").split(",") if x.strip()]
    total = len(ids)
    t0 = time.time()
    prefill_ms = 0.0
    chunks = 0
    gmax = 0.0
    end = 0
    while end < total:
        end = min(total, end + A.chunk)
        if gpu_temp() > A.cool_hi:
            cool()
        d = post(ids[:end], 1)
        prefill_ms += d["timings"]["prefill_ms"]
        chunks += 1
        gmax = max(gmax, gpu_temp())
    # decode at full context
    if gpu_temp() > A.cool_hi:
        cool()
    d = post(ids, A.max_new)
    dec = d["timings"]["decode_ms"]
    tps = d["usage"]["completion_tokens"] / (dec / 1000) if dec > 0 else 0
    gmax = max(gmax, gpu_temp())
    res = {"tag": A.tag, "prompt_tokens": total, "chunks": chunks,
           "prefill_ms_sum": round(prefill_ms, 1),
           "prefill_tps": round(total / (prefill_ms / 1000), 1) if prefill_ms else 0,
           "decode_tps": round(tps, 2), "decode_ms": round(dec, 1),
           "cached_final": d["usage"].get("cached_tokens", 0),
           "gpu_max": gmax, "wall_s": round(time.time() - t0, 1)}
    with open(rf"D:\strata8gb\paced_{A.tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
