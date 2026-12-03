#!/usr/bin/env python3
"""Supervised long-context ladder runner for strata8gb with a thermal watchdog.
Runs the engine CLI on a fixture, monitors CPU/GPU temp, aborts if limits exceeded.
Usage: python ladder.py --tokens FILE --max-context N --prefill-batch N --max-new N --tag NAME
"""
import argparse
import json
import re
import subprocess
import threading
import time

EXE = r"D:\strata8gb\target\release\strata8gb.exe"
FAN = r"D:\FanControl\status.json"
CPU_MAX = 88.0
GPU_MAX = 83.0


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=4).stdout.strip()
        return float(out)
    except Exception:
        return None


def cpu_temp():
    try:
        with open(FAN) as f:
            return float(json.load(f).get("temp"))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--prefill-batch", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--zha-pool", type=int, default=320)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--gpu-experts", type=int, default=0)
    a = ap.parse_args()

    cmd = [EXE, "--use-df2", "--use-zha", "--zha-pool", str(a.zha_pool), "--vram-reserve-mib", "96",
<<<<<<< HEAD
           "--prefill-batch", str(a.prefill_batch), "--kv", a.kv,
=======
           "--tail-skip", "0", "--prefill-batch", str(a.prefill_batch), "--kv", a.kv,
>>>>>>> origin/master
           "--max-context", str(a.max_context), "--no-think", "--max-new", str(a.max_new),
           "--profile", "--tokens-file", a.tokens]
    if a.gpu_experts > 0:
        cmd += ["--gpu-experts", str(a.gpu_experts)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    state = {"abort": False, "reason": "", "cpu_max": 0.0, "gpu_max": 0.0}

    def watch():
        while proc.poll() is None:
            c, g = cpu_temp(), gpu_temp()
            if c is not None:
                state["cpu_max"] = max(state["cpu_max"], c)
            if g is not None:
                state["gpu_max"] = max(state["gpu_max"], g)
            if (c is not None and c > CPU_MAX) or (g is not None and g > GPU_MAX):
                state["abort"] = True
                state["reason"] = f"thermal cpu={c} gpu={g}"
                proc.kill()
                return
            time.sleep(2)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    out, _ = proc.communicate(timeout=7200)
    t.join(timeout=3)

    res = {"tag": a.tag, "tokens_file": a.tokens, "max_context": a.max_context,
           "prefill_batch": a.prefill_batch, "kv": a.kv, "exit": proc.returncode,
           "aborted": state["abort"], "reason": state["reason"],
           "cpu_max": state["cpu_max"], "gpu_max": state["gpu_max"]}
    m = re.search(r"prompt=(\d+) \(reused=(\d+)\) prefill=([\d.]+)ms \| gen=(\d+) decode=([\d.]+)ms \(([\d.]+) tok/s\)", out)
    if m:
        pt, reused, pf, gen, dec, tps = m.groups()
        res.update(prompt_tokens=int(pt), reused=int(reused), prefill_ms=float(pf), gen=int(gen),
                   decode_ms=float(dec), decode_tps=float(tps),
                   prefill_tps=round(int(pt) / (float(pf) / 1000), 1) if float(pf) > 0 else 0)
    m2 = re.search(r"dflash2=(\d+)/(\d+) \(([\d.]+)%\)", out)
    if m2:
        res.update(df2_accepted=int(m2.group(1)), df2_drafted=int(m2.group(2)), df2_pct=float(m2.group(3)))
    with open(rf"D:\strata8gb\ladder_{a.tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    tail = "\n".join(out.splitlines()[-6:])
    print(json.dumps(res, indent=2))
    print("--- tail ---")
    print(tail)


if __name__ == "__main__":
    main()
