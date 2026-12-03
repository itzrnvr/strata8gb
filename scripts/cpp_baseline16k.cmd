@echo off
curl -s -m 60 -X POST http://127.0.0.1:8080/api/engine/stop >nul
ping -n 4 127.0.0.1 >nul
C:\Python313\python.exe D:\perf500k-v3\v3s_run.py --tag cpp16k --model D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf --tokens D:\perf500k\fixtures\ids16k.txt --max-new 16 --modes plain --timeout-min 8 --ac-policy abort-after:3 --env STRATA_BELL_THREAD=1 --env STRATA_DF2_HEAD=native --env STRATA_INK_ZHA_POOL=320 --extra "--draft-model D:\models\inkling-unbound\inkling-dflash2-q4.pack --vram-reserve-mib 96" > D:\strata8gb\cpp16k.out 2>&1
findstr /i /c:"engine_summary" /c:"abort" /c:"max_gpu_c" /c:"max_cpu_c" /c:"wall_s" D:\perf500k-v3\runs\cpp16k.result.json
