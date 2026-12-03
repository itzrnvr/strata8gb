@echo off
curl -s -m 60 -X POST http://127.0.0.1:8080/api/engine/stop >nul
ping -n 4 127.0.0.1 >nul
C:\Python313\python.exe D:\perf500k-v3\v3s_run.py --tag cpp2k_multi --model D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf --tokens D:\perf500k\fixtures\ids-smoke2k.txt --max-new 512 --modes plain --timeout-min 6 --ac-policy abort-after:3 --env STRATA_BELL_THREAD=1 --env STRATA_DF2_HEAD=native --env STRATA_INK_ZHA_POOL=320 --env STRATA_BELL_MULTI=1 --extra "--draft-model D:\models\inkling-unbound\inkling-dflash2-q4.pack --vram-reserve-mib 96" > D:\strata8gb\cpp2k_multi.out 2>&1
findstr /i /c:"engine_summary" /c:"abort" /c:"max_gpu_c" /c:"decode-window" D:\perf500k-v3\runs\cpp2k_multi.result.json
