@echo off
set STRATA_BELL_THREAD=1
set STRATA_DF2_HEAD=native
set STRATA_INK_ZHA_POOL=320
call ncu --target-processes all -k regex:. --launch-count 9000 --metrics gpu__time_duration.sum --csv D:\PolyStrata-v3\engine\build-v3\strata-poly.exe --model D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf --tokens @D:\perf500k\fixtures\ids-smoke2k.txt --max-new 1 --max-context 524288 --kv q8_0 --attn-requant q5_0 --loop-bf16 --tail-skip 5 --ram-experts-mib -1 --threads 11 --lookup 0 --no-graphs --draft-model D:\models\inkling-unbound\inkling-dflash2-q4.pack --vram-reserve-mib 96 > D:\strata8gb\ncu_ref.csv 2>&1
echo EXIT
