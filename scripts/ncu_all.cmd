@echo off
curl -s -m 60 -X POST http://127.0.0.1:8080/api/engine/stop >nul
ping -n 4 127.0.0.1 >nul
call ncu --target-processes all -k regex:. --launch-count 6000 --metrics gpu__time_duration.sum --csv D:\strata8gb\target\release\strata8gb.exe --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 2048 --no-think --max-new 1 --tokens-file D:\perf500k\fixtures\ids-smoke2k.txt > D:\strata8gb\ncu_all.csv 2>&1
echo EXIT
