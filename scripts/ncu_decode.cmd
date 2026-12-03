@echo off
curl -s -m 60 -X POST http://127.0.0.1:8080/api/engine/stop >nul
ping -n 4 127.0.0.1 >nul
echo 100,200,300,400,500,600,700> D:\strata8gb\ids7.txt
call ncu --target-processes all -k regex:. --launch-count 6000 --metrics gpu__time_duration.sum --csv D:\strata8gb\target\release\strata8gb.exe --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --no-think --max-new 6 --tokens-file D:\strata8gb\ids7.txt > D:\strata8gb\ncu_dec.csv 2>&1
echo EXIT
