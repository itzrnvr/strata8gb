@echo off
rem Strata Studio web UI for the Qwen4 server (engine started separately by q4serve.ps1 on port 8092)
set STRATA_EXTERNAL_ENGINE=1
set STRATA_ENGINE_PORT=8092
set STRATA_PORT=8080
set STRATA_STATIC=D:\strata8gb-ui\dist
set STRATA_CONFIG=C:\Users\babys\qwen4-issue81\studio-qwen4.json
C:\Python313\python.exe D:\strata8gb-qwen4\ui\server\proxy.py > C:\Users\babys\qwen4-issue81\studio-qwen4.log 2>&1
