@echo off
powershell -NoProfile -Command "(Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd.exe /c C:\Python313\python.exe D:\strata8gb-ui\server\paced_run.py %* > D:\strata8gb\paced_launch.log 2>&1'}).ProcessId"
