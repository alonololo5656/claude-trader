@echo off
REM Runs one trading day. Windows Task Scheduler calls this file (see README).
REM --wait: if Windows starts it a little early, wait until 10:00 New York time.
cd /d "%~dp0"
if not exist data mkdir data
call .venv\Scripts\python.exe -m trader run --wait >> data\run.log 2>&1
