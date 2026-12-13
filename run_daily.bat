@echo off
REM Runs one check. Windows Task Scheduler calls this file (see README).
REM Uses .venv in this folder, or C:\Users\<you>\.venvs\claude-trader if the folder path is too long for Windows.
cd /d "%~dp0"
if not exist data mkdir data
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=%USERPROFILE%\.venvs\claude-trader\Scripts\python.exe
if not exist "%PY%" (
  echo Python environment not found: create .venv here or %USERPROFILE%\.venvs\claude-trader >> data\run.log
  exit /b 1
)
call "%PY%" -m trader run --wait >> data\run.log 2>&1
