@echo off
REM One-click IL data recording. Bridge must already be running as admin.
REM Usage:  record_il.bat [seconds]     default 600
REM After recording it runs QC automatically and prints a verdict.
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
set SECS=%1
if "%SECS%"=="" set SECS=600

if not exist "%PY%" (
  echo [ERROR] venv not found: %PY%
  pause & exit /b 1
)

echo ==========================================================
echo  Step 1/2  record %SECS%s   frames 60Hz / keys 120Hz / 1280x800
echo  Bridge must be ON first: start_bridge_admin.bat
echo  Ctrl+C stops early. Disk cost ~700MB per minute.
echo ==========================================================
"%PY%" -m tools.record_demo --secs %SECS% --hz 60 --key-hz 120 --size 1280x800
if errorlevel 1 (
  echo [ERROR] recording failed
  pause & exit /b 1
)

echo ==========================================================
echo  Step 2/2  QC on the newest dataset
echo ==========================================================
"%PY%" -m tools.qc_recording
pause
