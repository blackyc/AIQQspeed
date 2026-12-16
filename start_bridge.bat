@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  QQ Racing AI - 驱动桥（管理员）
echo  自动结束上一个桥进程，再启动新的。
echo  这个窗口关掉 = 停止所有输入。
echo ============================================
echo.
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*qqracing*bridge*server*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 1 >nul
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m qqracing.bridge.server
) else (
    python -m qqracing.bridge.server
)
pause
