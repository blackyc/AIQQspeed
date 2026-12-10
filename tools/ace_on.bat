@echo off
chcp 65001 >nul
setlocal
echo ============================================================
echo  ACE 还原：把 AntiCheatExpert 的服务/驱动恢复为手动启动
echo ============================================================
echo.
for %%S in ("ACE-ADVT" "ACE-BASE" "ACE-SSC-DRV64" "AntiCheatExpert Protection" "AntiCheatExpert Service") do (
    echo [on] %%S
    sc config %%S start= demand >nul 2>&1
)
echo.
for %%S in ("ACE-ADVT" "ACE-BASE" "ACE-SSC-DRV64" "AntiCheatExpert Protection" "AntiCheatExpert Service") do (
    sc qc %%S 2>nul | findstr /C:"SERVICE_NAME" /C:"START_TYPE"
)
echo.
echo 重启后生效。
pause
