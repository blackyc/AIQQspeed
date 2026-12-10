@echo off
chcp 65001 >nul
cd /d "%~dp0"
set GAME=E:\QQ飞车马车单机\QQ飞车 最新熔炉系列 单机版 已修复紫钻训练场+影子挑战\QQ飞车单机版
echo 恢复 ACE 组件（把 .off 改回来）
for %%D in (Releasephysx27 Releasephysx27_64) do (
    if exist "%GAME%\%%D\AntiCheatExpert.off" move "%GAME%\%%D\AntiCheatExpert.off" "%GAME%\%%D\AntiCheatExpert"
    for %%F in (ACE-Helper.exe ACE-Helper.dat QQSpeedMonitor.exe ACE-DFS32.dll ace-ats32.dll) do (
        if exist "%GAME%\%%D\%%F.off" move "%GAME%\%%D\%%F.off" "%GAME%\%%D\%%F"
    )
)
echo 完成。
pause
