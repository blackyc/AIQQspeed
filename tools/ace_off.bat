@echo off
chcp 65001 >nul
setlocal
echo ============================================================
echo  ACE 关闭（可逆）：把 AntiCheatExpert 的服务/驱动设为禁用
echo  目的：让游戏不再加载 ACE，从而允许普通只读内存访问
echo ------------------------------------------------------------
echo  需要管理员权限。执行后必须【重启】才会真正卸载驱动。
echo  还原用 ace_on.bat。
echo ============================================================
echo.

for %%S in ("ACE-ADVT" "ACE-BASE" "ACE-SSC-DRV64" "AntiCheatExpert Protection" "AntiCheatExpert Service") do (
    echo [off] %%S
    sc config %%S start= disabled >nul 2>&1
)

echo.
echo 当前状态：
for %%S in ("ACE-ADVT" "ACE-BASE" "ACE-SSC-DRV64" "AntiCheatExpert Protection" "AntiCheatExpert Service") do (
    sc qc %%S 2>nul | findstr /C:"SERVICE_NAME" /C:"START_TYPE"
)
echo.
echo 请重启电脑，然后启动游戏测试。
pause
