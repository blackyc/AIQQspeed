@echo off
chcp 65001 >nul
echo ============================================================
echo  还原游戏目录下所有 ACE 组件（把所有 *.off 改回原名）
echo ============================================================
powershell -NoProfile -Command "$root='E:\QQ飞车马车单机\QQ飞车 最新熔炉系列 单机版 已修复紫钻训练场+影子挑战\QQ飞车单机版'; $n=0; Get-ChildItem -Path $root -Recurse -File -Filter *.off -ErrorAction SilentlyContinue | ForEach-Object { $t=$_.FullName -replace '\.off$',''; Move-Item -LiteralPath $_.FullName -Destination $t -Force; $n++; Write-Host ('restored: ' + $t) }; Write-Host ('total: ' + $n)"
echo.
pause
