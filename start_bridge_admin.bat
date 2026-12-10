@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -Command "Start-Process -FilePath '%~dp0start_bridge.bat' -WindowStyle Minimized -Verb RunAs"
exit
