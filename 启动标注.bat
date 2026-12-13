@echo off
chcp 65001 >nul
setlocal
title X-AnyLabeling - QQ飞车标注

set AIL=C:\Users\tabe\Desktop\X-AnyLabeling\.venv\Scripts\anylabeling.exe
set IMG=%~dp0labeling\dataset\images
set LBL=%~dp0labeling\dataset\labels
set CLS=%~dp0labeling\classes.txt

if not exist "%AIL%" (
    echo [错误] 找不到 anylabeling.exe：
    echo        %AIL%
    echo.
    echo 如果换过电脑/删过目录，需要重装（见 docs\标注指南.md 第 7 节）。
    pause
    exit /b 1
)
if not exist "%IMG%" (
    echo [错误] 找不到图片目录：%IMG%
    pause
    exit /b 1
)
if not exist "%LBL%" mkdir "%LBL%"

echo ============================================
echo  正在启动 X-AnyLabeling...
echo  图片：%IMG%
echo  标签：%LBL%
echo  类别：road / curb / wall / car_self / speed_hud / map_panel / nitro_hud
echo --------------------------------------------
echo  快捷键：A/D 翻页  P 多边形  R 矩形  Del 删除
echo          Ctrl+滚轮 缩放  Ctrl+S 保存（自动保存已开）
echo ============================================
echo.

"%AIL%" "%IMG%" --labels "%CLS%" --output "%LBL%" --autosave --nodata --theme dark

if errorlevel 1 (
    echo.
    echo [提示] 程序异常退出，错误码 %errorlevel%
    pause
)
