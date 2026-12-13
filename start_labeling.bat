@echo off
setlocal
title X-AnyLabeling - QQ Speed labeling

set AIL=C:/Users/tabe/Desktop/X-AnyLabeling/.venv/Scripts/anylabeling.exe
set IMG=%~dp0labeling\dataset\images
set LBL=%~dp0labeling\dataset\labels
set CLS=%~dp0labeling\classes.txt

if not exist "%AIL%" goto noexe
if not exist "%IMG%" goto noimg
if not exist "%LBL%" mkdir "%LBL%"

echo ============================================
echo  X-AnyLabeling launcher
echo  images: %IMG%
echo  labels: %LBL%
echo  keys:   A/D prev-next, P polygon, Del remove
echo ============================================
"%AIL%" "%IMG%" --labels "%CLS%" --output "%LBL%" --autosave --nodata --theme dark
exit /b 0

:noexe
echo [ERROR] anylabeling.exe not found:
echo         %AIL%
pause
exit /b 1

:noimg
echo [ERROR] images folder not found:
echo         %IMG%
pause
exit /b 1
