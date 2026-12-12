@echo off
chcp 65001 >nul
cd /d "%~dp0"

set AIL=C:\Users\tabe\Desktop\X-AnyLabeling
set PROJ=%~dp0..
set IMG=%PROJ%\labeling\dataset\images
set LBL=%PROJ%\labeling\dataset\labels
set CLS=%~dp0classes.txt

if not exist "%AIL%\.venv\Scripts\anylabeling.exe" (
  echo [!] 找不到 X-AnyLabeling: %AIL%\.venv\Scripts\anylabeling.exe
  pause
  exit /b 1
)
if not exist "%LBL%" mkdir "%LBL%"

echo 数据集: %IMG%
echo 标签输出: %LBL%
echo 类别: %CLS%
echo.

"%AIL%\.venv\Scripts\anylabeling.exe" "%IMG%" ^
  --labels "%CLS%" ^
  --output "%LBL%" ^
  --autosave ^
  --nodata ^
  --validatelabel exact ^
  --theme dark
