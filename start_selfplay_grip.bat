@echo off
cd /d C://Users//tabe//Desktop//AIQQspeed
.venv\Scripts\python.exe -u -m tools.selfplay --model data/models/bc_20261214_192854.pt --gens 12 --eps 3 --topk 2 --secs 55 --epochs 12 --lr 4e-4 --no-drift --no-boost --grip --log data\logs\selfplay_grip.log
echo.
echo ==== done ====
pause
