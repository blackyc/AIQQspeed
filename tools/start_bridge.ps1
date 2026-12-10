# 以管理员启动驱动桥（触发一次 UAC）
$py = "C:/Users/tabe/Desktop/AIQQspeed/.venv/Scripts/python.exe"
$wd = "C:/Users/tabe/Desktop/AIQQspeed"
$args = '-m qqracing.bridge.server'
Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $wd -Verb RunAs -WindowStyle Minimized
