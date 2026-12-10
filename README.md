# AIQQspeed — AI 挑战 QQ飞车离线世界纪录

用程序化输入 + 只读内存遥测，训练/优化一个能跑出世界纪录级别的自动驾驶策略。
目标地图：**秋名山**（最终目标）；训练阶段先用**老街管道**（方形 1 圈，现记录 `00'32"23`）。

> 原则：只读内存 + 模拟键盘输入。不修改游戏文件、存档、物理参数。
> 一切改动可一键还原（按键全部释放、进程可随时停止）。

---

## 现状（Milestone 0：环境）

| 能力 | 状态 | 说明 |
|---|---|---|
| 游戏进程/窗口检测 | PASS | `GameApp.exe` x64，窗口类 `GAMEAPP`，客户区 1280×800 |
| 提权驱动桥 | PASS | 游戏以管理员运行，非提权进程的 `SendInput` 会被 UIPI 丢弃 |
| 键盘模拟 | PASS | SendInput 扫描码，单一出口，F12 硬停止，失焦即全释放 |
| 抓帧 | PASS | mss 桌面抓帧 ≈59 fps（PrintWindow 对 DX 全黑） |
| 房间重建 / 自动开赛 | PASS | 见 `qqracing/race.py` |
| 只读内存 | **BLOCKED** | `OpenProcess` 成功，`ReadProcessMemory` 一律 `err=5`（对照进程正常）→ 需内核级读取 |

## 目录

```
qqracing/
  game/window.py        窗口定位、切前台、客户区坐标
  controller/keyboard.py SendInput 扫描码（唯一输入出口，含硬停止）
  vision/capture.py     mss 抓帧 + DPI 感知
  vision/road.py        路面走廊追踪（视觉备用）
  vision/hud.py         HUD 读数（速度指针）
  bridge/server.py      提权常驻桥（127.0.0.1:19191）
  bridge/client.py      非提权侧客户端
  bridge/context.py     抓帧/输入/只读内存封装
  tasks/                桥内热加载任务（改逻辑不用重启提权进程）
  race.py               房间重建、开赛、状态判定
  runner.py             跑圈执行器（策略可插拔 + JSONL 记录）
tools/                  探针、抓帧、开赛、诊断脚本
```

## 启动

```bat
:: 1) 以管理员启动驱动桥（游戏是 admin 权限，必须提权）
start_bridge_admin.bat

:: 2) 探针
.venv\Scripts\python.exe -m qqracing.cli probe
```

按键：`F12` = 硬停止（立刻释放所有按键）。

## 边界

- 只读遥测，不写游戏内存、不改物理参数、不动文件与存档。
- 不用于线上对局；仅本地离线单机。
- 所有实验有超时与中止路径，异常必释放全部按键。
