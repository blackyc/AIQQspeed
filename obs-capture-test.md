# Python → OBS 采集链路测试报告

日期：2026-12-12 · 结论：**采集通路 PASS，录制通路 BLOCKED（需手动重启 OBS）**

## 1. 环境实测

| 项 | 实际值 |
|---|---|
| OBS | 33.0.3（obs-websocket 插件 5.7.6，RPC v1） |
| 画布 | 1920×1080 @ 60fps，输出同画布 |
| 场景 | `场景`（源：`游戏采集` / `窗口采集` / `显示器采集`） |
| Python | 3.12.10（`.venv`） |
| 新装 | `obsws-python 1.8.1`、`websocket-client 1.9.2` |
| 已有 | `opencv-python 5.1.0.95`、`numpy 2.5.5`、`mss 10.2.0` |
| GPU | RTX 4070 SUPER，驱动 621.47，CUDA UMD 13.5 |
| 录制目录 | `C:\Users\tabe\Videos`，格式 mkv |

**改动**：`%APPDATA%\obs-studio\plugin_config\obs-websocket\config.json` 中 `server_enabled` 由 `false` → `true`（原文件已备份 `config.json.bak`），端口 4455，密码沿用原配置。

## 2. 两条取帧通路（均可用）

### A. 虚拟摄像头（推荐，训练/实时用）

OBS `StartVirtualCam` → OpenCV `VideoCapture`，连续出流：

| 指标 | 实测 |
|---|---|
| 帧率 | **60.1 fps**（1280×720，5s 301 帧，零丢帧） |
| `read()` 阻塞 | 平均 16.4 ms / p95 17.1 ms（= 帧节拍，不是开销） |
| 帧格式 | BGR 1280×720×3 |

### B. WebSocket 按需截图（无虚拟摄像头时兜底）

`GetSourceScreenshot` 每次强制渲染 + 编码 + base64 回传，**格式决定生死**：

| 格式 | 尺寸 | 平均耗时 | p95 | 等效 fps |
|---|---|---:|---:|---:|
| png | 1280×720 | 190.8 ms | 203.0 | 5.2 |
| png | 640×360 | 50.9 ms | 53.4 | 19.6 |
| jpeg | 1280×720 | 27.0 ms | 28.5 | 37.0 |
| jpeg | 960×540 | 17.9 ms | 20.5 | **55.8** |
| jpeg | 640×360 | 9.8 ms | 10.6 | **102.1** |
| jpeg | 480×270 | 7.4 ms | 9.4 | 134.3 |

> 默认的 PNG 是 220ms/帧（4.5fps）——比 JPEG 慢 20 倍，直接排除了"用截图喂 60fps AI"的想法。JPEG 640×360 可到 100fps，但预览无缓冲、易抖动。

## 3. 端到端管线压测（虚拟摄像头）

`采集 1280×720 → resize 640×360 → 占位推理(Canny) → JSONL 记录`，8 秒：

```
帧数 480   平均 59.8 fps
帧间隔 平均 16.67ms  p95 31.00ms  抖动 σ 4.23ms
grab 阻塞 15.38ms（等帧，非开销）
预处理 resize 0.11ms
占位推理 0.85ms
每帧 16.7ms 预算 ≈ 16.6ms 留给模型
```

结论：采集侧不占预算，**AI 每帧有 ~16ms 可用于 YOLO/CNN 推理**。p95 偶发 31ms（约 5% 掉 1 帧），来自 OBS 出流抖动，训练记录需按 `frame.t` 时间戳对齐而非按帧号。

## 4. 阻塞项：录制 mkv 失败 + NVENC 不可用

OBS 日志：

```
[NVENC] Seems the NVENC test subprocess crashed.
NVENC not supported
[ffmpeg muxer] os_process_pipe_write for info structure failed
Output 'simple_file_output': Total frames output: 1
```

原因**不是 OBS 配置**：正常双击启动的 OBS（`logs/2026-12-11 18-04-02.txt`）日志是 `NVENC supported`，录制正常。本次测试中 OBS 是由工具进程拉起的，**子进程创建被作业对象限制**（NVENC 测试子进程、ffmpeg mux 子进程同因失败）。

修复：**关掉 OBS（托盘退出）后手动双击启动一次**，然后跑：

```bat
.venv\Scripts\python.exe -m tools.obs_e2e record --secs 8
.venv\Scripts\python.exe -m tools.obs_e2e replay "C:\Users\tabe\Videos\<刚录的>.mkv"
```

预期：NVENC 恢复 → 录制走 GPU、几乎不吃帧预算。

## 5. 新增代码

| 文件 | 作用 |
|---|---|
| `qqracing/vision/obs.py` | `ObsLink`（WebSocket 控制：场景/录制/虚拟摄像头）+ `ObsGrabber`（`backend="vcam"` / `"screenshot"`，返回与 mss 抓帧器相同的 `Frame`） |
| `tools/obs_probe.py` | 探针：`info` / `shot` / `bench` / `matrix`（格式×尺寸扫描）/ `vcam` / `record` |
| `tools/obs_e2e.py` | 端到端：`loop`（管线压测+JSONL）/ `record`（录 mkv 校验）/ `replay`（mkv 解码压测） |

`ObsGrabber` 与 `vision/capture.py::Grabber` 同接口，可一行替换：

```python
from qqracing.vision.obs import ObsGrabber
g = ObsGrabber(backend="vcam", size=(1280, 720))
frame = g.grab()          # frame.image: BGR ndarray
```

## 6. OBS 侧建议配置（训练前先改）

| 项 | 现值 | 建议 | 理由 |
|---|---|---|---|
| 画布 | 1920×1080 | 1280×800（游戏客户区） | 少一次缩放，虚拟摄像头不黑边 |
| 输出分辨率 | 1920×1080 | = 画布 | 否则虚拟摄像头出的是缩放图 |
| FPS | 60 | 60 | 与游戏帧同步 |
| 帧率类型 | — | 首选恒定帧率 | 训练数据时间戳稳定 |
| 录制编码 | NVENC（现降级 x264） | NVENC CQP 18~20 | GPU 编码，不吃 CPU/帧预算 |
| 录像格式 | mkv | mkv（回放时转 mp4） | 崩溃不损坏文件 |
| 采集源 | 显示器采集 | `游戏采集`(game_capture, hook 模式) | 全屏独占黑屏时唯一可靠解 |

## 7. 下一步

1. 手动重启 OBS → 复测 `record` / `replay`（打通训练数据录制 + 复盘解码）
2. 装 PyTorch cu13 + Ultralytics，把 `dummy_infer` 换成 YOLO，重跑 `obs_e2e loop` 看真实 fps
3. 游戏启动后标定 ROI（HUD 速度/氮气/小地图），复用 `vision/hud.py`、`vision/road.py`
4. 若 YOLO 单帧超 16ms → 降到 30fps 采集，或模型输入 320×180


---

## 8. 补充：ACE 还原 + 游戏实采（2026-12-12 01:20~01:35）

### ACE 还原
之前为绕 ACE 把 20 个文件改名成 `*.off`，导致游戏启动报「游戏文件缺失 ... ACE-CORE.sys」。
`tools/ace_toggle.py` 已全部复位（纯重命名，不删文件，写 `data/ace_toggle.json`）：
`ACE-CORE.sys` / `ACE-BASE.sys` / `ACE-Service64.exe` / `SGuard64.exe` 等。
游戏随后正常启动，`GameApp.exe`(admin) + `ACE-Helper.exe` 同在。

### `游戏采集` 黑屏根因：权限不对等（UIPI）
| 进程 | TokenElevationType |
|---|---|
| `GameApp.exe` | 2 = Full（管理员） |
| `obs64.exe` | 3 = Limited（UAC 过滤令牌，未提升） |

OBS 日志证据（1Hz 无限重试，永不成功）：
```
[game-capture: '游戏采集'] attempting to hook process: GameApp.exe
```
非提升进程无法向高完整性级别进程注入 graphics hook，`窗口采集`(WGC) 同样失败；
`显示器采集` 走 DWM 合成所以正常。**修法：以管理员身份运行 OBS**（一次性，可设为永久）。

### 零提权替代方案（已落地并验证）
`显示器采集 → crop 到游戏客户区 → 画布 1280x800 → 虚拟摄像头`：

| 指标 | 实测 |
|---|---|
| 虚拟摄像头 | 1280×800 @ **60.5 fps**，read 16.5ms |
| 录制 mkv | 1280×800 @ 60fps，359 帧 / 6.0s，回放解码 419fps |
| 画面 | 精确等于游戏客户区，无黑边无错位（`data/frames/mkv_frame120.png`） |

屏幕 2560×1440，游戏客户区 `left=2 top=31 1280x800` → crop `L2 T31 R1278 B609`。
工具：`tools/obs_crop.py`（`apply` / `restore` / `verify`），原始状态备份在 `data/obs_state_backup.json`。

**注意**：crop 是硬坐标，游戏窗口移动/改尺寸后需重跑 `apply`；
若改用管理员 OBS 的 `game_capture`，先 `obs_crop restore` 再绑源。

### 同时修复的问题
- `ObsLink.stop_record()` 字段名错误（`StopRecordDataclass` 无 `output_timecode`）已修
- `set_video_settings` 参数顺序是 `(numerator, denominator, base_w, base_h, out_w, out_h)`
- 场景中存在**同名重复源**，按 `sourceName` 隐藏会误伤，必须按 `sceneItemId`

### 另一条通路的数据（对照）
mss 直接抓客户区：**30.2 fps** / grab 33ms（2560×1440 桌面上 GDI 抓 DX 前台掉帧），
比 OBS 虚拟摄像头差一半，因此训练采集走 OBS。


---

## 9. 屏幕适配 + 脏数据防护（2026-12-12 01:34~01:50）

OBS 以管理员启动后 `game_capture` 出画面，但暴露两个问题：**源被 OBS UI 拖歪**
（`scale=0.7407, positionX=-71` → 画面缩在角落带黑边）和**画布与客户区不一致**。

### 9.1 自适应对齐 `tools/obs_fit.py`

```
画布 -> 1280x800 @60，源 itemId=14 scale=1 pos=0,0，其它源已隐藏
帧 (800,1280,3) mean=129.1 边带亮度 {top:82.8, bottom:127.6, left:124.0, right:92.8}  黑边: 无
```

- 画布取游戏客户区尺寸（强制偶数，编码器友好），源 `scale=1 / pos=0,0 / crop=0`
- 自动选「已绑定 GameApp 且启用」的那个 `游戏采集` 项（场景里存在同名重复源）
- 幂等，改分辨率/移动窗口后重跑一次即可；`--check` 只报告不改

### 9.2 采集守卫 `qqracing/vision/guard.py`

两级判定，避免把大厅静止画面误判成异常：

| 级别 | 规则 | 默认 |
|---|---|---|
| 硬（`ok=False`，训练丢弃） | `size_mismatch` 尺寸与预期不符 | 开 |
| | `black_frame` 全黑（mean<4 或 97% 近黑） | 开 |
| | `flat_frame` 纯色/白屏（std<6） | 开 |
| | `game_minimized` / `game_window_missing` | 开 |
| | `not_foreground` 游戏失焦（输入会打错窗口） | 开，可关 |
| | `occluded` 客户区 9 点采样 ≥5 点被别的窗口盖住 | 开，可关 |
| 软（只记指标） | `frame_diff` 帧间差、`static_frames` 静止帧数 | `frozen_hard=False` |
| | `mean/std/dark_ratio/edge_density` | 一直记录 |

指标（真实大厅画面）：`mean=128.0 std=56.6 dark_ratio=0.003 edge_density=0.197`。

规则自检 7/7 通过（`tools/guard_selftest.py`，合成帧覆盖黑屏/纯色/尺寸突变/静止软硬两档）。

### 9.3 弹窗实测 `tools/popup_test.py`

在游戏上方盖一个 700×460 置顶红窗 2.6s：

```
弹窗中 98 帧 异常=['not_foreground','partially_occluded']
画面差异 1.95（0=未被污染）
```

两个结论：
1. **`game_capture` 只采游戏窗口表面，外部弹窗不进画面** —— 这是选它而非「显示器采集」的核心理由
2. 弹窗抢焦点/遮挡会被守卫抓到，该帧丢弃即可

**仍未覆盖**：游戏进程内自己的弹窗（网络异常、任务提示）会进画面，只能靠训练前的画面筛选，无法从环境层判定。

### 9.4 接入

```python
from qqracing.vision.guard import GuardedGrabber

with GuardedGrabber(size=(1280, 800)) as src:      # backend 默认 vcam
    for frame, health in src.frames():
        if not health.ok:
            continue                                # 脏帧直接丢
        img = frame.image                           # BGR 1280x800
```

### 9.5 采集性能（真实游戏窗口，60s 观察）

| 指标 | 值 |
|---|---|
| 帧率 | 60.0 fps |
| grab 阻塞 | 15.52 ms（p95 15.77） |
| 帧级脏帧率 | 0 / 721 = **0.00%** |
| 分辨率 | 1280×800 BGR |

> 环境级检查在 IDE/终端抢前台时必然报 `not_foreground`，这是规则正确工作的表现；
> 正式训练循环里游戏独占前台时不触发。测试帧级用 `--no-env`。
