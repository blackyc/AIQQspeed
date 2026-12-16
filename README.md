# QQ飞车 AI 驾驶（AIQQspeed）

> 状态（2026-12-16）：**纯视觉 + 模仿学习（BC/IL）路线已停用，项目全面转向内存方案，准备重构。**
> 旧代码、模型、数据集与标注工程已清理；本仓库只保留内存采样/分析工具、提权输入桥、少量历史文档与示例图。
> 完整失败复盘见 [`FAILED_APPROACHES.md`](FAILED_APPROACHES.md)。

## 当前目录

```text
AIQQspeed/
├─ qqracing/
│  ├─ bridge/          # 提权桥（127.0.0.1:19191）：键盘/鼠标输入、截图、热加载 task
│  ├─ controller/      # SendInput 键盘控制器（带焦点安全检查）
│  ├─ game/            # 窗口查找、前台/客户区信息
│  ├─ mem/             # CE 桥客户端（CE_MCP_Bridge_v99，内核读内存）
│  ├─ tasks/           # 桥热加载任务：mem_probe/mem_scan/mem_diag/mem_debug/ace_probe/type_text/ce_rpc
│  ├─ vision/capture.py# 仅保留截图抓帧工具（mss），不是驾驶视觉模型
│  ├─ race.py          # 比赛流程：开始/离开比赛、in_race 判定
│  └─ __init__.py
├─ tools/
│  ├─ rs_mcp.py        # ReverseSword MCP (127.0.0.1:13337) JSON-RPC 封装
│  ├─ live_record.py   # 实时采样：截图帧 + 按键真值 + 内存轨迹（已改为纯内存）
│  ├─ analyze_trace.py # 内存轨迹离线分析
│  ├─ dump_map_table.py# 导出地图名表（Top-Kart.dll 静态内存）
│  ├─ sav_parse.py / sav_report.py / sav_probe.py  # .sav 离线轨迹解析/统计
│  └─ resolve_classes.py / ace_toggle.py / capture.py / click.py
├─ data/               # 运行数据（.gitignore 忽略），仅保留少量内存参考样本
│  ├─ reports/map_table.json
│  ├─ reports/live_trace_20261215_150627.jsonl (+_analysis.json)
│  ├─ reports/sav_summary.json / sav_*.json / frames_putong.jsonl / frames_cheshen.jsonl
│  └─ track/sav_kinematics.json
├─ assets/examples/    # 示例说明图（见下）
├─ docs/
│  ├─ 内存解析-地图与坐标.md   # 当前路线核心资料
│  └─ history/                # 旧视觉/IL/标注/训练文档（历史归档）
├─ key_hud.py / key_overlay.py / key_mapping.json  # 按键 HUD/叠加层
├─ start_bridge.bat / start_bridge_admin.bat        # 提权桥启动脚本
├─ FAILED_APPROACHES.md                             # 完整失败经验总结
└─ README.md
```

## 示例说明图（assets/examples/）

| 文件 | 说明 |
| --- | --- |
| `gameplay_laojie.png` | 老街管道实机画面（1280×800，HUD/计时/小地图/速度表） |
| `memory_trace.png` | 内存采样轨迹示例：`live_trace_20261215_150627.jsonl` 的底盘 x-z 轨迹与速度曲线 |
| `key_mapping.jpg` | 按键功能与第一/第二按键对照表 |
| `vision_road_overlay.jpg` | 旧视觉方案：道路掩码绿色覆盖 + 车道线/曲率调试叠加 |
| `vision_guide_sheet.png` | 旧视觉方案：6 格道路感知调试图（含格纹/漂移/桥/终点） |
| `vision_minimap_sheet.png` | 旧视觉方案：多帧小地图裁剪 |

这些视觉图片仅作失败路径的记录，不再作为驾驶输入。

## 失败的路径（为什么放弃视觉 + IL）

### 1. 纯视觉道路感知
- 分割模型 `seg_v2` 只训练了 `road` 单类，管道、墙、碰撞边界没有独立类别；实车中管道/直角弯识别差。
- 视觉估计的道路偏移/曲率与真实转向相关性很弱（bend 与 steer 相关系数约 -0.12~+0.02），道路特征在底部行饱和。
- HUD 遮挡不完整（左下速度/按键区域有未遮像素），存在标签泄漏风险。
- 小地图/画面分辨率 640×400~1280×800，重投影与域差异大；视觉延迟与遮挡导致控制滞后。

### 2. 模仿学习（BC / IL）
- 训练数据 `ref_*` 来自 4 段 60fps 回放，标签由左下按键面板 OCR 生成（`label_trusted=false`），旧管线存在严重丢键/键位错误；重标注后仍有风格差异（如 `ref_3613` 用 W 当油门、以右弯为主的 grip 跑法）。
- 修正标签后 20 epoch 全量模型在留出 `ref_3613` 上 steer MAE 0.2585，**差于零基线 0.2356**；长训后训练集拟合极好但留出实车 `run_172809` MAE 0.0918、转向符号正确率 0.879，直行误转向仍 4.5%。
- 实车闭环：纯 IL 直冲撞墙；加视觉残差、脉冲转向、转向 EMA、卡墙脱困状态机后，run7 首圈 1:22（5 次复位），run13 3:20，run15 2:01；参考圈速约 32.89s。
- 结论：感知量具不可靠 + 跨风格/跨玩家泛化差 + 闭环误差累积，继续堆 IL/DAgger/CMA-ES 收益低。

### 3. 其他尝试
- DAgger、CMA-ES 参数搜索、three.js 数字孪生评估：仅做过工具/可行性评估，未形成可用闭环。
- X-AnyLabeling 标注流程：已卸载，`labeling/` 已删除。
- VFS 资源格式探测：`data.vfs` 为 `vfs ` 头 + `daeh` 块（u64 hash + u32 size + zlib），块起点 `offset ≡ 156 (mod 256)`，块间 256 对齐零填充；内含 Gamebryo NIF（Version 20.2.5.27）、目录/道具块与 17.6MB Lua 5.4 字节码；`Top-Kart.dll` 含 `Data/Map/Common Map/Map%02d/...` 路径模板与 `NiKFMTool::LoadFile`。尚未完成完整提取，后续若需要赛道几何可继续。

## 内存方案已知事实

详见 `docs/内存解析-地图与坐标.md`。要点：
- 游戏进程 `GameApp.exe` 为 elevated；普通 `ReadProcessMemory` 被 ACE 拒绝（err=5），ReverseSword MCP（CE 内核读）与提权桥可用。
- `CChassisSimulator + 0x88`：x, y, z（float32×3）。
- `CCoreKart + 0x124`：速度相关 float 组；`+0x4B0`：四轮点（每轮 12 字节）。
- `CCoreKartCollision`、`CDriftCenter`、`CCarMotorControl`、`CPointKartTrack` 已定位过实例/偏移（PID 10580 时）。
- 地图名表静态地址 `0xD896C9D8`（118 项），已导出 `data/reports/map_table.json`。
- `.sav` 轨迹：stride 230/218，坐标槽 +60/+64/+68，速度 +72/+76；`frames_putong.jsonl` / `frames_cheshen.jsonl` 为离线帧轨迹。
- `live_trace_20261215_150627.jsonl`：160 样本的同步采样（坐标/速度/轮点/碰撞/漂移/电机/赛道 + 截图帧字段）。
- 地址随游戏重启变化（PID/模块基址/堆地址）；重构第一步是建立稳定的模块基址 + RVA/特征码定位，而不是硬编码旧 PID 地址。

## 运行方式（保留工具）

```powershell
# 1) 提权桥（管理员，raw TCP 19191）
.\start_bridge_admin.bat
# 2) ReverseSword MCP（127.0.0.1:13337）由 MCP 客户端启动/保持
# 3) 采样（需先重定位地址，默认地址仅对应旧 PID 10580）
.\.venv\Scripts\python.exe tools\live_record.py --seconds 30 --hz 10 --no-drive --tag manual
# 4) 离线分析
.\.venv\Scripts\python.exe tools\analyze_trace.py data\reports\live_trace_<tag>_<stamp>.jsonl
# 5) 地图表
.\.venv\Scripts\python.exe tools\dump_map_table.py --pid <PID>
# 6) .sav 离线解析
.\.venv\Scripts\python.exe tools\sav_report.py --help
```

桥热加载任务示例（通过 19191 JSON-lines）：`cmd=task, task=mem_probe / mem_scan / mem_diag / mem_debug / ace_probe / type_text`。

## 下一步（重构计划）

1. **内存符号化**：基于 `Top-Kart.dll` 基址 + 偏移/RVA 或特征码扫描重定位 `CChassisSimulator` / `CCoreKart` / 碰撞 / 漂移 / 电机 / 赛道点，去掉硬编码 PID 地址。
2. **状态采集统一**：用内存状态替换视觉状态（位置、速度、朝向、轮点、碰撞、漂移、氮气、赛道进度、checkpoint）。
3. **参考线与控制**：从 `CPointKartTrack`/赛道点或 VFS 赛道几何构建中心线，先实现稳定完赛控制器，再优化圈速（目标接近参考 32.89s）。
4. **数据与验证**：保留提权桥 60fps 真值录制；用 `sav` 离线轨迹与 `live_trace` 做回归验证。
5. **保持输入层不变**：提权桥（SendInput/点击/截图）继续作为唯一输入通道，所有策略通过桥下发按键。

## 环境

- Windows + Python 3.12。仓库不包含 `.venv`，首次运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python numpy mss pywin32
```

- 游戏窗口 `GameApp` 1280×800；需要管理员权限的提权桥。
- 历史文档见 `docs/history/`，当前内存资料见 `docs/内存解析-地图与坐标.md`。
