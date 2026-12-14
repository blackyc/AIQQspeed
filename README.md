# AIQQspeed — AI 挑战 QQ飞车离线世界纪录

用程序化输入 + 纯视觉观测，跑出世界纪录级别的自动驾驶策略。
目标地图：**秋名山**（最终）；练功图：**老街管道**（1 圈，本机记录 `00'30"97`）。

> 原则：**不读不写游戏内存**，只用画面 + 键盘。所有改动可一键还原（F12 全释放、进程可停）。

---

## 现状（2026-12-14 审计后重写）

| 能力 | 状态 | 实测依据 |
|---|---|---|
| 游戏进程/窗口/权限 | ✅ | `GameApp.exe` 管理员运行，客户区 1280×800 |
| 提权驱动桥 + SendInput | ✅ | 48Hz 闭环，注入延迟中位 7~9ms |
| 抓帧（OBS vcam / mss / 桥） | ✅ | 60.0fps，grab 15.5ms，脏帧 0/721 |
| 房间重建 / 自动开赛 | ✅ | `qqracing/race.py` + `tools/race_loop.py` |
| 阶段识别（room/race） | ⚠️ | 实况可用；**回放里 `race_score` 恒 ≈1.0**，不能当质量分 |
| **圈速测量** | ❌→🔧 | 曾用「HUD 出现/消失 + 标定偏移」；标定文件被清后静默变 0，产出假纪录 26.91。已加守卫：未标定即返回 `None` |
| **HUD 计时器直读** | 🔧 | 字形库可自举（10 类/12606 样本），但簇→数字映射待修；验收标准 = 4 段录像末帧读 30.97/33.65/36.13/31.26 |
| **速度读数** | ❌ | 模板 `speed_digits.npz` 被删 → `read_speed()` 恒 `None`（12/12 帧）。字形定位本身正常 |
| 完赛判定 | 🔧 | 目标改为「计时器冻结 ≥0.5s」；撞墙不会让计时器停，从结构上防伪造 |
| **60fps 动作标签** | ✅ | **主通道 = 自己的输入**：`record_demo.py` 已改为 60Hz 帧 + 120Hz 按键事件流（独立线程），零 OCR 风险 |
| 回放面板解码 | ⚠️ | 面板定位成功（2283 帧 0 失败）但**标签不可靠**：绝对阈值不可移植、高亮闪烁空洞中位 61 帧、8 键坐标偏 10~22px。只作粗校验 |
| 4 段回放（几何参照） | ✅ | 圈速 30.97/33.65/36.13/31.26，已全部灌入 `ref_3097/3126/3365/3613`，只用其线路/曲率/速度剖面 |
| 掩码/状态缓存 | ❌ | `data/cache` 不存在 → 默认 `--mask` 下列表为 0 样本，`train_bc` 直接退出 |
| 路面分割 seg_v2 | ⚠️ | **仅 1 类 road**，65 训/11 验，mAP50 .965（小验证集，跨域未验） |
| 只在回放上验证过 | — | 训练帧带回放面板，实况帧无 → 域差未评估 |
| 行为克隆（端到端） | ❌ | 16+ 次训练全部第一个弯撞墙：单轨迹无偏离覆盖 + 输入池化到 2×3 + 时序按帧序号 |
| 自博弈闭环 | ⏸ | **已暂停**。奖励=ORB 进度（预研 ρ≈0.31）+ 假圈速，等于用噪声选模型 |
| 只读内存 | ❌ | ACE 拦截，`ReadProcessMemory` 一律 err=5。已明确放弃 |
| PyTorch / CUDA | ✅ | torch 2.14.1+cu130，4070S；yolo11n@640 全流程 7.4ms |

图例：✅ 可用 ｜ ⚠️ 可用但有前提 ｜ 🔧 在做 ｜ ❌ 当前不可用 ｜ ⏸ 暂停

**一句话**：硬件与输入链路是好的；**量具坏了、标签来源选错了**（去解码屏幕，而不是记录自己的输入）。
现在标签走"桥上 120Hz 事件流"，模仿学习（IL）才有干净的地基。

---

## 目录

```
qqracing/
  game/window.py        窗口定位、切前台、客户区坐标
  controller/keyboard.py SendInput 扫描码（唯一输入出口，F12 硬停止）
  bridge/               提权常驻桥（127.0.0.1:19191）+ 客户端 + 热加载任务
  vision/capture.py     mss 抓帧        vision/obs.py      OBS vcam/录制
  vision/guard.py       采集健康守卫     vision/ui.py       阶段判别
  vision/road.py        走廊追踪         vision/road_state.py 4 维隐藏状态
  vision/speed_ocr.py   速度数字（模板缺失，需重建）
  vision/ocr.py         WinRT OCR（对这套字体不准，仅作兜底）
  vision/keypanel.py    回放面板读取（Otsu 阈值 + 闪烁修补；仅粗校验）
  lap.py                圈速计时（现要求标定，否则不出数）
  bc/data.py            数据集：帧窗 + 动作 + 掩码
  race.py / runner.py   开赛 / 跑圈执行器
tools/
  record_demo.py        ★ 人工录制：60Hz 帧 + 120Hz 按键事件流（IL 标签主通道）
  ingest_replay.py      ★ 回放 MKV → 标准数据集（几何参照；动作标签不可信）
  extract_keys_mkv.py   面板键位提取（仅粗校验）
  hud_digit_bank.py     HUD 数字字形库自举（k-means + 时钟自标号）
  build_speed_templates.py  速度字形模板（需重跑）
  build_mask_cache.py   掩码缓存（需重跑）
  evolve.py / selfplay.py   自博弈闭环（已暂停，见 v4 路线）
  score_run.py          进度评分（ORB，不可靠，仅作参考）
  train_bc.py / drive_bc.py 端到端 BC（实验性）
labeling/               X-AnyLabeling 标注层（独立上下文）
docs/                   见下方索引
```

---

## 启动

```bat
:: 1) 以管理员启动驱动桥（游戏是 admin 权限，必须提权）
start_bridge_admin.bat
:: 2) 探针
.venv\Scripts\python.exe -m qqracing.cli probe
```

按键：`F12` = 硬停止（立刻释放所有按键）。

### 常用离线命令

```bat
:: 回放灌数据（每段 8 秒）
.venv\Scripts\python.exe -m tools.ingest_replay --video "C:/Users/tabe/Videos/xxx.mkv" --name ref_3097 --lap 30.97

:: 键位提取
.venv\Scripts\python.exe -m tools.extract_keys_mkv --video "...mkv" --out data/demos/ref_3097/keys.jsonl

:: 字形库自举
.venv\Scripts\python.exe -m tools.hud_digit_bank --video "...mkv" --max-frames 2400
```

---

## 边界

- 只读遥测，不写游戏内存、不改物理参数、不动文件与存档。
- 不用于线上对局；仅本地离线单机。
- 所有实验有超时与中止路径，异常必释放全部按键。
- **成绩只认可信量具**：未校准、未冻结判完赛、录像目录缺失 → 不写 `best.json`。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| `docs/技术路线-v4.md` | **现行路线**：量具优先 + 逆向感知 + **模仿学习（IL）为主** + 真机搜索 |
| `docs/训练计划-v4.md` | **现行计划**：D0~D6 阶段、数据量、命令、验收数字、超参 |
| `docs/审计报告-2026-12-14.md` | 审计：度量失效清单、数据资产盘点、假纪录 26.91 的成因、复现命令 |
| `docs/技术路线-v3.md` | 已被 v4 取代（大方向仍可参考，但度量与数据层是空的） |
| `docs/状态汇报-给规划用.md` | v3 时代的现状汇报（历史证据，仍有效） |
| `docs/demo_timing_analysis.md` | 演示时序/动作粒度分析（自动生成） |
| `docs/matching_prestudy.md` | ORB vs 颜色直方图对齐预研（自动生成，ORB 不可用的依据） |
| `docs/history/` | 更早的归档方案 |
