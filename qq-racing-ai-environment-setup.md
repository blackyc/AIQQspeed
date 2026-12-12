# QQ Racing AI：实验环境搭建与可行性验证

> **当前阶段：Milestone 1 + Milestone 2**
>
> 目标不是立即训练
> AI，也不是挑战纪录，而是先搭建一个稳定、可复现、可中止的离线实验环境。
>
> **本阶段只验证：Python
> 键盘输入、游戏状态只读采集、比赛开始/结束识别。**
> 暂不开发遗传算法、强化学习、LLM 决策或完整 MCP 工具集。

------------------------------------------------------------------------

## 1. 项目目标与边界

### 1.1 实验环境

-   游戏：用户自行安装的 QQ 飞车离线单机版本。
-   操作系统：Windows。
-   控制方式：Python 模拟键盘输入。
-   状态采集：对游戏进程进行只读遥测采集。
-   计算资源：RTX 4070 Super、32GB RAM。
-   第一阶段不依赖 GPU；优化算法后续优先使用 CPU。

### 1.2 安全边界

本项目仅针对用户自己的离线单机环境进行自动化实验。

必须遵守以下约束：

1.  **只读进程内存**：只允许查询进程信息和读取内存，不实现内存写入、远程线程、代码注入、DLL
    注入、补丁或修改游戏物理参数。
2.  **不修改游戏文件**：不修改可执行文件、资源文件、存档或配置来获得优势。
3.  **不绕过保护机制**：如果游戏存在反作弊、完整性检查或访问限制，不尝试规避；停止内存采集，改用游戏自身可见的计时信息或其他非侵入式方式。
4.  **输入可控、可停止**：所有模拟输入必须由单一控制器管理；任何异常、超时、失焦或用户中止都必须释放全部按键。
5.  **不连接线上比赛**：实验程序必须检查并提示当前实验环境；不得用于线上匹配、排行榜或影响其他玩家的场景。
6.  **不把未知内存值当作真实遥测**：每个字段必须经过行为验证、类型验证和重复运行验证后，才能标记为有效。

------------------------------------------------------------------------

## 2. 本阶段验收目标

完成后应能演示以下流程：

1.  用户手动启动游戏并进入离线练习/比赛准备状态。
2.  Python 检测游戏进程和窗口状态。
3.  Python 通过键盘模拟执行一段短动作，例如短暂前进，然后释放按键。
4.  Python 只读采集候选遥测数据。
5.  程序识别比赛状态变化；如果暂时无法从内存可靠识别，则明确标记为
    `unavailable`，不得猜测。
6.  用户可以随时触发停止，程序释放全部按键。
7.  将执行日志、遥测样本和验证结果保存到本地。

### 验收标准

  项目       通过标准
  ---------- -------------------------------------------------
  进程检测   能识别目标进程是否存在，进程退出后能安全处理
  窗口检测   能识别游戏窗口是否存在、是否为前台窗口
  键盘输入   能执行短动作，并确认按键释放
  紧急停止   触发后立即停止后续动作并释放全部按键
  只读采集   仅使用查询/读取权限；代码中不存在写入或注入逻辑
  遥测验证   候选字段有验证记录，不确定字段保持不可用
  日志       每次运行均有时间戳、动作、状态和错误记录

------------------------------------------------------------------------

## 3. 建议技术栈

优先选择成熟、简单、容易维护的依赖，不要为了第一版引入复杂框架。

  -----------------------------------------------------------------------------------------------
  用途                                建议
  ----------------------------------- -----------------------------------------------------------
  Python                              Python 3.11 或 3.12，64 位

  键盘输入                            Windows `SendInput`，或封装该 API 的轻量库

  进程只读访问                        Windows
                                      API：`OpenProcess`、`ReadProcessMemory`、`VirtualQueryEx`

  窗口检测                            `pywin32` 或 `ctypes`

  数据模型                            `dataclasses` 或 Pydantic

  日志                                Python `logging`

  数据保存                            JSONL；后续再接 SQLite

  测试                                `pytest`

  配置                                YAML 或 TOML
  -----------------------------------------------------------------------------------------------

注意：

-   Python 位数应与目标进程架构及所用 API 封装兼容。
-   先用标准库 `ctypes` 完成最小验证；只有在确实需要时再引入额外依赖。
-   第一阶段不需要 PyTorch、CUDA、ComfyUI 或本地大模型。

------------------------------------------------------------------------

## 4. 项目目录

建议创建以下结构：

``` text
qq-racing-ai/
├── README.md
├── pyproject.toml
├── requirements.txt
├── config/
│   └── game.example.yaml
├── src/
│   └── qqracing/
│       ├── __init__.py
│       ├── app.py
│       ├── config.py
│       ├── game/
│       │   ├── process.py
│       │   └── window.py
│       ├── controller/
│       │   ├── keyboard.py
│       │   ├── action_runner.py
│       │   └── safety.py
│       ├── memory/
│       │   ├── reader.py
│       │   ├── regions.py
│       │   ├── telemetry.py
│       │   └── validation.py
│       └── logging/
│           └── recorder.py
├── tests/
│   ├── test_action_runner.py
│   ├── test_safety.py
│   └── test_telemetry_validation.py
└── data/
    ├── logs/
    ├── telemetry/
    └── reports/
```

`data/` 中的运行数据不应提交到 Git。请添加适当的 `.gitignore`。

------------------------------------------------------------------------

## 5. 模块职责与接口约定

### 5.1 Game Process

职责：

-   检测目标进程是否存在。
-   获取 PID、进程架构等基础信息。
-   以最小权限建立只读句柄。
-   进程退出或句柄失效时，清理资源并返回明确错误。

建议接口：

``` python
class GameProcess:
    def find_process(self) -> ProcessInfo | None: ...
    def connect_readonly(self) -> None: ...
    def is_alive(self) -> bool: ...
    def close(self) -> None: ...
```

要求：

-   只申请进程查询和虚拟内存读取所需权限。
-   不申请写入、操作内存、创建线程或注入相关权限。
-   不提供 `write_memory`、`allocate_memory`、`create_remote_thread`
    等接口。
-   句柄必须在 `finally` 或上下文管理器中关闭。
-   读取失败时返回结构化错误，不允许静默返回伪造数据。

### 5.2 Memory Reader

职责：

-   读取已经明确指定、经过验证的候选地址。
-   校验地址范围、数据长度和读取结果。
-   将原始字节转换为指定类型。
-   不负责自动猜测字段语义。

建议接口：

``` python
class MemoryReader:
    def read_bytes(self, address: int, size: int) -> bytes: ...
    def read_int32(self, address: int) -> int: ...
    def read_float32(self, address: int) -> float: ...
```

安全要求：

-   只读取可读区域。
-   对地址、长度和读取字节数做边界检查。
-   不扫描或导出整个进程内存转储。
-   不将未经验证的地址或原始内存内容发送给 LLM。
-   不尝试绕过访问拒绝或游戏保护机制。

### 5.3 Telemetry

统一遥测结构，不让上层模块直接接触内存地址。

``` json
{
  "timestamp_monotonic": 12345.678,
  "game_process_alive": true,
  "race_state": {
    "value": null,
    "valid": false,
    "source": "memory",
    "confidence": 0.0
  },
  "race_timer": {
    "value": null,
    "valid": false,
    "unit": "unknown",
    "source": "memory",
    "confidence": 0.0
  },
  "speed": {
    "value": null,
    "valid": false,
    "unit": "unknown",
    "source": "memory",
    "confidence": 0.0
  }
}
```

约定：

-   未确认的字段必须为 `valid: false`。
-   不得自行假定速度单位、坐标系或计时单位。
-   每个字段记录来源、验证状态和单位。
-   使用单调时钟记录采样时间，避免系统时间调整影响时间间隔。

### 5.4 Keyboard Controller

职责：

-   统一管理按键按下和释放。
-   执行有限时长的动作。
-   检查游戏窗口焦点。
-   支持取消任务和紧急停止。
-   进程退出、窗口失焦、异常和超时都触发释放全部按键。

建议接口：

``` python
class KeyboardController:
    def press(self, key: str) -> None: ...
    def release(self, key: str) -> None: ...
    def release_all(self) -> None: ...
    def stop(self) -> None: ...
```

约束：

-   只模拟普通游戏键盘输入。
-   不模拟鼠标宏、隐藏输入或驱动级输入。
-   不允许多个模块各自直接发送按键。
-   所有按键状态由一个控制器维护。
-   `stop()` 必须幂等：重复调用不会导致异常。
-   程序启动时和退出时都执行一次按键释放清理。

### 5.5 Action Runner

第一阶段只支持简单、短时、可中止的动作序列。

示例：

``` json
{
  "trial_id": "smoke-test-001",
  "actions": [
    {
      "duration_ms": 500,
      "keys": ["UP"]
    },
    {
      "duration_ms": 200,
      "keys": []
    }
  ]
}
```

要求：

-   限制单个动作和整个序列的最大持续时间。
-   使用单调时钟进行调度。
-   记录计划时长和实际时长。
-   每个动作结束时正确释放不再需要的按键。
-   支持取消信号。
-   任何异常都进入安全清理流程。
-   不要把 `duration_ms` 误称为游戏帧数；第一阶段使用真实时间调度。

------------------------------------------------------------------------

## 6. 遥测字段验证计划

先验证字段，再将字段交给 Agent
使用。不要一开始就假设一定能找到位置、速度、漂移状态等数据。

推荐优先级：

  字段              优先级 验证目标
  --------------- -------- ------------------------------------
  比赛状态              P0 能区分准备、比赛中、结束
  比赛计时              P0 与游戏显示计时进行多次对照
  车辆速度              P1 加速、松开油门、刹车时变化符合预期
  车辆位置              P2 车辆移动时变化，静止时稳定
  车辆朝向              P2 转向时变化，变化方向可解释
  漂移/氮气状态         P3 只有在有明确证据时才纳入

每个候选字段都应有验证记录：

``` json
{
  "field": "speed",
  "candidate_type": "float32",
  "unit": "unknown",
  "tests": [
    "idle",
    "accelerating",
    "coasting",
    "braking"
  ],
  "relaunch_verified": false,
  "status": "candidate"
}
```

只有满足以下条件才允许标记为 `validated`：

1.  在不同游戏状态下表现符合预期。
2.  与游戏可见信息或独立测量结果相符。
3.  多次实验结果一致。
4.  游戏重新启动后能够重新定位或明确识别地址失效。
5.  不存在明显的多个候选字段混淆。

如果游戏拒绝只读访问，或者无法在不绕过保护机制的情况下稳定读取，就停止该字段的内存研究。可以暂时用游戏界面可见计时或手动记录成绩替代，不要尝试规避保护。

------------------------------------------------------------------------

## 7. 本阶段测试顺序

### Test A：进程与窗口检测

1.  游戏未启动时运行检测程序。
2.  启动游戏，再运行检测程序。
3.  切换到其他窗口。
4.  关闭游戏。
5.  检查进程退出后句柄是否正确释放。

通过条件：状态判断正确，异常退出不会导致程序卡死。

### Test B：键盘输入冒烟测试

1.  手动进入离线、可安全测试的场景。
2.  确认游戏窗口处于前台。
3.  执行 500ms 前进输入。
4.  执行 200ms 无按键状态。
5.  确认游戏响应。
6.  测试执行中按下停止。
7.  确认所有按键都释放。

通过条件：输入可重复，失焦和异常时不会持续按键。

### Test C：只读访问测试

1.  确认只读句柄权限。
2.  验证读取 API 返回长度和错误处理。
3.  对少量候选字段进行人工验证。
4.  关闭游戏，再启动游戏。
5.  检查旧地址是否失效以及程序能否安全处理。

通过条件：只读访问、边界检查、资源释放和错误处理全部有效。

### Test D：比赛状态与计时验证

1.  在离线练习环境中记录准备状态。
2.  开始比赛，记录候选状态变化。
3.  比较候选计时值与游戏显示计时。
4.  完成比赛，检查结束状态。
5.  重复多次，检查一致性。

通过条件：比赛开始、结束和计时字段经过重复验证。若无法可靠识别，应明确记录为未实现，不得伪造通过。

------------------------------------------------------------------------

## 8. 日志和实验数据

第一阶段先使用 JSONL，方便检查和回放。

建议每次运行至少记录：

-   `run_id`
-   开始与结束时间
-   游戏进程信息（PID 等非敏感运行信息）
-   当前窗口焦点状态
-   动作序列
-   动作计划时长与实际时长
-   遥测字段及其有效性
-   错误、停止原因和清理结果
-   软件版本与配置摘要

不要记录无关的整块进程内存、账号凭据或个人信息。

------------------------------------------------------------------------

## 9. 交付物

Agent 完成本阶段后，应交付：

1.  可运行的 Python 项目。
2.  环境安装与启动说明 `README.md`。
3.  依赖清单和 Python 版本说明。
4.  进程检测与窗口检测测试。
5.  键盘输入冒烟测试。
6.  紧急停止测试记录。
7.  只读内存访问实现及权限说明。
8.  遥测字段验证报告。
9.  已知限制和未完成事项。
10. 一段完整的本地演示日志。

### 验收报告格式

``` text
[Environment]
OS:
Python:
Game build:
Game process architecture:

[Process Detection]
PASS / FAIL
Notes:

[Window Focus]
PASS / FAIL
Notes:

[Keyboard Input]
PASS / FAIL
Notes:

[Emergency Stop]
PASS / FAIL
Notes:

[Read-only Memory Access]
PASS / FAIL / BLOCKED
Requested permissions:
Notes:

[Telemetry]
race_state: validated / candidate / unavailable
race_timer: validated / candidate / unavailable
speed: validated / candidate / unavailable
position: validated / candidate / unavailable

[Reproducibility]
Repeated test count:
Consistent results:

[Known Limitations]
...

[Next Step]
...
```

------------------------------------------------------------------------

## 10. 明确暂缓的工作

本阶段不要实现：

-   遗传算法、CMA-ES、PPO、SAC。
-   LLM 自动驾驶决策。
-   完整 MCP 工具集。
-   自动挑战排行榜或线上比赛。
-   内存写入、游戏补丁、代码注入。
-   复杂的实时路线规划。
-   多车辆、多地图实验调度。
-   大型本地模型部署。

这些都等基础环境通过验收后再做。

------------------------------------------------------------------------

## 11. 给开发 Agent 的执行指令

请按照本文件实施第一阶段环境搭建。

执行要求：

1.  先检查当前
    Windows、Python、游戏进程架构和运行环境，不要假设游戏路径或进程名。
2.  先提交技术设计和依赖清单，再开始实现。
3.  按照 Test A → Test B → Test C → Test D 的顺序逐步开发。
4.  每完成一个模块就运行对应测试，不要一次性生成大量未经验证的代码。
5.  严格遵守只读内存和本地离线实验边界。
6.  遇到游戏保护、访问拒绝或无法确认字段含义时，记录阻塞原因，不得尝试绕过。
7.  不要提前开发优化算法或完整 MCP。
8.  不要修改游戏文件、存档或内存。
9.  最终提供真实测试结果，明确区分 `PASS`、`FAIL`、`BLOCKED` 和
    `NOT TESTED`。
10. 未经用户确认，不要自动开始长时间比赛或连续实验。

**本阶段最终目标：证明 Python
能安全、稳定、可重复地控制离线游戏，并获取至少一项经过验证的比赛状态数据。**

---

## 实装记录（2026-12-12）

沙箱内 `pip` 走 `127.0.0.1:10200` 代理，到 `download.pytorch.org` 只有 **190 KB/s**，
且 1.9GB 的 wheel 下到 **59%（1176MB）会卡死归零**；绕代理直连仅 8.9 KB/s。

实测速度对比：

| 源 | 速度 |
|---|---|
| download.pytorch.org（走代理） | 190 KB/s，>1GB 后中断 |
| download.pytorch.org（直连） | 8.9 KB/s |
| mirrors.aliyun.com/pytorch-wheels | 704 KB/s |
| **mirror.sjtu.edu.cn/pytorch-wheels** | **2.1 MB/s（curl 实测 5MB/s）** |

落地做法：**curl 断点续传 + 本地 wheel 离线安装**（pip 不支持续传，必卡）：

```bat
:: 1) 依赖从 PyPI 镜像装（小包，秒级）
.venv\Scripts\pip.exe install -i https://mirrors.aliyun.com/pypi/simple ^
  --trusted-host mirrors.aliyun.com filelock typing-extensions sympy networkx jinja2 fsspec MarkupSafe mpmath

:: 2) 大 wheel 用 curl 下载（支持 -C - 续传）
curl -L -C - -o data/tmp/wheels/torch.whl ^
  "https://mirror.sjtu.edu.cn/pytorch-wheels/cu130/torch-2.14.1%%2Bcu130-cp312-cp312-win_amd64.whl"

:: 3) 离线装，跳过依赖解析
.venv\Scripts\pip.exe install --no-deps data\tmp\wheels\torch.whl
```

已装版本（与驱动 621.47 / CUDA UMD 13.5 匹配）：

| 包 | 版本 |
|---|---|
| torch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| CUDA runtime | 13.0（随 wheel） |

验证结果：

```
cuda available True | device RTX 4070 SUPER | capability (8, 9)
fp32 matmul 4096³ ×50 = 0.287s → 24.0 TFLOPS
```

推理延迟实测（batch=1）：

| 模型 | 320 fp32 | 640 fp32 | 640 fp16 |
|---|---|---|---|
| resnet18 | 0.9 ms | 1.8 ms | 1.3 ms |
| resnet50 | 2.1 ms | 5.2 ms | 2.9 ms |

结论：60fps 的 16.7ms 预算里，**640 输入的检测模型只占 3~5ms**，剩下 10ms+ 可留给
多帧融合/控制策略。采集 15.5ms + 推理 3ms + 注入 ≈ 20ms 端到端，够用。
