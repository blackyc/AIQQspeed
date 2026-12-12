# 标注层（labeling）

独立的标注工作区。**只负责把采集帧变成训练标签**，不碰采集、不碰训练、不碰游戏。

主项目（`../`）只通过两个接口与本层交互：

| 方向 | 路径 | 说明 |
|---|---|---|
| 入 | `../data/runs/*/frames/*.jpg` | 采集层产出的原始帧，本层只读 |
| 出 | `dataset/` + `exports/` | 标注结果与导出数据集，主项目只读 |

## 目录

```
labeling/
  AGENT.md              给独立 AI 会话的提示（只有标注上下文）
  schema.yaml           标签体系：类别 id / 几何类型 / 颜色
  tools/
    export_frames.py    从采集产物抽帧 -> dataset/images（去重、只留比赛帧）
    to_yolo.py          标注 JSON -> YOLO 数据集（det / seg）+ train-val 划分
    check_labels.py     标注质量检查
  dataset/
    images/             待标注 / 已标注的帧（1280x800）
    labels/             与 images 同名的 X-AnyLabeling .json
  exports/              to_yolo.py 产出的 YOLO 数据集
```

## 工作流

```bat
:: 1) 抽帧（默认 120 张，只留赛道帧，自动去重）
.venv\Scripts\python.exe -m labeling.tools.export_frames --runs 3 --per-run 40

:: 2) 用 X-AnyLabeling 打开 dataset/images 逐张标（schema.yaml 里的类别）

:: 3) 质检
.venv\Scripts\python.exe -m labeling.tools.check_labels

:: 4) 导出 YOLO
.venv\Scripts\python.exe -m labeling.tools.to_yolo
```

## 为什么单独一个文件夹

标注任务和主项目（采集/注入/训练）是**两套完全不同的上下文**。给外部 AI 会话
塞整份项目说明会导致它跑去改采集代码或输出训练脚本。这里用 `AGENT.md` 把范围
锁死在"看图打框"这一件事上，schema 与坐标系都写在文件夹内，不依赖外部记忆。

## 标注原则（重要）

1. **框要贴紧，不留白。** 宁可小 1~2px，不要框进去背景。
2. **遮挡按可见轮廓标。** 车道被墙挡住的部分不标，模型学的是可见区域。
3. **远处小目标小于 8px 不标。** 这类样本对控制没有信息量，标了反而成为噪声。
4. **同一对象跨帧保持一致。** 连续 5 帧的同一辆车，框应稳定，不要忽大忽小。
5. **拿不准就跳过。** 不标比标错好；错标会直接污染损失函数。

## X-AnyLabeling 配置

安装（独立于本项目依赖，建议单独的 venv；装进项目 venv 会引入 PyQt 冲突）：

```bat
pip install anylabeling
anylabeling
```

打开时的两点设置：

1. **文件 → 打开目录** 选 `labeling/dataset/images`，它会自动在同级找 `labels/`
2. **保存格式** 选 `X-AnyLabeling`（默认），标签文件落到 `labels/<同名>.json`

类别不要手输，用 `导入标签` 加载一份由 schema 生成的 `classes.txt`（类名必须与
`schema.yaml` 的 `name` 完全一致，顺序对应 id）。生成命令：

```bat
.venv\Scripts\python.exe -c "import yaml;d=yaml.safe_load(open('labeling/schema.yaml',encoding='utf-8'));open('labeling/classes.txt','w',encoding='utf-8').write('\n'.join(c['name'] for c in sorted(d['classes'],key=lambda x:x['id'])))"
```

标注快捷键建议：`R` 矩形、`P` 多边形、`D` 下一张、`A` 上一张、`Ctrl+S` 保存。
`road` 用多边形沿路缘点，10~16 个点足够，点太密反而过拟合帧间抖动。

## 已知限制

当前 `dataset/images` 里的帧集中在**起跑线附近**（车静止、速度 000）。原因是采集侧
目前只会按住 UP，约 40s 就撞墙卡死，没有中段弯道样本。补齐方式有二：

- 人工跑几圈好成绩，用 `tools/race_loop.py` 只录不控（`--key ""`）拿到干净演示帧
- 或先标注现有起跑帧把流程跑通，等采集侧能跑完整圈再扩样本

## 已装好的启动方式（2026-12-13）

X-AnyLabeling 独立装在 `C:/Users/tabe/Desktop/X-AnyLabeling`（**独立的 venv**，
不污染项目环境）：anylabeling 0.4.44 + PyQt6 6.12.1 + onnxruntime 1.32.0 + osam(SAM)。

直接双击：

```bat
labeling\start_anylabeling.bat
```

等价命令（已内置到 bat 里）：

```bat
anylabeling labeling\dataset\images ^
  --labels labeling\classes.txt ^
  --output labeling\dataset\labels ^
  --autosave --nodata --validatelabel exact --theme dark
```

参数含义：

| 参数 | 作用 |
|---|---|
| `--labels classes.txt` | 锁定 8 个类名，不允许手输错字 |
| `--output` | 标注 JSON 和图片同目录分离，机器可读路径固定 |
| `--autosave` | 切图自动存，避免手滑丢框 |
| `--nodata` | **不把图片 base64 塞进 JSON**，否则每个 json 几 MB |
| `--validatelabel exact` | 类别必须精确匹配 classes.txt |

`classes.txt` 由 `schema.yaml` 生成，改 schema 后重新生成一次：

```bat
.venv\Scripts\python.exe -c "import yaml;d=yaml.safe_load(open('labeling/schema.yaml',encoding='utf-8'));open('labeling/classes.txt','w',encoding='utf-8').write('\n'.join(c['name'] for c in sorted(d['classes'],key=lambda x:x['id']))+'\n')"
```
