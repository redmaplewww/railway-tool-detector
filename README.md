# 铁路工器具视觉识别（V5）

基于 YOLO + ResNet50 的 13 类铁路工器具检测与计数发布包，面向现场照片的**多工具识别、计数与标注图输出**。本仓库只包含推理与部署所需内容（模型权重、推理代码、本地 Web 测试台），不含训练数据集与训练脚本。

## 识别类别（13 类）

| ID | 英文类名 | 中文名 |
|---:|---|---|
| 0 | adjustable_wrench_12 | 12 寸活动扳手 |
| 1 | adjustable_wrench_18 | 18 寸活动扳手 |
| 2 | combination_pliers | 钢丝钳 |
| 3 | chipping_hammer | 剁锤 / 凿锤 |
| 4 | feeler_gauge | 塞尺 |
| 5 | cable_grip | 卡线器 |
| 6 | angle_grinder | 角磨机 |
| 7 | die_grinder | 直磨机 / 电磨 |
| 8 | blower | 吹风机 |
| 9 | torque_wrench | 扭矩扳手 |
| 10 | long_pick_hammer | 长柄镐锤 |
| 11 | impact_wrench | 冲击扳手 |
| 12 | track_gauge | 轨距尺 |

## 推理流程

1. YOLO 在 1280 与 1920 两个尺度生成候选框（最多边 1920，候选阈值默认 0.02）。
2. ResNet50 对每个候选做 13 类复核，替换检测器类别。
3. 按类别做 IoU 去重，并抑制孤立低证据候选。
4. 塞尺专用增强：稀疏场景误报门控；当已确认至少 5 个其他工具但缺少塞尺时，触发 640px 切片回退（最长边 2560，25% 重叠）。
5. 输出计数 JSON 与带框标注图。

## 快速开始

### 方式一：Docker（推荐）

```bash
docker compose up --build
```

浏览器打开 <http://127.0.0.1:8091>，上传图片即可。CPU 推理，无需显卡。

Dockerfile 默认使用国内镜像源（清华 PyPI、上海交大 PyTorch CPU 轮子）；海外环境可覆盖：

```bash
docker build \
  --build-arg PIP_INDEX=https://pypi.org/simple \
  --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu \
  -t railway-tool-detector .
```

### 方式二：本地 Python

要求 Python 3.10+。

```bash
pip install -r requirements.txt
cd testbench
python app.py
```

默认读取 `../model` 下的权重，访问 <http://127.0.0.1:8000>。
可用环境变量覆盖：

```bash
MODEL_DIR=/path/to/model PORT=8091 DEVICE=cpu python app.py
```

### 命令行单图推理

```bash
python model/infer_v2.py -i samples/standard_13tools.jpg
```

结果写入 `model/outputs_v2/`：`*_result.jpg` 为标注图，`*_result.json` 为明细。
常用参数：`--det-conf 0.03`、`--imgsz 1280 1920`、`--max-side 1920`、`--device cpu`。

## HTTP 接口

- `GET /api/health`：模型版本、类别、设备、加载耗时。
- `POST /api/predict`：JSON `{"image": "data:image/jpeg;base64,...", "det_conf": 0.03}`，返回计数与检测明细。
- `GET /results/<id>.jpg`：带框结果图。

## 验证结果（V5）

| 指标 | V4 | V5 |
|---|---:|---:|
| 24 张分层测试精确匹配 | 8/24 | 12/24 |
| 类别存在召回 | 153/164 (93.3%) | 156/164 (95.1%) |
| 塞尺召回 | 9/13 (69.2%) | 12/13 (92.3%) |
| 已知污渍误报 | 2 | 0 |
| 环境图零检出 | 76/76 | 76/76 |

标注图与明细见 `model/reports/`。标准 13 工具样例图可复现 13/13 计数。

## 目录结构

```
.
├── model/
│   ├── infer_v2.py          # V5 命令行入口
│   ├── prelabel_core.py     # 分类复核、筛选、去重
│   ├── feeler_fallback.py   # 塞尺门控与切片回退
│   ├── weights/
│   │   ├── yolo_large.pt    # 13 类 YOLO 检测器
│   │   ├── classifier.pt    # ResNet50 分类复核器
│   │   └── feeler_gate.pt   # 塞尺二分类门控
│   └── reports/             # 验证明细与报告
├── testbench/               # 本地 Web 测试台
├── samples/                 # 示例图片
├── docs/                    # 部署与验收说明
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 已知边界

- 训练数据以单工具近景为主，远景、多工具同框、遮挡场景的召回有限。
- 24 张分层测试用于能力边界展示，不是随机独立测试集；以上指标不应表述为泛化 mAP。
- 公网部署时推理机需在线；本地 CPU 单图约数秒级（含双尺度检测与复核）。
- 权重总计约 200 MB，已直接纳入仓库（单文件均小于 GitHub 100 MB 限制）。

## 说明

本仓库未附带开源许可证。如需对外复用，请先与作者确认授权方式。
