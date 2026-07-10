# SANet

本仓库是基于 R50-FPN、SA Module 和 RA Module 的遥感目标检测工程。

如果需要理解模型结构，优先阅读：

- [模型实现说明.md](./模型实现说明.md)：完整解释 Backbone、SA、RA、检测头、训练和推理流程。
- [models/README_SA.md](./models/README_SA.md)：说明硬分配 SA 与软分配 SA 的区别。

当前主线文件：

```text
models/SANet.py              # 顶层模型：Backbone + SA + RA
models/SA_RA.py              # 硬分配 SA、RA、torchvision 检测头
models/FPN/r50_fpn.py        # ResNet50 + FPN Backbone
train.py                     # 阶段一训练入口
train_continue.py            # 从阶段一权重继续训练
evaluate.py                  # 验证集检测评估
evaluate_sa_diagnostics.py   # SA 路由诊断
test.py                      # 大图滑窗推理示例
paths.py                     # 路径、类别数、权重路径配置
```

---

## 一、数据集目录要求

当前代码读取 YOLO 水平框格式数据，默认数据根目录是：

```text
/mnt/md0/cyk/data
```

期望目录结构：

```text
data/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

图像和标签必须同名：

```text
images/train/xxx.jpg
labels/train/xxx.txt
```

标签格式为 YOLO 归一化水平框：

```text
class_id x_center y_center width height
```

其中 `class_id` 是 `0~24`。代码会自动映射为 torchvision 检测标签 `1~25`，因为 `0` 保留为背景类。

---

## 二、路径配置

路径统一在 `paths.py` 中配置，也支持环境变量覆盖。

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `SANET_DATA_ROOT` | `/mnt/md0/cyk/data` | 数据集根目录 |
| `SANET_OUTPUT_DIR` | `SANet/outputs` | 权重和评估结果输出目录 |
| `SANET_RUNS_DIR` | `SANet/runs` | TensorBoard 日志目录 |
| `SANET_MODEL_INPUT_SIZE` | `1024` | 模型输入尺寸 |
| `SANET_STAGE1_BEST` | `outputs/sanet_r50fpn_data_best.pth` | 阶段一/默认评估权重 |
| `SANET_CONTINUE_BEST` | `outputs/sanet_r50fpn_continue_best.pth` | 续训最优权重 |

如果数据集路径不是默认路径，训练前设置：

```bash
export SANET_DATA_ROOT=/path/to/data
```

如果权重路径不是默认路径，测试或评估前设置：

```bash
export SANET_STAGE1_BEST=/path/to/sanet_r50fpn_data_best.pth
```

---

## 三、训练命令

进入项目并激活环境：

```bash
cd /mnt/md0/cyk/SANet
conda activate mmfs
```

阶段一训练：

```bash
CUDA_VISIBLE_DEVICES=0 python -u train.py
```

如果数据路径不同：

```bash
export SANET_DATA_ROOT=/path/to/data
CUDA_VISIBLE_DEVICES=0 python -u train.py
```

从已有阶段一权重继续训练：

```bash
CUDA_VISIBLE_DEVICES=0,1 python -u train_continue.py \
  --resume outputs/sanet_r50fpn_data_best.pth \
  --epochs 36 \
  --batch-size 8
```

训练输出默认保存到：

```text
outputs/
  sanet_r50fpn_data_best.pth
  sanet_r50fpn_continue_best.pth

runs/
  sanet_r50fpn_stage1/
  sanet_r50fpn_continue/
```

---

## 四、测试命令

`test.py` 用于加载训练好的权重，对普通图或大图做滑窗推理，并将检测框画到图上。

运行前先进入项目并激活环境：

```bash
cd /mnt/md0/cyk/SANet
conda activate mmfs
```

默认测试命令：

```bash
CUDA_VISIBLE_DEVICES=0 python -u test.py
```

`test.py` 默认加载：

```text
outputs/sanet_r50fpn_data_best.pth
```

如果权重放在其他位置：

```bash
export SANET_STAGE1_BEST=/path/to/sanet_r50fpn_data_best.pth
CUDA_VISIBLE_DEVICES=0 python -u test.py
```

`test.py` 当前内部写了测试图片路径，使用其他图片时需要修改脚本中的：

```python
img1_path = "..."
img2_path = "..."
```

测试结果默认保存到：

```text
outputs/results/
```

---

## 五、评估与诊断命令

进入项目并激活环境：

```bash
cd /mnt/md0/cyk/SANet
conda activate mmfs
```

普通验证集评估：

```bash
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py
```

SA 路由诊断：

```bash
CUDA_VISIBLE_DEVICES=0 python -u evaluate_sa_diagnostics.py
```

只诊断 SA 分类能力：

```bash
CUDA_VISIBLE_DEVICES=0 python -u evaluate_sa_diagnostics.py --sa-only
```

诊断结果默认写入：

```text
outputs/sa_diagnostics.json
outputs/sa_diagnostics_sa_only.json
```

---

## 六、模型结构速览

```text
images
  ↓
R50-FPN Backbone
  ↓
features["0"], features["1"], features["2"], features["3"]
  ↓
SA Module 使用 features["3"] 预测 patch 类型：
  0 背景 / 1 小目标占优 / 2 大目标占优
  ↓
RA Module 路由：
  0 → 空结果
  1 → precision detector，anchors=(16,32,64,128)
  2 → speed detector，anchors=(128,256,512,1024)
  ↓
Faster R-CNN 风格检测结果
```

更详细的模块级解释见 [模型实现说明.md](./模型实现说明.md)。
