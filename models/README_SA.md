# SA 模块：硬分配 vs 软分配

本目录提供两套 **Situation-Aware (SA)** 实现，**RA 检测头共用** `SA_RA.RAModule` / `TorchvisionDetectorHead`。

| 文件 | SA 实现 | 说明 |
|------|---------|------|
| `SA_RA.py` | 硬分配（原版） | ASAM `argmax` → DGFUM 硬 mask |
| `SA_RA_soft.py` | 软分配（推荐实验） | ASAM `softmax` → DGFUM 全程概率权重 |
| `SANet.py` | 硬 SA + R50-FPN | 当前 `train.py` / `evaluate.py` 默认 |
| `SANet_soft.py` | 软 SA + R50-FPN | 新训练或对比实验时使用 |

---

## 1. 硬分配（`SA_RA.py`）

### 数据流

```
F_feat → ASAM.conv → argmax → semantic_ids (硬标签图)
       → DGFUM(F_feat, semantic_ids)  按硬 mask 聚类/图更新
       → SDM → patch logits (0/1/2)
推理: argmax(patch logits) → RA 选 precision / speed 头
```

### 特点

- **ASAM→DGFUM 不可导**：`argmax` 阻断梯度，`ASAM.conv` 难以从 `loss_sa` 反传学到合理语义划分。
- **DGFUM 图矩阵** `M = exp(-γ·dist)` 未做行归一化，节点更新尺度可能不稳定。
- **SDM→RA** 仍用 `cross_entropy` + 推理 `argmax`，与软版相同。

### 使用

```python
from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
```

`train.py`、`evaluate.py`、`test.py` 当前均为该组合。

---

## 2. 软分配（`SA_RA_soft.py`）

### 数据流

```
F_feat → ASAM.conv → softmax → probs (B, 3, H, W)   # 训练/推理一致，不用 argmax
       → DGFUMSoft(F_feat, probs)  软加权节点 + softmax 图传播
       → SDM → patch logits (0/1/2)
推理: argmax(patch logits) → RA 硬路由   # 仅场景分类这一步离散
```

### 设计原则

| 环节 | 训练 | 推理 | 原因 |
|------|------|------|------|
| ASAM → DGFUM | **softmax 权重** | **softmax 权重** | 可导 + 避免 train/infer 特征分布不一致 |
| SDM → RA 路由 | CE + 真值 `sa_labels`（训练） | **`argmax` 硬路由** | 检测头离散二选一，与论文 RA 一致 |

**不要**在推理里对 ASAM 输出做 `argmax` 再进 DGFUM；**可以**对 SDM 的 patch logits 做 `argmax` 选检测头。

### 使用

```python
from models.SA_RA_soft import SAModuleSoft, RAModule, TorchvisionDetectorHead
from models.SANet_soft import SANetSoft, build_sanet_soft

# 方式 A：手动拼装（与 train.py 相同结构）
sa_module = SAModuleSoft(in_channels=256)
# ... precision_det, speed_det, RAModule ...
model = SANetSoft(sa_module=sa_module, ra_module=ra_module)

# 方式 B：一键构建
model = build_sanet_soft(num_classes=38)
```

在 `train.py` 中切换示例（自行改 import，不强制改仓库默认）：

```python
# from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
# from models.SANet import SANet
from models.SA_RA_soft import SAModuleSoft, RAModule, TorchvisionDetectorHead
from models.SANet_soft import SANetSoft as SANet
# ...
sa_module = SAModuleSoft(in_channels=in_channels)
base_model = SANet(sa_module=sa_module, ra_module=ra_module)
```

---

## 3. 权重兼容性

软版与硬版 **参数量与键名对齐**（便于从 `sanet_r50fpn_best.pth` 迁移）：

| 子模块 | 硬版键名 | 软版键名 |
|--------|----------|----------|
| ASAM | `sa_module.asam.conv.*` | `sa_module.asam.conv.*` |
| DGFUM | `sa_module.dgfum.mahalanobis_transform.*` | 相同 |
| SDM | `sa_module.sdm.*` | 相同 |
| RA / Backbone | 相同 | 相同 |

加载旧权重：

```python
state = torch.load("outputs/sanet_r50fpn_best.pth", map_location="cpu")
model = build_sanet_soft()
missing, unexpected = model.load_state_dict(state, strict=False)
print("missing:", missing)
print("unexpected:", unexpected)
```

`strict=False` 一般可完整加载 SA/RA/Backbone；软版 DGFUM 前向不同，**建议微调若干 epoch** 让 DGFUM 适应软传播。

---

## 4. 辅助接口与诊断

```python
logits, pixel_probs = model.sa_module.forward_with_aux(sa_features)
# pixel_probs: (B, 3, H, W)，可视化语义软图
```

继续用 `evaluate_sa_diagnostics.py`（已适配 `/mnt/md0/cyk/data` YOLO 验证集）对比：

- 端到端 mAP（预测 SA 路由）
- Oracle mAP（真值 SA 路由）
- SA 准确率 / 混淆矩阵

软 SA 训练后，若 **Oracle − 端到端** 差距缩小，说明 SA 路由改善；若 **端到端 mAP** 整体上升，说明特征链路生效。

---

## 5. 选型建议

| 场景 | 建议 |
|------|------|
| 沿用已有硬 SA 权重、只做检测评估 | 保持 `SA_RA.py` + `SANet.py` |
| 新训练、复现论文 SA 思想、缓解 SA 不可导 | 使用 `SA_RA_soft.py` + `SANet_soft.py` |
| 对比实验 | 固定数据与 RA 头，只换 SA 模块，跑同一套 `evaluate.py` / `evaluate_sa_diagnostics.py` |

---

## 6. 文件一览

```
models/
  SA_RA.py          # 硬：ASAM(argmax) + DGFUM(hard)
  SA_RA_soft.py     # 软：ASAMSoft + DGFUMSoft + SAModuleSoft
  SANet.py          # 硬 SA 顶层
  SANet_soft.py     # 软 SA 顶层 + build_sanet_soft()
  README_SA.md      # 本说明
```
