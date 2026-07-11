#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
# ==========================================
# 必须写在 import torch 之前；如需指定显卡，可在命令前设置 CUDA_VISIBLE_DEVICES。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# ==========================================
import cv2
import torch
import torch.nn as nn
import torchvision
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import gc

# ==========================================
# 🌟 OOM 防御与底层性能优化开关
# ==========================================
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1" 
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
import logging
logging.getLogger().setLevel(logging.ERROR)

cv2.setNumThreads(0)
# 固定 1024 输入理论上可用 benchmark，但单卡 R50-FPN 反传时可能触发 cuDNN 内部错误。
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
# ==========================================

from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
from dataset.FAIR1M_Patch_Dataset import FAIR1M_SANet_Dataset
from paths import (
    OUTPUT_DIR,
    RUNS_DIR,
    TRAIN_IMG_DIR,
    VAL_IMG_DIR,
    TRAIN_LABEL_DIR,
    VAL_LABEL_DIR,
    STAGE1_BEST,
    NUM_DATASET_CLASSES,
    NUM_DETECTOR_CLASSES,
    MODEL_INPUT_SIZE,
)
from fair1m_labels import FAIR1M_CLASSES_LIST


def _checkpoint_compatible_with_r50_fpn(state_dict):
    """旧版 backbone 为 Sequential（backbone.0.*）；R50-FPN 含 backbone.fpn.*"""
    keys = state_dict.keys()
    has_fpn = any(k.startswith("backbone.fpn.") for k in keys)
    has_old_seq = any(k.startswith("backbone.0.") for k in keys)
    return has_fpn and not has_old_seq


def try_resume_r50fpn(model, ckpt_path):
    if not os.path.exists(ckpt_path):
        return False
    state_dict = torch.load(ckpt_path, map_location="cpu")
    if not _checkpoint_compatible_with_r50_fpn(state_dict):
        print(f"[!] 跳过不兼容权重（非 R50-FPN）: {ckpt_path}")
        print("[*] 将从零开始训练；旧权重请保留在 zyd 目录，勿放到 cyk/outputs。")
        return False
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        print(f"[!] 跳过不兼容权重: {ckpt_path}")
        print(f"    原因: {exc}")
        print("[*] 当前数据集为 25 类，旧数据集检测头类别数不一致时需要重新训练。")
        return False
    print(f"[+] 已加载 R50-FPN 断点: {ckpt_path}")
    return True

# ==========================================
# 🌟 多卡防崩溃外挂 (ParallelLossWrapper)
# ==========================================
class ParallelLossWrapper(nn.Module):
    def __init__(self, model):
        super(ParallelLossWrapper, self).__init__()
        self.model = model

    def forward(self, images, targets=None, sa_labels=None):
        outputs = self.model(images, targets, sa_labels)
        if self.training and isinstance(outputs, dict):
            total_loss = sum(loss for loss in outputs.values())
            sa_loss = outputs.get('loss_sa', torch.tensor(0.0, device=total_loss.device))
            return total_loss, sa_loss
        return outputs

# ==========================================
# 🌟 极速在线评估器 (Fast Evaluator)
# ==========================================
class FastEvaluator:
    """按小类等权统计检测指标（初赛口径）。

    每个小类先独立累计 TP/FP/FN，再对 25 个小类的指标做宏平均，
    避免样本数多的小类主导验证集指标。虚警率定义为 FP / (TP + FP)。
    """
    def __init__(self, iou_thresh=0.5, conf_thresh=0.5):
        self.iou_thresh = iou_thresh
        self.conf_thresh = conf_thresh
        self.reset()

    def reset(self):
        self.class_stats = {
            class_id: {"tp": 0, "fp": 0, "fn": 0}
            for class_id in range(1, NUM_DETECTOR_CLASSES)
        }
        self.total_iou = 0.0
        self.match_count = 0

    def update(self, preds, targets):
        for p, t in zip(preds, targets):
            p_boxes, p_labels, p_scores = p['boxes'], p['labels'], p['scores']
            t_boxes, t_labels = t['boxes'], t['labels']

            keep = p_scores >= self.conf_thresh
            p_boxes, p_labels, p_scores = p_boxes[keep], p_labels[keep], p_scores[keep]

            if len(t_boxes) == 0:
                for label in p_labels.tolist():
                    self.class_stats[int(label)]["fp"] += 1
                continue
            if len(p_boxes) == 0:
                for label in t_labels.tolist():
                    self.class_stats[int(label)]["fn"] += 1
                continue

            sort_idx = torch.argsort(p_scores, descending=True)
            p_boxes, p_labels = p_boxes[sort_idx], p_labels[sort_idx]

            ious = torchvision.ops.box_iou(p_boxes, t_boxes)

            matched_gt = set()
            for p_idx, p_lbl in enumerate(p_labels):
                best_iou = 0.0
                best_gt_idx = -1
                
                for t_idx, t_lbl in enumerate(t_labels):
                    if t_idx in matched_gt:
                        continue
                    if p_lbl == t_lbl and ious[p_idx, t_idx] > best_iou:
                        best_iou = ious[p_idx, t_idx]
                        best_gt_idx = t_idx

                if best_iou >= self.iou_thresh:
                    self.class_stats[int(p_lbl)]["tp"] += 1
                    self.total_iou += best_iou.item()
                    self.match_count += 1
                    matched_gt.add(best_gt_idx)
                else:
                    self.class_stats[int(p_lbl)]["fp"] += 1

            for t_idx, t_lbl in enumerate(t_labels):
                if t_idx not in matched_gt:
                    self.class_stats[int(t_lbl)]["fn"] += 1

    def compute(self):
        # 若验证集恰好没有某个小类的 GT，该类召回率无定义，不能把它当作
        # 0 拉低宏平均；会在下方打印明确警告。正式验证集应覆盖全部 25 类。
        recall_values = []
        false_alarm_values = []
        per_class = []
        for class_id, stats in self.class_stats.items():
            tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
            gt_count = tp + fn
            pred_count = tp + fp
            recall_i = tp / gt_count if gt_count else None
            # 没有该类检出框时不存在虚警；按 0 计，且仍保留该小类的权重。
            false_alarm_i = fp / pred_count if pred_count else 0.0
            if recall_i is not None:
                recall_values.append(recall_i)
            false_alarm_values.append(false_alarm_i)
            per_class.append({
                "class_id": class_id,
                "name": FAIR1M_CLASSES_LIST[class_id - 1],
                "tp": tp, "fp": fp, "fn": fn,
                "recall": recall_i,
                "false_alarm_rate": false_alarm_i,
            })

        recall = sum(recall_values) / len(recall_values) if recall_values else 0.0
        false_alarm_rate = sum(false_alarm_values) / len(false_alarm_values)
        precision = 1.0 - false_alarm_rate
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        miou = self.total_iou / (self.match_count + 1e-6) if self.match_count > 0 else 0.0
        return precision, recall, false_alarm_rate, f1, miou, per_class

# ==========================================
# 🌟 早停策略监控器 (带新手保护期)
# ==========================================
class EarlyStopping:
    def __init__(self, patience=8, min_delta=0.0005, start_epoch=10):
        self.patience = patience       
        self.min_delta = min_delta     
        self.counter = 0               
        self.best_score = None          
        self.early_stop = False
        self.start_epoch = start_epoch # 新手保护期：在这个 Epoch 之前绝对不早停

    def __call__(self, current_score, epoch):
        if self.best_score is None:
            self.best_score = current_score
            return False

        if current_score < self.best_score + self.min_delta:
            self.counter += 1
            # 只有过了保护期，才打印警告并允许早停
            if epoch >= self.start_epoch:
                print(f"    [EarlyStop] ⚠️ 验证集 F1-Score 未见显著提升，早停耐心值: {self.counter}/{self.patience}")
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                print(f"    [EarlyStop] 🛡️ 处于新手保护期 (Epoch {epoch} < {self.start_epoch})，暂时忽略指标停滞。")
        else:
            self.best_score = current_score
            self.counter = 0

        return self.early_stop

def train_sanet():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_epochs = 48
    batch_size = 8
    num_workers = 8      
    
    save_dir = OUTPUT_DIR
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    log_dir = os.path.join(RUNS_DIR, "sanet_r50fpn_stage1")
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[*] TensorBoard 日志已开启，将保存至: {log_dir}")

    print("=== 初始化 SANet 模型 ===")
    in_channels = 256
    sa_module = SAModule(in_channels=in_channels)
    num_classes = NUM_DETECTOR_CLASSES
    print(f"[*] 当前数据集类别数: {NUM_DATASET_CLASSES}，检测头类别数(含背景): {num_classes}")

    precision_det = TorchvisionDetectorHead(in_channels=in_channels, num_classes=num_classes, anchor_sizes=(16, 32, 64, 128))
    speed_det = TorchvisionDetectorHead(in_channels=in_channels, num_classes=num_classes, anchor_sizes=(128, 256, 512, 1024))
    ra_module = RAModule(precision_detector=precision_det, speed_detector=speed_det)
  
    base_model = SANet(sa_module=sa_module, ra_module=ra_module)
    base_model = base_model.float()

    # 断点续训：仅加载 cyk/outputs 下与 R50-FPN 兼容的权重
    best_save_path = STAGE1_BEST
    if not try_resume_r50fpn(base_model, best_save_path):
        print("[*] 🆕 将从零开始训练 R50-FPN (Training from Scratch)")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache() 
        
    wrapped_model = ParallelLossWrapper(base_model)
    
    if torch.cuda.device_count() > 1:
        print(f"[+] 霸气！检测到 {torch.cuda.device_count()} 张可用显卡，已自动开启 DataParallel 满血并行！当前文件train.py")
        model = nn.DataParallel(wrapped_model)
    else:
        model = wrapped_model
        
    model.to(device)
    print("[+] 模型加载完成！")
    
    print("=== 加载当前 YOLO 数据集 (包含验证集) ===")
    train_dataset = FAIR1M_SANet_Dataset(
        json_path=TRAIN_LABEL_DIR,
        img_dir=TRAIN_IMG_DIR,
        input_size=MODEL_INPUT_SIZE,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, collate_fn=FAIR1M_SANet_Dataset.collate_fn
    )
    
    val_dataset = FAIR1M_SANet_Dataset(
        json_path=VAL_LABEL_DIR,
        img_dir=VAL_IMG_DIR,
        input_size=MODEL_INPUT_SIZE,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True, collate_fn=FAIR1M_SANet_Dataset.collate_fn
    )
    
    print("=== 配置优化器与动态学习率 (Cosine Annealing) ===")
    # 单卡 batch_size=8 时沿用 0.02 容易把新 FPN/SA 训练发散到 NaN。
    optimizer = optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=1e-4)
    # 🌟 将死板的 MultiStepLR 换成了高级的余弦退火，eta_min 保证学习率不会降到 0
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    
    early_stopper = EarlyStopping(patience=8, min_delta=0.0001, start_epoch=10)
    evaluator = FastEvaluator(iou_thresh=0.5, conf_thresh=0.5)
    global_step = 0

    print("=== 开始端到端训练与验证 ===")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss_total = 0.0
        
        for batch_idx, (images, targets, sa_labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            sa_labels = sa_labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            total_loss_batch, sa_loss_batch = model(images, targets, sa_labels)
            total_loss = total_loss_batch.mean()
            sa_loss_val = sa_loss_batch.mean().item()
            
            if not torch.isfinite(total_loss):
                print(f"[!] 跳过非有限 loss: Epoch {epoch+1}, Batch {batch_idx}, loss={total_loss.item()}")
                optimizer.zero_grad(set_to_none=True)
                continue

            total_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            if not torch.isfinite(grad_norm):
                print(f"[!] 跳过非有限梯度: Epoch {epoch+1}, Batch {batch_idx}, grad_norm={grad_norm}")
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            
            epoch_loss_total += total_loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Train Batch [{batch_idx}/{len(train_loader)}] "
                      f"Total Loss: {total_loss.item():.4f} "
                      f"(SA Loss: {sa_loss_val:.4f})")
                
                writer.add_scalar('Train/Batch_Total_Loss', total_loss.item(), global_step)
                writer.add_scalar('Train/Batch_SA_Loss', sa_loss_val, global_step)
                
            global_step += 1
        
        scheduler.step()
        
        print(f"[*] 正在对验证集进行推理与指标统计...")
        model.eval() 
        evaluator.reset() 
        
        with torch.no_grad():
            for val_idx, (images, targets, sa_labels) in enumerate(val_loader):
                images = images.to(device, non_blocking=True)
                targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
                sa_labels = sa_labels.to(device, non_blocking=True)
                
                detections = model(images, sa_labels=sa_labels)
                evaluator.update(detections, targets)
                
        precision, recall, false_alarm_rate, f1_score, miou, per_class = evaluator.compute()
        avg_train_loss = epoch_loss_total / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        classes_without_gt = [x["name"] for x in per_class if x["recall"] is None]
        
        writer.add_scalar('Epoch_Average/Train_Loss', avg_train_loss, epoch + 1)
        writer.add_scalar('Training/Learning_Rate', current_lr, epoch + 1)
        writer.add_scalar('Validation/Precision', precision, epoch + 1)
        writer.add_scalar('Validation/Macro_Recall_25class', recall, epoch + 1)
        writer.add_scalar('Validation/Macro_False_Alarm_Rate_25class', false_alarm_rate, epoch + 1)
        writer.add_scalar('Validation/F1_Score', f1_score, epoch + 1)
        writer.add_scalar('Validation/mIoU', miou, epoch + 1)

        print(f"=== Epoch {epoch+1} 完成 ===")
        print(f"    Train Loss : {avg_train_loss:.4f} | LR: {current_lr:.6f}")
        print(f"    Val 宏平均召回率 (25 小类): {recall:.4f}")
        print(f"    Val 宏平均虚警率 (25 小类): {false_alarm_rate:.4f}")
        print(f"    Val 宏平均 Precision: {precision:.4f} | F1-Score: {f1_score:.4f} | mIoU: {miou:.4f}")
        if classes_without_gt:
            print("    [!] 验证集缺少 GT 的类别（不参与召回宏平均）: "
                  + ", ".join(classes_without_gt))
        
        save_path = os.path.join(save_dir, f"sanet_epoch_{epoch+1}.pth")
        
        model_to_save = model
        if isinstance(model_to_save, nn.DataParallel):
            model_to_save = model_to_save.module
        if isinstance(model_to_save, ParallelLossWrapper):
            model_to_save = model_to_save.model
            
        torch.save(model_to_save.state_dict(), save_path)

        # 🌟 传入当前的 epoch 数，判断是否触发早停
        is_early_stop = early_stopper(f1_score, epoch + 1)
        
        if early_stopper.counter == 0:
            torch.save(model_to_save.state_dict(), best_save_path)
            print(f"[*] 🌟 验证集 F1-Score 创下新高 ({f1_score:.4f})！已保存最优巅峰权重: {best_save_path}")
            
        print("-" * 60)
        
        if is_early_stop:
            print(f"\n[!] 🛑 触发早停机制！模型在过了新手期后连续 {early_stopper.patience} 个 Epoch 未见提升。")
            break

    writer.close()
    print("[+] 训练彻底结束，TensorBoard 记录完毕！")

if __name__ == "__main__":
    train_sanet()
