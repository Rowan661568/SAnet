#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
SANet 续训脚本：从阶段一最优权重继续训练，使用带「热重启」的余弦学习率。

与 train.py 的区别：
  - 必须加载已有 R50-FPN 权重（默认 sanet_r50fpn_data_best.pth）
  - 使用 CosineAnnealingWarmRestarts：LR 在每个周期末尾降到 eta_min 后跳回峰值，帮助跳出局部最优
  - 续训专用 checkpoint / TensorBoard 目录，不覆盖阶段一最优权重
"""

import argparse
import os


def _apply_gpu_env():
    """须在 import torch 之前调用；支持命令行 --gpus 或环境变量 CUDA_VISIBLE_DEVICES。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpus", type=str, default=None, help="可见 GPU，逗号分隔，如 0,1")
    args, _ = parser.parse_known_args()
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")


_apply_gpu_env()

import cv2
import gc
import logging
import torch
import torch.nn as nn
import torchvision
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
logging.getLogger().setLevel(logging.ERROR)

cv2.setNumThreads(0)
if os.environ.get("SANET_CUDNN_BENCHMARK", "").lower() in {"1", "true", "yes"}:
    torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
from dataset.FAIR1M_Patch_Dataset import FAIR1M_SANet_Dataset
from paths import (
    CONTINUE_BEST,
    OUTPUT_DIR,
    RUNS_DIR,
    STAGE1_BEST,
    TRAIN_IMG_DIR,
    VAL_IMG_DIR,
    TRAIN_LABEL_DIR,
    VAL_LABEL_DIR,
    NUM_DATASET_CLASSES,
    NUM_DETECTOR_CLASSES,
    MODEL_INPUT_SIZE,
)
from fair1m_labels import FAIR1M_CLASSES_LIST


def _checkpoint_compatible_with_r50_fpn(state_dict):
    keys = state_dict.keys()
    has_fpn = any(k.startswith("backbone.fpn.") for k in keys)
    has_old_seq = any(k.startswith("backbone.0.") for k in keys)
    return has_fpn and not has_old_seq


def load_r50fpn_weights(model, ckpt_path):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"续训权重不存在: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu")
    if not _checkpoint_compatible_with_r50_fpn(state_dict):
        raise RuntimeError(f"权重与 R50-FPN 不兼容: {ckpt_path}")
    model.load_state_dict(state_dict, strict=True)
    print(f"[+] 已加载续训起点权重: {ckpt_path}")


class ParallelLossWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, targets=None, sa_labels=None):
        outputs = self.model(images, targets, sa_labels)
        if self.training and isinstance(outputs, dict):
            total_loss = sum(loss for loss in outputs.values())
            sa_loss = outputs.get("loss_sa", torch.tensor(0.0, device=total_loss.device))
            return total_loss, sa_loss
        return outputs


class FastEvaluator:
    """与 train.py 一致：按小类等权计算验证指标。"""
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
            p_boxes, p_labels, p_scores = p["boxes"], p["labels"], p["scores"]
            t_boxes, t_labels = t["boxes"], t["labels"]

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
        recall_values = []
        false_alarm_values = []
        per_class = []
        for class_id, stats in self.class_stats.items():
            tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
            gt_count = tp + fn
            pred_count = tp + fp
            recall_i = tp / gt_count if gt_count else None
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


class EarlyStopping:
    def __init__(self, patience=12, min_delta=0.0003, start_epoch=12):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.start_epoch = start_epoch

    def __call__(self, current_score, epoch):
        if self.best_score is None:
            self.best_score = current_score
            return False

        if current_score < self.best_score + self.min_delta:
            self.counter += 1
            if epoch >= self.start_epoch:
                print(f"    [EarlyStop] 验证 F1 未提升，耐心: {self.counter}/{self.patience}")
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                print(f"    [EarlyStop] 保护期 (Epoch {epoch} < {self.start_epoch})，暂不早停。")
        else:
            self.best_score = current_score
            self.counter = 0
        return self.early_stop


def parse_args():
    parser = argparse.ArgumentParser(description="SANet 续训（CosineAnnealingWarmRestarts）")
    parser.add_argument("--gpus", type=str, default=None, help="可见 GPU，逗号分隔，默认 0,1（双卡）")
    parser.add_argument("--resume", type=str, default=STAGE1_BEST, help="续训起点权重路径")
    parser.add_argument("--epochs", type=int, default=36, help="续训总 epoch 数")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="DataLoader 全局 batch size；DataParallel 会自动切分到多张 GPU",
    )
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=4,
        help="DataLoader 预取批次数，减轻 CPU 读图瓶颈",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="峰值学习率；默认 1e-4，并按全局 batch size 相对 8 线性缩放",
    )
    parser.add_argument(
        "--t0",
        type=int,
        default=6,
        help="首个余弦周期的 epoch 数；周期结束时 LR 跳回峰值（热重启）",
    )
    parser.add_argument(
        "--t-mult",
        type=int,
        default=2,
        help="后续周期长度倍数；2 表示 6→12→24 epoch 周期，重启间隔逐渐拉长",
    )
    parser.add_argument("--eta-min", type=float, default=5e-6, help="每个周期内的 LR 下界")
    parser.add_argument("--patience", type=int, default=12, help="早停耐心值")
    parser.add_argument(
        "--early-start",
        type=int,
        default=12,
        help="早停保护期：前 N 个 epoch 不触发早停（覆盖至少 2 次热重启）",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=1,
        help="每隔 N 个 epoch 做一次完整验证（>1 可缩短每 epoch 尾部 GPU 空闲）",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="固定 1024 输入时可加速卷积；若出现 cuDNN 错误再关掉",
    )
    return parser.parse_args()


def _build_dataloader(dataset, batch_size, num_workers, prefetch_factor, shuffle):
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=FAIR1M_SANet_Dataset.collate_fn,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **loader_kwargs)


def _resolve_peak_lr(args):
    """续训从已收敛权重开始，默认使用小学习率并只按全局 batch 缩放。"""
    if args.lr is not None:
        return args.lr
    base_lr = 1e-4
    base_batch = 8
    return base_lr * (args.batch_size / base_batch)


def _evaluate(model, val_loader, device, evaluator):
    eval_model = model
    if isinstance(eval_model, nn.DataParallel):
        eval_model = eval_model.module
    if isinstance(eval_model, ParallelLossWrapper):
        eval_model = eval_model.model

    eval_model.eval()
    evaluator.reset()
    with torch.no_grad():
        for images, targets, sa_labels in val_loader:
            images = images.to(device, non_blocking=True)
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            sa_labels = sa_labels.to(device, non_blocking=True)
            detections = eval_model(images, sa_labels=sa_labels)
            evaluator.update(detections, targets)
    return evaluator.compute()


def train_continue():
    args = parse_args()
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        print("[*] cudnn.benchmark=True（固定 1024 输入，加速卷积）")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = OUTPUT_DIR
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    log_dir = os.path.join(RUNS_DIR, "sanet_r50fpn_continue")
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[*] TensorBoard: {log_dir}")

    print("=== 初始化 SANet 模型 ===")
    in_channels = 256
    sa_module = SAModule(in_channels=in_channels)
    num_classes = NUM_DETECTOR_CLASSES
    print(f"[*] 数据集类别: {NUM_DATASET_CLASSES}，检测头(含背景): {num_classes}")

    precision_det = TorchvisionDetectorHead(
        in_channels=in_channels, num_classes=num_classes, anchor_sizes=(16, 32, 64, 128)
    )
    speed_det = TorchvisionDetectorHead(
        in_channels=in_channels, num_classes=num_classes, anchor_sizes=(128, 256, 512, 1024)
    )
    ra_module = RAModule(precision_detector=precision_det, speed_detector=speed_det)
    base_model = SANet(sa_module=sa_module, ra_module=ra_module).float()

    load_r50fpn_weights(base_model, args.resume)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wrapped_model = ParallelLossWrapper(base_model)
    num_gpus = torch.cuda.device_count()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(f"[*] CUDA_VISIBLE_DEVICES={visible}，PyTorch 可见 {num_gpus} 张卡")
    if num_gpus >= 2:
        print(
            f"[+] DataParallel: 全局 batch={args.batch_size}，"
            f"约每卡 batch={max(args.batch_size // num_gpus, 1)}，workers={args.num_workers}"
        )
        model = nn.DataParallel(wrapped_model, device_ids=list(range(num_gpus)))
    elif num_gpus == 1:
        print("[!] 仅 1 张卡可用；若需双卡请检查 --gpus 或 CUDA_VISIBLE_DEVICES")
        model = wrapped_model
    else:
        model = wrapped_model
    model.to(device)
    print("[+] 模型就绪")

    train_dataset = FAIR1M_SANet_Dataset(
        json_path=TRAIN_LABEL_DIR, img_dir=TRAIN_IMG_DIR, input_size=MODEL_INPUT_SIZE
    )
    train_loader = _build_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        shuffle=True,
    )
    val_dataset = FAIR1M_SANet_Dataset(
        json_path=VAL_LABEL_DIR, img_dir=VAL_IMG_DIR, input_size=MODEL_INPUT_SIZE
    )
    val_loader = _build_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        shuffle=False,
    )

    peak_lr = _resolve_peak_lr(args)
    print("=== 优化器 + CosineAnnealingWarmRestarts（带热重启） ===")
    print(
        f"    峰值 LR={peak_lr:.6f}, T_0={args.t0}, T_mult={args.t_mult}, "
        f"eta_min={args.eta_min}, 续训 {args.epochs} epoch"
    )
    print(
        "    LR 曲线: 每个周期内余弦下降 → 周期末跳回峰值（探索）→ 再下降（收敛）"
    )
    optimizer = optim.SGD(model.parameters(), lr=peak_lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.t0, T_mult=args.t_mult, eta_min=args.eta_min
    )

    early_stopper = EarlyStopping(
        patience=args.patience, min_delta=0.0003, start_epoch=args.early_start
    )
    evaluator = FastEvaluator(iou_thresh=0.5, conf_thresh=0.5)
    global_step = 0
    best_save_path = CONTINUE_BEST

    print("=== 续训前基线验证（原始 resume 权重） ===")
    (
        base_precision,
        base_recall,
        base_false_alarm_rate,
        base_f1,
        base_miou,
        base_per_class,
    ) = _evaluate(model, val_loader, device, evaluator)
    writer.add_scalar("Baseline/Precision", base_precision, 0)
    writer.add_scalar("Baseline/Macro_Recall_25class", base_recall, 0)
    writer.add_scalar("Baseline/Macro_False_Alarm_Rate_25class", base_false_alarm_rate, 0)
    writer.add_scalar("Baseline/F1_Score", base_f1, 0)
    writer.add_scalar("Baseline/mIoU", base_miou, 0)
    print(
        f"    Baseline 宏平均 P/R/虚警率/F1/mIoU: "
        f"{base_precision:.4f} / {base_recall:.4f} / {base_false_alarm_rate:.4f} / "
        f"{base_f1:.4f} / {base_miou:.4f}"
    )
    early_stopper.best_score = base_f1
    print("    后续只有超过 baseline F1 的续训权重才会保存为 continue_best。")

    print("=== 开始续训 ===")
    for epoch in range(args.epochs):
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
                print(f"[!] 跳过非有限 loss: Epoch {epoch+1}, Batch {batch_idx}")
                optimizer.zero_grad(set_to_none=True)
                continue

            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            if not torch.isfinite(grad_norm):
                print(f"[!] 跳过非有限梯度: Epoch {epoch+1}, Batch {batch_idx}")
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()

            epoch_loss_total += total_loss.item()
            if batch_idx % 50 == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch+1}/{args.epochs}] Batch [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {total_loss.item():.4f} (SA: {sa_loss_val:.4f}) LR: {current_lr:.6f}"
                )
                writer.add_scalar("Train/Batch_Total_Loss", total_loss.item(), global_step)
                writer.add_scalar("Train/Batch_SA_Loss", sa_loss_val, global_step)
                writer.add_scalar("Train/Batch_LR", current_lr, global_step)
            global_step += 1

        scheduler.step()

        run_validation = (
            (epoch + 1) % args.val_interval == 0
            or epoch + 1 == args.epochs
        )
        if run_validation:
            precision, recall, false_alarm_rate, f1_score, miou, per_class = _evaluate(
                model, val_loader, device, evaluator
            )
        else:
            precision = recall = false_alarm_rate = f1_score = miou = float("nan")
            per_class = []
            print(f"[*] 跳过本 epoch 验证（val_interval={args.val_interval}）")
        avg_train_loss = epoch_loss_total / len(train_loader)
        current_lr = optimizer.param_groups[0]["lr"]
        last_epoch_in_cycle = scheduler.T_cur == 0

        writer.add_scalar("Epoch_Average/Train_Loss", avg_train_loss, epoch + 1)
        writer.add_scalar("Training/Learning_Rate", current_lr, epoch + 1)
        if run_validation:
            writer.add_scalar("Validation/Precision", precision, epoch + 1)
            writer.add_scalar("Validation/Macro_Recall_25class", recall, epoch + 1)
            writer.add_scalar("Validation/Macro_False_Alarm_Rate_25class", false_alarm_rate, epoch + 1)
            writer.add_scalar("Validation/F1_Score", f1_score, epoch + 1)
            writer.add_scalar("Validation/mIoU", miou, epoch + 1)

        restart_tag = " 🔥热重启点" if last_epoch_in_cycle else ""
        print(f"=== Epoch {epoch+1} 完成{restart_tag} ===")
        print(f"    Train Loss: {avg_train_loss:.4f} | LR: {current_lr:.6f}")
        if run_validation:
            print(
                f"    Val 宏平均 P/R/虚警率/F1/mIoU: {precision:.4f} / {recall:.4f} / "
                f"{false_alarm_rate:.4f} / {f1_score:.4f} / {miou:.4f}"
            )
            classes_without_gt = [x["name"] for x in per_class if x["recall"] is None]
            if classes_without_gt:
                print("    [!] 验证集缺少 GT 的类别（不参与召回宏平均）: " + ", ".join(classes_without_gt))

        model_to_save = model.module if isinstance(model, nn.DataParallel) else model
        if isinstance(model_to_save, ParallelLossWrapper):
            model_to_save = model_to_save.model

        epoch_ckpt = os.path.join(save_dir, f"sanet_continue_epoch_{epoch+1}.pth")
        torch.save(model_to_save.state_dict(), epoch_ckpt)

        is_early_stop = early_stopper(f1_score, epoch + 1)
        if early_stopper.counter == 0:
            torch.save(model_to_save.state_dict(), best_save_path)
            print(f"[*] 验证 F1 新高 ({f1_score:.4f})，已保存: {best_save_path}")

        print("-" * 60)
        if is_early_stop:
            print(f"\n[!] 早停触发（连续 {early_stopper.patience} epoch 无提升）")
            break

    writer.close()
    print("[+] 续训结束")


if __name__ == "__main__":
    train_continue()
