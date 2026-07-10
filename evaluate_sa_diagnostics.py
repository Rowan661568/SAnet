#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
SA 模块诊断（独立脚本，不修改 evaluate.py / train.py / SANet.py）。

输出三项：
  1. SA 分类准确率：pred_sa vs 由 YOLO 标注推导的真值 sa_label
  2. SA 混淆矩阵：0/1/2 的真值-预测分布
  3. Oracle 路由 mAP vs 端到端（预测 SA 路由）mAP 对比

用法：
  cd /mnt/md0/cyk/SANet
  CUDA_VISIBLE_DEVICES=0 python -u evaluate_sa_diagnostics.py

仅快速看 SA 准确率/混淆矩阵（不跑检测 mAP）：
  CUDA_VISIBLE_DEVICES=0 python -u evaluate_sa_diagnostics.py --sa-only
"""

import argparse
import json
import os
import tempfile
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from dataset.FAIR1M_Patch_Dataset import FAIR1M_SANet_Dataset
from evaluate import build_model, yolo_dataset_to_coco_dict
from paths import OUTPUT_DIR, STAGE1_BEST, VAL_IMG_DIR, VAL_LABEL_DIR, MODEL_INPUT_SIZE

SA_CLASS_NAMES = {
    0: "背景(0)",
    1: "小目标主导(1)",
    2: "大目标主导(2)",
}


def _empty_detections(batch_size, device):
    return [
        {
            "boxes": torch.empty((0, 4), device=device),
            "scores": torch.empty(0, device=device),
            "labels": torch.empty(0, dtype=torch.int64, device=device),
        }
        for _ in range(batch_size)
    ]


@torch.no_grad()
def predict_sa_labels(model, images):
    """仅 SA 分支：返回 (B,) 的预测类别 0/1/2。"""
    features = model.backbone(images)
    sa_features = features["3"] if isinstance(features, dict) else features
    sa_logits = model.sa_module(sa_features)
    return torch.argmax(sa_logits, dim=1)


@torch.no_grad()
def detect_with_routing(model, images, route_labels):
    """
    按给定 route_labels (B,) 走 RA 双头；route_labels 为真值 sa_label 即 Oracle 路由。
    与 SANet.eval 一致：若整 batch 路由全为 0 则返回空检测。
    """
    features = model.backbone(images)
    route_labels = route_labels.to(images.device).long()

    if (route_labels == 0).all():
        return _empty_detections(images.shape[0], images.device)

    return model.ra_module(features, route_labels)


def collect_sa_predictions(model, val_loader, device):
    """遍历验证集，收集真值与预测 SA 标签。"""
    gt_all = []
    pred_all = []

    model.eval()
    with torch.no_grad():
        for images, _targets, sa_labels in tqdm(val_loader, desc="[SA 分类]"):
            images = images.to(device, non_blocking=True)
            sa_labels = sa_labels.to(device, non_blocking=True)
            pred_sa = predict_sa_labels(model, images)
            gt_all.append(sa_labels.cpu())
            pred_all.append(pred_sa.cpu())

    gt = torch.cat(gt_all)
    pred = torch.cat(pred_all)
    return gt, pred


def sa_confusion_matrix(gt, pred, num_classes=3):
    """返回 shape (3,3) 的计数矩阵 cm[gt, pred]。"""
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for t, p in zip(gt.view(-1), pred.view(-1)):
        cm[int(t), int(p)] += 1
    return cm


def print_sa_report(gt, pred):
    """打印准确率、各类召回、混淆矩阵。"""
    n = gt.numel()
    correct = (gt == pred).sum().item()
    acc = correct / max(n, 1)

    print("\n" + "=" * 60)
    print("【1】SA 分类准确率")
    print("=" * 60)
    print(f"  正确数 / 总数: {correct} / {n}")
    print(f"  准确率: {acc * 100:.2f}%")

    print("\n【2】各类别统计（真值分布 + 该类的预测准确率）")
    for c in range(3):
        mask = gt == c
        cnt = mask.sum().item()
        if cnt == 0:
            print(f"  {SA_CLASS_NAMES[c]}: 真值样本数=0")
            continue
        cls_acc = (pred[mask] == c).sum().item() / cnt
        print(
            f"  {SA_CLASS_NAMES[c]}: 真值样本数={cnt}, "
            f"其中预测正确={cls_acc * 100:.1f}%"
        )

    cm = sa_confusion_matrix(gt, pred)
    print("\n【3】SA 混淆矩阵（行=真值, 列=预测）")
    header = "真值\\预测 |" + "".join(f" {SA_CLASS_NAMES[j]:>12}" for j in range(3))
    print(header)
    for i in range(3):
        row = f"  {SA_CLASS_NAMES[i]:>8} |"
        for j in range(3):
            row += f" {cm[i, j].item():>12}"
        print(row)

    print("\n  常见误判解读:")
    print("    真1→预测0: 小目标 patch 被当背景，precision 头不会跑")
    print("    真1→预测2: 小目标 patch 走了大 anchor 头")
    print("    真2→预测1: 大目标 patch 走了小 anchor 头")

    return {"accuracy": acc, "confusion_matrix": cm.tolist(), "total": n}


def detections_to_coco_preds(detections, start_image_id):
    """将一批检测结果转为 COCO 预测列表；返回 (coco_preds, next_image_id)。"""
    coco_preds = []
    image_id = start_image_id
    for det in detections:
        image_id += 1
        boxes = det["boxes"].cpu().numpy()
        scores = det["scores"].cpu().numpy()
        labels = det["labels"].cpu().numpy()
        for box, score, label in zip(boxes, scores, labels):
            if score < 0.01:
                continue
            x1, y1, x2, y2 = box
            coco_preds.append({
                "image_id": int(image_id),
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })
    return coco_preds, image_id


@torch.no_grad()
def run_coco_map(model, val_loader, coco_gt, device, routing):
    """
    routing: 'e2e' 用预测 SA 路由；'oracle' 用真值 sa_labels 路由。
    """
    assert routing in ("e2e", "oracle")
    title = "端到端(预测SA路由)" if routing == "e2e" else "Oracle(真值SA路由)"
    coco_predictions = []
    patch_image_id = 0

    model.eval()
    for images, _targets, sa_labels in tqdm(val_loader, desc=f"[mAP {title}]"):
        images = images.to(device, non_blocking=True)
        sa_labels = sa_labels.to(device, non_blocking=True)

        if routing == "e2e":
            route = predict_sa_labels(model, images)
        else:
            route = sa_labels

        detections = detect_with_routing(model, images, route)
        batch_preds, patch_image_id = detections_to_coco_preds(detections, patch_image_id)
        coco_predictions.extend(batch_preds)

    if len(coco_predictions) == 0:
        print(f"[-] {title}: 无有效预测框，mAP 无法计算")
        return None

    coco_dt = coco_gt.loadRes(coco_predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = {
        "bbox_mAP": float(coco_eval.stats[0]),
        "bbox_mAP_50": float(coco_eval.stats[1]),
        "bbox_mAP_75": float(coco_eval.stats[2]),
        "bbox_mAP_s": float(coco_eval.stats[3]),
        "bbox_mAP_m": float(coco_eval.stats[4]),
        "bbox_mAP_l": float(coco_eval.stats[5]),
    }
    return stats


def build_coco_gt_from_yolo(val_dataset):
    coco_gt_dict = yolo_dataset_to_coco_dict(val_dataset)
    gt_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(coco_gt_dict, gt_tmp)
    gt_tmp.close()
    return COCO(gt_tmp.name), gt_tmp.name


def build_val_loader(args):
    val_dataset = FAIR1M_SANet_Dataset(
        json_path=args.val_label_dir,
        img_dir=args.val_img_dir,
        input_size=MODEL_INPUT_SIZE,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=FAIR1M_SANet_Dataset.collate_fn,
    )
    return val_dataset, val_loader


def main():
    parser = argparse.ArgumentParser(description="SANet SA 模块诊断（当前 YOLO 数据集）")
    parser.add_argument(
        "--weights",
        type=str,
        default=STAGE1_BEST,
        help="权重路径，默认 sanet_r50fpn_data_best.pth",
    )
    parser.add_argument("--val-img-dir", type=str, default=VAL_IMG_DIR)
    parser.add_argument("--val-label-dir", type=str, default=VAL_LABEL_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--sa-only",
        action="store_true",
        help="只算 SA 准确率/混淆矩阵，不跑 mAP（很快）",
    )
    parser.add_argument(
        "--skip-e2e",
        action="store_true",
        help="跳过端到端 mAP，只跑 Oracle mAP（需与默认对比时勿加）",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] device: {device}")
    print(f"[*] weights: {args.weights}")
    print(f"[*] val images: {args.val_img_dir}")
    print(f"[*] val labels: {args.val_label_dir}")

    model = build_model(args.weights, device)
    val_dataset, val_loader = build_val_loader(args)

    t0 = time.time()
    gt_sa, pred_sa = collect_sa_predictions(model, val_loader, device)
    sa_report = print_sa_report(gt_sa, pred_sa)
    print(f"\n[*] SA 统计耗时: {time.time() - t0:.1f}s")

    report = {
        "weights": args.weights,
        "val_img_dir": args.val_img_dir,
        "val_label_dir": args.val_label_dir,
        "sa_accuracy": sa_report["accuracy"],
        "sa_confusion_matrix": sa_report["confusion_matrix"],
        "map": {},
    }

    if args.sa_only:
        out_path = os.path.join(OUTPUT_DIR, "sa_diagnostics_sa_only.json")
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n[+] 结果已保存: {out_path}")
        return

    print("\n" + "=" * 60)
    print("【4】检测 mAP 对比（patch 级 COCO，与 evaluate.py 相同口径）")
    print("=" * 60)
    coco_gt, gt_tmp_path = build_coco_gt_from_yolo(val_dataset)
    print(f"[*] COCO GT 临时文件: {gt_tmp_path}")

    if not args.skip_e2e:
        print("\n--- 端到端：SA 预测路由 + RA 检测（等同 evaluate.py 推理方式）---")
        t1 = time.time()
        report["map"]["e2e_predicted_sa"] = run_coco_map(
            model, val_loader, coco_gt, device, routing="e2e"
        )
        print(f"[*] 端到端 mAP 耗时: {time.time() - t1:.1f}s")

    print("\n--- Oracle：真值 sa_label 路由 + RA 检测（检测头上限参考）---")
    t2 = time.time()
    report["map"]["oracle_gt_sa"] = run_coco_map(
        model, val_loader, coco_gt, device, routing="oracle"
    )
    print(f"[*] Oracle mAP 耗时: {time.time() - t2:.1f}s")

    e2e = report["map"].get("e2e_predicted_sa") or {}
    oracle = report["map"].get("oracle_gt_sa") or {}
    if e2e and oracle:
        gap = oracle.get("bbox_mAP", 0) - e2e.get("bbox_mAP", 0)
        print("\n" + "=" * 60)
        print("【5】结论摘要")
        print("=" * 60)
        print(f"  端到端 mAP@0.5:0.95: {e2e.get('bbox_mAP', 0):.3f}")
        print(f"  Oracle mAP@0.5:0.95: {oracle.get('bbox_mAP', 0):.3f}")
        print(f"  差距 (Oracle - 端到端): {gap:+.3f}")
        if gap > 0.03:
            print("  → SA 路由有误判空间，优先优化 SA（特征/软分配/标签规则）")
        else:
            print("  → 差距不大，瓶颈更可能在检测头/anchor/小目标，而非 SA 路由")

    out_path = os.path.join(OUTPUT_DIR, "sa_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[+] 完整报告已保存: {out_path}")


if __name__ == "__main__":
    main()
