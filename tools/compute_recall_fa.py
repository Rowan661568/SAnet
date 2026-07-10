#!/usr/bin/env python3
import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
from dataset.FAIR1M_Patch_Dataset import FAIR1M_SANet_Dataset
from paths import (
    STAGE1_BEST,
    VAL_IMG_DIR,
    VAL_LABEL_DIR,
    NUM_DETECTOR_CLASSES,
    NUM_DATASET_CLASSES,
    MODEL_INPUT_SIZE,
)
from fair1m_labels import FAIR1M_CLASSES_LIST

IOU_THRESH_VEHICLE = 0.35
IOU_THRESH_SHIP_AIRCRAFT = 0.50

# 与 data/readme.md 一致：YOLO id 0~3 舰船，4~23 飞机，24 发射车(FSC)
_YOLO_SHIP_IDS = range(0, 4)
_YOLO_AIRCRAFT_IDS = range(4, 24)
_YOLO_VEHICLE_IDS = (24,)


def _yolo_iou_threshold(yolo_id):
    if yolo_id in _YOLO_VEHICLE_IDS:
        return IOU_THRESH_VEHICLE
    if yolo_id in _YOLO_SHIP_IDS or yolo_id in _YOLO_AIRCRAFT_IDS:
        return IOU_THRESH_SHIP_AIRCRAFT
    return IOU_THRESH_SHIP_AIRCRAFT


CLASS_IOU_THRESH = {
    yolo_id + 1: _yolo_iou_threshold(yolo_id)
    for yolo_id in range(NUM_DATASET_CLASSES)
}


def _iou_thresh_desc():
    return f"发射车 IoU >= {IOU_THRESH_VEHICLE}, 舰船/飞机 IoU >= {IOU_THRESH_SHIP_AIRCRAFT}"


def _init_class_stats():
    return {cid: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0} for cid in range(1, NUM_DETECTOR_CLASSES)}


def _match_image(p_boxes, p_labels, p_scores, t_boxes, t_labels, class_stats):
    """对单张图做 greedy 匹配，更新全局与各类 TP/FP/FN。"""
    for lbl in t_labels.tolist():
        class_stats[int(lbl)]["gt"] += 1

    for lbl in p_labels.tolist():
        class_stats[int(lbl)]["pred"] += 1

    if len(t_boxes) == 0:
        for lbl in p_labels.tolist():
            class_stats[int(lbl)]["fp"] += 1
        return

    if len(p_boxes) == 0:
        for lbl in t_labels.tolist():
            class_stats[int(lbl)]["fn"] += 1
        return

    sort_idx = torch.argsort(p_scores, descending=True)
    p_boxes = p_boxes[sort_idx]
    p_labels = p_labels[sort_idx]
    ious = torchvision.ops.box_iou(p_boxes, t_boxes)
    matched_gt = set()

    for p_idx, p_lbl in enumerate(p_labels):
        p_lbl = int(p_lbl)
        best_iou = 0.0
        best_gt = -1
        for t_idx, t_lbl in enumerate(t_labels):
            t_idx = int(t_idx)
            t_lbl = int(t_lbl)
            if t_idx in matched_gt:
                continue
            if p_lbl == t_lbl and ious[p_idx, t_idx] > best_iou:
                best_iou = ious[p_idx, t_idx].item()
                best_gt = t_idx

        if best_iou >= CLASS_IOU_THRESH[p_lbl]:
            class_stats[p_lbl]["tp"] += 1
            matched_gt.add(best_gt)
        else:
            class_stats[p_lbl]["fp"] += 1

    for t_idx, t_lbl in enumerate(t_labels):
        if int(t_idx) not in matched_gt:
            class_stats[int(t_lbl)]["fn"] += 1


def evaluate_at_conf(model, loader, device, conf_thresh):
    class_stats = _init_class_stats()

    with torch.no_grad():
        for images, targets, _ in tqdm(loader, desc=f"[conf>={conf_thresh}]"):
            images = images.to(device)
            detections = model(images)
            for det, tgt in zip(detections, targets):
                p_boxes = det["boxes"].cpu()
                p_labels = det["labels"].cpu()
                p_scores = det["scores"].cpu()
                t_boxes = tgt["boxes"].cpu()
                t_labels = tgt["labels"].cpu()

                keep = p_scores >= conf_thresh
                p_boxes = p_boxes[keep]
                p_labels = p_labels[keep]
                p_scores = p_scores[keep]

                _match_image(p_boxes, p_labels, p_scores, t_boxes, t_labels, class_stats)

    tp = sum(s["tp"] for s in class_stats.values())
    fp = sum(s["fp"] for s in class_stats.values())
    fn = sum(s["fn"] for s in class_stats.values())
    total_gt = sum(s["gt"] for s in class_stats.values())
    total_pred = sum(s["pred"] for s in class_stats.values())

    recall = tp / (tp + fn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    false_alarm_rate = fp / (tp + fp + 1e-9)

    per_class = []
    for model_cid in range(1, NUM_DETECTOR_CLASSES):
        s = class_stats[model_cid]
        yolo_cid = model_cid - 1
        cls_recall = s["tp"] / (s["tp"] + s["fn"] + 1e-9) if s["gt"] > 0 else float("nan")
        cls_precision = s["tp"] / (s["tp"] + s["fp"] + 1e-9) if s["pred"] > 0 else float("nan")
        per_class.append({
            "yolo_id": yolo_cid,
            "model_id": model_cid,
            "name": FAIR1M_CLASSES_LIST[yolo_cid],
            "iou_thresh": CLASS_IOU_THRESH[model_cid],
            "gt": s["gt"],
            "pred": s["pred"],
            "tp": s["tp"],
            "fp": s["fp"],
            "fn": s["fn"],
            "recall": cls_recall,
            "precision": cls_precision,
        })

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "recall": recall,
        "precision": precision,
        "false_alarm_rate": false_alarm_rate,
        "f1": 2 * precision * recall / (precision + recall + 1e-9),
        "per_class": per_class,
    }


def print_per_class_recall(per_class, conf_thresh):
    print(f"\n{'=' * 78}")
    print(f"各类别召回率 (conf >= {conf_thresh}, {_iou_thresh_desc()})")
    print(f"{'=' * 86}")
    print(f"{'ID':>3} {'名称':<12} {'IoU':>5} {'GT':>5} {'TP':>5} {'FN':>5} {'召回率':>8} {'精确率':>8}")
    print("-" * 86)

    valid = [x for x in per_class if x["gt"] > 0]
    no_gt = [x for x in per_class if x["gt"] == 0]

    for x in sorted(valid, key=lambda z: (z["recall"], -z["gt"])):
        recall_str = f"{x['recall']*100:6.2f}%" if x["gt"] > 0 else "   N/A"
        prec_str = f"{x['precision']*100:6.2f}%" if x["pred"] > 0 else "   N/A"
        print(
            f"{x['yolo_id']:3d} {x['name']:<12} {x['iou_thresh']:5.2f} {x['gt']:5d} {x['tp']:5d} {x['fn']:5d} "
            f"{recall_str:>8} {prec_str:>8}"
        )

    if no_gt:
        names = ", ".join(f"{x['yolo_id']}:{x['name']}" for x in no_gt)
        print(f"\n验证集无 GT 的类别: {names}")

    recalls = [x["recall"] for x in valid]
    if recalls:
        print("-" * 86)
        print(f"有 GT 类别数: {len(valid)}/{NUM_DATASET_CLASSES}")
        print(f"宏平均召回率 (macro recall): {sum(recalls)/len(recalls)*100:.2f}%")


def build_model(device, weights_path):
    sa_module = SAModule(in_channels=256)
    precision_det = TorchvisionDetectorHead(
        in_channels=256, num_classes=NUM_DETECTOR_CLASSES, anchor_sizes=(16, 32, 64, 128)
    )
    speed_det = TorchvisionDetectorHead(
        in_channels=256, num_classes=NUM_DETECTOR_CLASSES, anchor_sizes=(128, 256, 512, 1024)
    )
    ra_module = RAModule(precision_detector=precision_det, speed_detector=speed_det)
    model = SANet(sa_module=sa_module, ra_module=ra_module)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="验证集总体与各类召回率/虚警率")
    parser.add_argument("--weights", type=str, default=STAGE1_BEST)
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值，默认 0.5")
    parser.add_argument("--compare-conf", action="store_true", help="额外输出 0.3/0.05 的总体指标")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(device, args.weights)

    val_dataset = FAIR1M_SANet_Dataset(
        json_path=VAL_LABEL_DIR, img_dir=VAL_IMG_DIR, input_size=MODEL_INPUT_SIZE
    )
    loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=FAIR1M_SANet_Dataset.collate_fn,
    )

    print("=== 验证集 召回率 / 虚警率 ===")
    print(f"权重: {args.weights}")
    print(f"匹配条件: {_iou_thresh_desc()}, 同类匹配, 每张图 greedy 一对一")
    print(f"验证集: {len(val_dataset)} 张图")

    conf_list = [args.conf]
    if args.compare_conf:
        conf_list = sorted(set([args.conf, 0.3, 0.05]))

    for conf in conf_list:
        m = evaluate_at_conf(model, loader, device, conf)
        print(f"\n[conf >= {conf}] 总体")
        print(f"  GT 目标数: {m['total_gt']}, 检出框数: {m['total_pred']}")
        print(f"  TP={m['tp']}, FP={m['fp']}, FN={m['fn']}")
        print(f"  召回率 Recall = {m['recall']:.4f} ({m['recall']*100:.2f}%)")
        print(f"  精确率 Precision = {m['precision']:.4f} ({m['precision']*100:.2f}%)")
        print(f"  虚警率 FP/(TP+FP) = {m['false_alarm_rate']:.4f} ({m['false_alarm_rate']*100:.2f}%)")
        print(f"  平均每图虚警框 = {m['fp']/len(val_dataset):.3f}")
        print(f"  F1 = {m['f1']:.4f}")
        print_per_class_recall(m["per_class"], conf)


if __name__ == "__main__":
    main()
