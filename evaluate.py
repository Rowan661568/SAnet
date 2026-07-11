#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""SANet TXT 推理与评测。

流程与 /mnt/md0/zyd/YOLOX/tools/generate_txt.py + Eval/eval_3.py 对齐：
先以 conf=0.01 输出 YOLO 格式 TXT，再按指定 conf、类别匹配和 IoU 阈值评测。
"""
import argparse
import glob
import os
import sys

import cv2
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
from dataset.FAIR1M_Patch_Dataset import FAIR1M_SANet_Dataset
from paths import STAGE1_BEST, VAL_IMG_DIR, VAL_LABEL_DIR, NUM_DETECTOR_CLASSES, MODEL_INPUT_SIZE

NUM_CLASSES = 25
PREDICTION_DIR = os.path.join(os.path.dirname(__file__), "eval_predictions")
CLASS_NAMES = {
    0: "HM (航母)", 1: "LQS (两栖舰)", 2: "QHS (驱护舰)", 3: "MS (民商船)",
    4: "A1_SU-35", 5: "A2_C-130", 6: "A3_C-17", 7: "A4_C-5",
    8: "A5_F-16", 9: "A6_TU-160", 10: "A7_E-3", 11: "A8_B-52",
    12: "A9_P-3C", 13: "A10_B-1B", 14: "A11_E-8", 15: "A12_TU-22",
    16: "A13_F-15", 17: "A14_KC-135", 18: "A15_F-22", 19: "A16_FA-18",
    20: "A17_TU-95", 21: "A18_KC-10", 22: "A19_SU-34", 23: "A20_SU-24",
    24: "FSC (发射车)",
}


def build_model(weights_path, device):
    sa_module = SAModule(in_channels=256)
    precision_det = TorchvisionDetectorHead(256, NUM_DETECTOR_CLASSES, anchor_sizes=(16, 32, 64, 128))
    speed_det = TorchvisionDetectorHead(256, NUM_DETECTOR_CLASSES, anchor_sizes=(128, 256, 512, 1024))
    # generate_txt.py 的底层过滤阈值是 0.01；先保留低分框，评测时再按 conf 筛选。
    precision_det.roi_heads.score_thresh = 0.01
    speed_det.roi_heads.score_thresh = 0.01
    model = SANet(sa_module, RAModule(precision_det, speed_det))
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"找不到权重文件: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()


def read_boxes(path, is_pred=False):
    boxes = []
    if not os.path.exists(path):
        return boxes
    for line in open(path):
        data = line.strip().split()
        if not data:
            continue
        if len(data) < 5 or (is_pred and len(data) < 6):
            raise ValueError(f"非法 TXT 行: {path}: {line.strip()}")
        cid = int(data[0])
        cx, cy, w, h = map(float, data[1:5])
        item = {"class_id": cid, "bbox": [cx-w/2, cy-h/2, cx+w/2, cy+h/2], "matched": False}
        if is_pred:
            item["score"] = float(data[5])
        boxes.append(item)
    return boxes


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1) * max(0., y2-y1)
    if inter <= 0:
        return 0.
    aa = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
    bb = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    return inter / (aa + bb - inter)


def macro_group(cid):
    if 0 <= cid <= 3:
        return "ship"
    if 4 <= cid <= 23:
        return "plane"
    if cid == 24:
        return "vehicle"
    return "unknown"


def empty_stats():
    keys = ["global", "ship", "plane", "vehicle"] + [f"sub_{i}" for i in range(NUM_CLASSES)]
    return {k: {"tp": 0, "fp": 0, "fn": 0} for k in keys}


def evaluate_image(gts, preds):
    stats = empty_stats()
    preds.sort(key=lambda x: x["score"], reverse=True)
    for pred in preds:
        best, best_idx = 0., -1
        threshold = .35 if pred["class_id"] == 24 else .50
        for idx, gt in enumerate(gts):
            if gt["matched"] or pred["class_id"] != gt["class_id"]:
                continue
            value = iou(pred["bbox"], gt["bbox"])
            if value > best:
                best, best_idx = value, idx
        groups = ["global", macro_group(pred["class_id"]), f"sub_{pred['class_id']}"]
        field = "tp" if best >= threshold else "fp"
        for group in groups:
            stats[group][field] += 1
        if best >= threshold:
            gts[best_idx]["matched"] = True
    for gt in gts:
        if not gt["matched"]:
            for group in ["global", macro_group(gt["class_id"]), f"sub_{gt['class_id']}"]:
                stats[group]["fn"] += 1
    return stats


def rates(s):
    recall = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.
    false_alarm = s["fp"] / (s["fp"] + s["tp"]) if s["fp"] + s["tp"] else 0.
    return recall, false_alarm


def print_report(total, conf):
    sub = [rates(total[f"sub_{i}"]) for i in range(NUM_CLASSES)]
    macro_r = sum(x[0] for x in sub) / 25.0
    macro_f = sum(x[1] for x in sub) / 25.0

    print(f"\n\n{'=' * 75}")
    print(f"🎯 评测报告 [置信度阈值 Conf >= {conf}]")
    print(f"{'=' * 75}")

    print("【 模块 1：微平均统计 (赛题官方刚性指标，所有目标等权重) 】")
    print(f"{'-' * 75}")
    print(f"{'类别名称':<14} | {'Recall (召回率)':<15} | {'FDR (虚警率)':<15} | {'详细 (TP / FP / FN)'}")
    print(f"{'-' * 75}")
    display_order = [
        ("global", "🌏 全局(微平均)"),
        ("ship", "🚢 船只(微平均)"),
        ("plane", "✈️ 飞机(微平均)"),
        ("vehicle", "🚛 车辆(微平均)"),
    ]
    for key, name in display_order:
        r, f = rates(total[key])
        s = total[key]
        target = ""
        if key == "global":
            target = f" {'✅' if r >= 0.85 else '❌'} {'✅' if f <= 0.20 else '❌'}"
        print(f"{name:<13} | {r*100:>6.2f}%         | {f*100:>6.2f}%         | "
              f"TP:{s['tp']:<5} FP:{s['fp']:<5} FN:{s['fn']:<5}{target}")
    print(f"{'=' * 75}\n")

    print(f"{'=' * 75}")
    print("【 模块 2：宏平均统计与各小类明细 (诊断模型偏科情况专用) 】")
    print(f"{'-' * 75}")
    print(f"{'类别名称':<14} | {'Recall (召回率)':<15} | {'FDR (虚警率)':<15} | {'包含小类数量'}")
    print(f"{'-' * 75}")
    print(f"{'📊 全局(宏平均)':<13} | {macro_r*100:>6.2f}%         | {macro_f*100:>6.2f}%         | 包含 25 个小类")
    for name, ids in (("🚢 船只(宏平均)", range(0, 4)),
                      ("✈️ 飞机(宏平均)", range(4, 24)),
                      ("🚛 车辆(宏平均)", range(24, 25))):
        ids = list(ids)
        r = sum(sub[i][0] for i in ids) / len(ids)
        f = sum(sub[i][1] for i in ids) / len(ids)
        print(f"{name:<13} | {r*100:>6.2f}%         | {f*100:>6.2f}%         | 包含 {len(ids)} 个小类")

    print(f"{'-' * 75}")
    print("🚢 【舰船类】")
    for i in range(0, 4):
        r, f = sub[i]
        s = total[f"sub_{i}"]
        print(f"[{i:02d}] {CLASS_NAMES[i]:<14} | {r*100:>6.2f}%         | {f*100:>6.2f}%         | "
              f"TP:{s['tp']:<4} FP:{s['fp']:<4} FN:{s['fn']:<4}")
    print(f"{'-' * 75}")
    print("✈️ 【飞机类】")
    for i in range(4, 24):
        r, f = sub[i]
        s = total[f"sub_{i}"]
        print(f"[{i:02d}] {CLASS_NAMES[i]:<14} | {r*100:>6.2f}%         | {f*100:>6.2f}%         | "
              f"TP:{s['tp']:<4} FP:{s['fp']:<4} FN:{s['fn']:<4}")
    print(f"{'-' * 75}")
    print("🚛 【车辆类】")
    i = 24
    r, f = sub[i]
    s = total[f"sub_{i}"]
    print(f"[{i:02d}] {CLASS_NAMES[i]:<14} | {r*100:>6.2f}%         | {f*100:>6.2f}%         | "
          f"TP:{s['tp']:<4} FP:{s['fp']:<4} FN:{s['fn']:<4}")
    print(f"{'=' * 75}")


def generate_txt(model, dataset, loader, device, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    offset = 0
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc="[Inferencing]", unit="batch"):
            images = images.to(device, non_blocking=True)
            detections = model(images)
            for det in detections:
                image_path = dataset.image_paths[offset]
                offset += 1
                boxes = det["boxes"].detach().cpu()
                scores = det["scores"].detach().cpu()
                labels = det["labels"].detach().cpu()
                keep = scores >= .01
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                # 与 generate_txt.py 的 class_agnostic=True、NMS=0.65 对齐。
                if len(boxes):
                    keep = torchvision.ops.nms(boxes, scores, .65)
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                with open(os.path.join(output_dir, image_path.stem + ".txt"), "w") as out:
                    for box, score, label in zip(boxes, scores, labels):
                        x1, y1, x2, y2 = box.tolist()
                        cx, cy = (x1+x2)/2/MODEL_INPUT_SIZE, (y1+y2)/2/MODEL_INPUT_SIZE
                        w, h = (x2-x1)/MODEL_INPUT_SIZE, (y2-y1)/MODEL_INPUT_SIZE
                        vals = [max(0., min(1., v)) for v in (cx, cy, w, h)]
                        out.write(f"{int(label)-1} " + " ".join(f"{v:.6f}" for v in vals) + f" {float(score):.6f}\n")


def evaluate_txt(output_dir, confs):
    for conf in sorted(confs, reverse=True):
        total = empty_stats()
        for gt_path in glob.glob(os.path.join(VAL_LABEL_DIR, "*.txt")):
            pred_path = os.path.join(output_dir, os.path.basename(gt_path))
            preds = [p for p in read_boxes(pred_path, True) if p["score"] >= conf]
            image = evaluate_image(read_boxes(gt_path), preds)
            for key in total:
                for field in total[key]:
                    total[key][field] += image[key][field]
        print_report(total, conf)


def main():
    parser = argparse.ArgumentParser(description="SANet TXT 评测（对齐 generate_txt.py + eval_3.py）")
    parser.add_argument("--weights", default=STAGE1_BEST)
    parser.add_argument("--output-dir", default=PREDICTION_DIR)
    parser.add_argument("--confs", nargs="+", type=float, default=[0.5])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(args.weights, device)
    dataset = FAIR1M_SANet_Dataset(VAL_LABEL_DIR, VAL_IMG_DIR, input_size=MODEL_INPUT_SIZE)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True, collate_fn=FAIR1M_SANet_Dataset.collate_fn)
    generate_txt(model, dataset, loader, device, args.output_dir)
    evaluate_txt(args.output_dir, args.confs)


if __name__ == "__main__":
    main()
