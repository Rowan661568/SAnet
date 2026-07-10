#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
import time
import json
import tempfile
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 引入官方 COCO 评估 API
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ==========================================
# 🌟 OOM 防御与底层性能优化开关
# ==========================================
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1" 
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
import cv2
cv2.setNumThreads(0)
import logging
logging.getLogger().setLevel(logging.ERROR)

torch.backends.cudnn.benchmark = True
# ==========================================

from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
from dataset.FAIR1M_Patch_Dataset import FAIR1M_SANet_Dataset
from paths import STAGE1_BEST, VAL_IMG_DIR, VAL_LABEL_DIR, NUM_DETECTOR_CLASSES, MODEL_INPUT_SIZE
from fair1m_labels import FAIR1M_COCO_CATEGORIES

def build_model(weights_path, device):
    print("=== 初始化并加载 SANet 模型 ===")
    in_channels = 256
    sa_module = SAModule(in_channels=in_channels)
    num_classes = NUM_DETECTOR_CLASSES

    precision_det = TorchvisionDetectorHead(in_channels=in_channels, num_classes=num_classes, anchor_sizes=(16, 32, 64, 128))
    speed_det = TorchvisionDetectorHead(in_channels=in_channels, num_classes=num_classes, anchor_sizes=(128, 256, 512, 1024))
    ra_module = RAModule(precision_detector=precision_det, speed_detector=speed_det)
  
    model = SANet(sa_module=sa_module, ra_module=ra_module)
    
    print(f"[*] 正在加载权重: {weights_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"[-] 找不到权重文件: {weights_path}")
        
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval() # 切换至评估模式
    print("[+] 模型加载完毕！")
    return model


def yolo_dataset_to_coco_dict(dataset):
    images = []
    annotations = []
    ann_id = 1

    for image_id, image_path in enumerate(dataset.image_paths, start=1):
        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": MODEL_INPUT_SIZE,
            "height": MODEL_INPUT_SIZE,
        })

        label_path = dataset.label_dir / f"{image_path.stem}.txt"
        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue
            class_id, x_center, y_center, width, height = line.split()[:5]
            class_id = int(class_id) + 1
            x_center = float(x_center) * MODEL_INPUT_SIZE
            y_center = float(y_center) * MODEL_INPUT_SIZE
            width = float(width) * MODEL_INPUT_SIZE
            height = float(height) * MODEL_INPUT_SIZE
            x = x_center - width / 2.0
            y = y_center - height / 2.0

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [float(x), float(y), float(width), float(height)],
                "area": float(width * height),
                "iscrowd": 0,
            })
            ann_id += 1

    return {
        "info": {
            "description": "SANet current dataset YOLO GT",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": FAIR1M_COCO_CATEGORIES,
    }

def evaluate_coco_map():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    weights_path = STAGE1_BEST
    batch_size = 16  # 推理不需要梯度，BatchSize可以开大一点
    num_workers = 8
    
    model = build_model(weights_path, device)
    
    print("=== 加载验证集 ===")
    val_dataset = FAIR1M_SANet_Dataset(
        json_path=VAL_LABEL_DIR,
        img_dir=VAL_IMG_DIR,
        input_size=MODEL_INPUT_SIZE,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True, collate_fn=FAIR1M_SANet_Dataset.collate_fn
    )
    
    print(f"[*] 从 YOLO 验证集构建 COCO GT: {VAL_LABEL_DIR}")
    coco_gt_dict = yolo_dataset_to_coco_dict(val_dataset)
    gt_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(coco_gt_dict, gt_tmp)
    gt_tmp.close()
    cocoGt = COCO(gt_tmp.name)
    
    # 用于存放所有符合 COCO 格式的预测结果
    coco_predictions = []
    
    print("\nEvaluating bbox...")
    print("Running per image evaluation...")
    
    start_time = time.time()
    
    patch_image_id = 0
    with torch.no_grad():
        for batch_idx, (images, targets, sa_labels) in enumerate(tqdm(val_loader, desc="[Inferencing]", unit="batch")):
            images = images.to(device, non_blocking=True)
            
            detections = model(images)
            
            # image_id 与 sanet_val_1024.json 列表下标一一对应（shuffle=False）
            for i, det in enumerate(detections):
                patch_image_id += 1
                image_id = patch_image_id
                
                boxes = det['boxes'].cpu().numpy()
                scores = det['scores'].cpu().numpy()
                labels = det['labels'].cpu().numpy()
                
                for box, score, label in zip(boxes, scores, labels):
                    # ⚠️ 滤除极低置信度的垃圾框（加速评估，0.01 足矣，保留真实的 mAP 曲线底层数据）
                    if score < 0.01:
                        continue
                        
                    # Torchvision 格式 [x1, y1, x2, y2] 转换至 COCO 格式 [x, y, w, h]
                    x1, y1, x2, y2 = box
                    w = x2 - x1
                    h = y2 - y1
                    
                    coco_predictions.append({
                        "image_id": int(image_id),
                        "category_id": int(label),
                        "bbox": [float(x1), float(y1), float(w), float(h)],
                        "score": float(score)
                    })

    infer_time = time.time() - start_time
    print(f"\nDONE (t={infer_time:.2f}s).")
    
    if len(coco_predictions) == 0:
        print("[-] 模型未预测出任何有效目标，mAP 计算失败。")
        return

    print("Loading and preparing results...")
    prep_start = time.time()
    # 通过 COCO API 加载预测结果
    cocoDt = cocoGt.loadRes(coco_predictions)
    prep_time = time.time() - prep_start
    print(f"DONE (t={prep_time:.2f}s)\n")
    
    print("Accumulating evaluation results...")
    eval_start = time.time()
    
    # 实例化 COCO 评估器并指定评估类型为 bbox
    cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
    
    # 执行评估、累加并总结打印（这就是生成你要的那串数据的核心）
    cocoEval.evaluate()
    cocoEval.accumulate()
    
    eval_time = time.time() - eval_start
    print(f"DONE (t={eval_time:.2f}s).\n")
    
    # 打印最终华丽的成绩单
    cocoEval.summarize()
    
    # 如果你想把数据提取出来存进日志或作对比，可以获取 stats 数组：
    # stats[0] 就是 mAP@0.5:0.95
    # stats[1] 就是 mAP@0.5
    # stats[2] 就是 mAP@0.75
    # stats[3-5] 分别对应 小/中/大 目标的 mAP
    
    print("\nOrderedDict([", end="")
    print(f"('bbox_mAP', {cocoEval.stats[0]:.3f}), ", end="")
    print(f"('bbox_mAP_50', {cocoEval.stats[1]:.3f}), ", end="")
    print(f"('bbox_mAP_75', {cocoEval.stats[2]:.3f}), ", end="")
    print(f"('bbox_mAP_s', {cocoEval.stats[3]:.3f}), ", end="")
    print(f"('bbox_mAP_m', {cocoEval.stats[4]:.3f}), ", end="")
    print(f"('bbox_mAP_l', {cocoEval.stats[5]:.3f})", end="")
    print("])")

if __name__ == "__main__":
    evaluate_coco_map()