#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
import cv2
import time  # 🌟 新增：引入时间模块用于计时
import torch
import torchvision
import numpy as np
from torchvision.transforms import functional as F_t

# 屏蔽 OpenCV 烦人的警告并关闭内部多线程
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
cv2.setNumThreads(0)

# 导入你的模型组件
from models.SA_RA import SAModule, RAModule, TorchvisionDetectorHead
from models.SANet import SANet
from paths import STAGE1_BEST, NUM_DETECTOR_CLASSES
from fair1m_labels import FAIR1M_CLASSES

# 随机生成一些颜色用于画框
COLORS = np.random.uniform(0, 255, size=(40, 3))

def build_model(weights_path, device):
    print("=== 初始化并加载 SANet 模型 ===")
    in_channels = 256
    sa_module = SAModule(in_channels=in_channels)
    num_classes = NUM_DETECTOR_CLASSES

    precision_det = TorchvisionDetectorHead(in_channels=in_channels, num_classes=num_classes, anchor_sizes=(16, 32, 64, 128))
    speed_det = TorchvisionDetectorHead(in_channels=in_channels, num_classes=num_classes, anchor_sizes=(128, 256, 512, 1024))
    ra_module = RAModule(precision_detector=precision_det, speed_detector=speed_det)
  
    model = SANet(sa_module=sa_module, ra_module=ra_module)
    
    # 加载巅峰权重
    print(f"[*] 正在加载权重: {weights_path}")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval() # 极其重要：必须处于评估模式！
    print("[+] 模型加载完毕！")
    return model

def process_large_image(model, img_path, device, patch_size=1024, stride=824, batch_size=4, conf_thresh=0.5, iou_thresh=0.3):
    print(f"\n[*] 正在处理图像: {img_path}")
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError(f"[-] 图片加载失败，请检查路径: {img_path}")
    
    img_h, img_w = img_bgr.shape[:2]
    print(f"    图像尺寸: {img_w}x{img_h}")
    
    # ==========================
    # 滑动窗口切分逻辑
    # ==========================
    patches = []
    offsets = []
    
    # 哪怕图片比1024小，也要保证至少切出1个patch
    for y in range(0, max(img_h, patch_size), stride):
        for x in range(0, max(img_w, patch_size), stride):
            y_start = min(y, max(0, img_h - patch_size))
            x_start = min(x, max(0, img_w - patch_size))
            
            # 如果图片本来就小，我们需要用黑边填充到 1024x1024 喂给模型
            patch = img_bgr[y_start:y_start+patch_size, x_start:x_start+patch_size]
            
            pad_h = patch_size - patch.shape[0]
            pad_w = patch_size - patch.shape[1]
            if pad_h > 0 or pad_w > 0:
                patch = cv2.copyMakeBorder(patch, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
                
            patches.append(patch)
            offsets.append((x_start, y_start))
            
            if x_start + patch_size >= img_w: break
        if y_start + patch_size >= img_h: break
        
    print(f"    共切分为 {len(patches)} 个 Patch。正在进行批次推理...")

    all_boxes = []
    all_scores = []
    all_labels = []

    # ==========================
    # 批次推理与全局坐标还原
    # ==========================
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_patches = patches[i:i+batch_size]
            batch_offsets = offsets[i:i+batch_size]
            
            # BGR 转 RGB 并转为 Tensor
            batch_tensors = []
            for p in batch_patches:
                p_rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB)
                t = F_t.to_tensor(p_rgb).to(device)
                batch_tensors.append(t)
            batch_tensors = torch.stack(batch_tensors)
            
            # 模型推理
            # 注意：推理时不需要传 target 和 sa_labels，SANet 会自动通过 SA_Module 预测场景标签
            detections = model(batch_tensors)
            
            # 坐标还原
            for j, det in enumerate(detections):
                ox, oy = batch_offsets[j]
                
                boxes = det['boxes'].cpu()
                scores = det['scores'].cpu()
                labels = det['labels'].cpu()
                
                if len(boxes) > 0:
                    # 将局部 Patch 坐标加上偏移量，变回 10000x10000 里的全局坐标
                    boxes[:, 0] += ox
                    boxes[:, 1] += oy
                    boxes[:, 2] += ox
                    boxes[:, 3] += oy
                    
                    all_boxes.append(boxes)
                    all_scores.append(scores)
                    all_labels.append(labels)

    if len(all_boxes) == 0:
        print("    [!] 未检测到任何目标。")
        return img_bgr
        
    all_boxes = torch.cat(all_boxes, dim=0)
    all_scores = torch.cat(all_scores, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # ==========================
    # 置信度过滤与全局 NMS
    # ==========================
    # 1. 先过滤掉低置信度框（低于 conf_thresh 的直接扔掉，加快 NMS 速度）
    keep_conf = all_scores >= conf_thresh
    all_boxes = all_boxes[keep_conf]
    all_scores = all_scores[keep_conf]
    all_labels = all_labels[keep_conf]
    
    if len(all_boxes) == 0:
        return img_bgr

    print(f"    全局 NMS 前框数量: {len(all_boxes)}")
    # 2. 调用 torchvision 的 batched_nms 消除滑动窗口重叠处的框
    keep_nms = torchvision.ops.batched_nms(all_boxes, all_scores, all_labels, iou_thresh)
    final_boxes = all_boxes[keep_nms].numpy()
    final_scores = all_scores[keep_nms].numpy()
    final_labels = all_labels[keep_nms].numpy()
    print(f"    全局 NMS 后有效目标数: {len(final_boxes)}")

    # ==========================
    # 可视化画图
    # ==========================
    print("    正在绘制边界框...")
    for i in range(len(final_boxes)):
        box = final_boxes[i]
        score = final_scores[i]
        label = int(final_labels[i])
        
        x1, y1, x2, y2 = map(int, box)
        
        # 获取类别名和颜色
        class_name = FAIR1M_CLASSES.get(label, f"Class_{label}")
        color = COLORS[label % len(COLORS)]
        
        # 画框
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
        
        # 画标签背景和文字
        text = f"{class_name}: {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img_bgr, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
        cv2.putText(img_bgr, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
    return img_bgr

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # R50-FPN 阶段一最优权重（与 train.py 保存路径一致）
    weights_path = STAGE1_BEST
    
    # 建立输出保存目录（与本仓库 SANet/outputs/results 一致）
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "results")
    os.makedirs(out_dir, exist_ok=True)
    
    model = build_model(weights_path, device)
    
    # 图片 1：1000x1000 小图测试
    img1_path = "/mnt/md0/zyd/Data2/FAIR1M/test/images/1.tif"
    t0_img1 = time.time()
    img1_res = process_large_image(model, img1_path, device, conf_thresh=0.45)
    t1_img1 = time.time()
    
    out1_path = os.path.join(out_dir, "test_res_1.jpg")
    cv2.imwrite(out1_path, img1_res)
    print(f"[+] 结果已保存至: {out1_path}")
    print(f"[*] ⏱️ 1000x1000 图像推理耗时: {t1_img1 - t0_img1:.2f} 秒\n")

    # 图片 2：10000x10000 巨幅遥感测试
    img2_path = "/mnt/md0/zyd/Data2/10000*10000/test_10000x10000.jpg"
    
    # 🌟 针对大图的专门计时
    t0_img2 = time.time()
    img2_res = process_large_image(model, img2_path, device, conf_thresh=0.45)
    t1_img2 = time.time()
    
    out2_path = os.path.join(out_dir, "test_res_10000.jpg")
    cv2.imwrite(out2_path, img2_res)
    print(f"[+] 结果已保存至: {out2_path}")
    print(f"[*] ⏱️ 10000x10000 图像推理总耗时 (含切片/推理/NMS/画图): {t1_img2 - t0_img2:.2f} 秒\n")
    
    print("=== 所有测试任务圆满完成！可以去查看画好的图了！ ===")