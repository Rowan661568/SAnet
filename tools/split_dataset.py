#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
import json
import random
from tqdm import tqdm

def split_coco_dataset(input_json_path, train_json_path, val_json_path, split_ratio=0.8, seed=42):
    """
    将合并好的完整 COCO 格式 JSON 按比例划分为 train 和 val 两个 JSON。
    图片文件无需移动，两个 JSON 共享同一个图片文件夹。
    """
    print(f"[*] 正在读取完整数据集: {input_json_path} (文件较大，请稍候...)")
    with open(input_json_path, 'r') as f:
        coco_data = json.load(f)

    images = coco_data['images']
    annotations = coco_data['annotations']
    categories = coco_data['categories']

    total_images = len(images)
    print(f"[+] 成功加载！包含 {total_images} 张图片，{len(annotations)} 个标注框。")

    # 1. 设定随机种子并打乱图片列表，确保每次划分可复现
    random.seed(seed)
    random.shuffle(images)

    # 2. 计算划分的索引点
    split_index = int(total_images * split_ratio)
    
    train_images = images[:split_index]
    val_images = images[split_index:]
    
    print(f"[*] 按 {split_ratio*100}% : {(1-split_ratio)*100}% 比例划分：")
    print(f"    -> 训练集 (Train): {len(train_images)} 张图片")
    print(f"    -> 验证集 (Val): {len(val_images)} 张图片")

    # 3. 建立 image_id 的快速查询集合 (Set)，用于极速分发标注框
    train_img_ids = set([img['id'] for img in train_images])
    val_img_ids = set([img['id'] for img in val_images])

    train_annotations = []
    val_annotations = []

    # 4. 遍历所有标注框，根据其所属的 image_id 分发到对应的集合
    print("[*] 正在分发 BBox 标注框...")
    for ann in tqdm(annotations, desc="路由 BBox"):
        if ann['image_id'] in train_img_ids:
            train_annotations.append(ann)
        else:
            val_annotations.append(ann)

    print(f"    -> 训练集 (Train) 包含 {len(train_annotations)} 个标注框")
    print(f"    -> 验证集 (Val) 包含 {len(val_annotations)} 个标注框")

    # 5. 组装成新的 COCO 字典
    train_data = {
        "images": train_images,
        "annotations": train_annotations,
        "categories": categories
    }
    
    val_data = {
        "images": val_images,
        "annotations": val_annotations,
        "categories": categories
    }

    # 6. 保存为新的 JSON 文件
    print("\n[*] 正在保存划分后的 JSON 文件...")
    with open(train_json_path, 'w') as f:
        json.dump(train_data, f)
    print(f"[+] 训练集已保存至: {train_json_path}")

    with open(val_json_path, 'w') as f:
        json.dump(val_data, f)
    print(f"[+] 验证集已保存至: {val_json_path}")
    print("=" * 50)
    print("🎉 数据集划分全部完成！")

if __name__ == "__main__":
    # 绝对路径配置
    ANN_DIR = "/mnt/md0/zyd/Data2/FAIR1M_FINAL/annotations"
    
    input_full = os.path.join(ANN_DIR, "train_full.json")
    
    # 输出的拆分文件
    output_train = os.path.join(ANN_DIR, "train_split.json")
    output_val = os.path.join(ANN_DIR, "val_split.json")
    
    # 默认 80% 用于训练，20% 用于验证
    split_coco_dataset(
        input_json_path=input_full, 
        train_json_path=output_train, 
        val_json_path=output_val, 
        split_ratio=0.8
    )