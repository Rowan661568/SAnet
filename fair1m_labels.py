#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""当前比赛数据集类别 id 与名称。

YOLO 标注文件中类别为 0~24；torchvision 检测头中 0 保留为背景，
因此模型输出类别为 1~25，对应这里的 id = YOLO id + 1。
"""

FAIR1M_CLASSES_LIST = [
    'HM', 'LQS', 'QHS', 'MS',
    'A1_SU-35', 'A2_C-130', 'A3_C-17', 'A4_C-5', 'A5_F-16',
    'A6_TU-160', 'A7_E-3', 'A8_B-52', 'A9_P-3C', 'A10_B-1B',
    'A11_E-8', 'A12_TU-22', 'A13_F-15', 'A14_KC-135',
    'A15_F-22', 'A16_FA-18', 'A17_TU-95', 'A18_KC-10',
    'A19_SU-34', 'A20_SU-24', 'FSC',
]

FAIR1M_CLASSES = {i + 1: name for i, name in enumerate(FAIR1M_CLASSES_LIST)}

FAIR1M_COCO_CATEGORIES = [
    {"id": i + 1, "name": name} for i, name in enumerate(FAIR1M_CLASSES_LIST)
]


def sanet_patches_to_coco_dict(sanet_patches, patch_size=1024):
    """将 sanet_*_1024.json（list）转为 pycocotools 可用的 COCO dict。"""
    images = []
    annotations = []
    ann_id = 1
    for image_id, item in enumerate(sanet_patches, start=1):
        images.append({
            "id": image_id,
            "file_name": item["image_name"],
            "width": patch_size,
            "height": patch_size,
        })
        for ann in item.get("annotations", []):
            bx, by, bw, bh = ann["bbox"]
            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": ann["category_id"],
                "bbox": [float(bx), float(by), float(bw), float(bh)],
                "area": float(bw * bh),
                "iscrowd": 0,
            })
            ann_id += 1
    # pycocotools.loadRes 会 deepcopy dataset['info']，缺少该字段会 KeyError
    return {
        "info": {
            "description": "SANet FAIR1M patch COCO GT",
            "version": "1.0",
            "year": 2025,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": FAIR1M_COCO_CATEGORIES,
    }
