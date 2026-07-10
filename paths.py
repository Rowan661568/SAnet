#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""SANet 工程路径配置。"""

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.environ.get("SANET_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs"))
RUNS_DIR = os.environ.get("SANET_RUNS_DIR", os.path.join(PROJECT_ROOT, "runs"))

# 当前比赛数据集：YOLO 水平框格式
DATA_ROOT = os.environ.get("SANET_DATA_ROOT", "/mnt/md0/cyk/data")
IMG_DIR = os.path.join(DATA_ROOT, "images")
LABEL_DIR = os.path.join(DATA_ROOT, "labels")
TRAIN_IMG_DIR = os.path.join(IMG_DIR, "train")
VAL_IMG_DIR = os.path.join(IMG_DIR, "val")
TRAIN_LABEL_DIR = os.path.join(LABEL_DIR, "train")
VAL_LABEL_DIR = os.path.join(LABEL_DIR, "val")

# 兼容旧脚本中的变量名；当前不再使用 JSON 标注。
TRAIN_JSON = TRAIN_LABEL_DIR
VAL_JSON = VAL_LABEL_DIR

NUM_DATASET_CLASSES = 25
NUM_DETECTOR_CLASSES = NUM_DATASET_CLASSES + 1  # torchvision 检测头保留 0 作为背景类
MODEL_INPUT_SIZE = int(os.environ.get("SANET_MODEL_INPUT_SIZE", "1024"))

# R50-FPN 阶段一最优权重（与旧版 C5/2048 的 sanet_best.pth 区分）
STAGE1_BEST = os.environ.get(
    "SANET_STAGE1_BEST",
    os.path.join(OUTPUT_DIR, "sanet_r50fpn_data_best.pth"),
)
# 续训阶段最优权重（train_continue.py 写入，不覆盖阶段一权重）
CONTINUE_BEST = os.environ.get(
    "SANET_CONTINUE_BEST",
    os.path.join(OUTPUT_DIR, "sanet_r50fpn_continue_best.pth"),
)
