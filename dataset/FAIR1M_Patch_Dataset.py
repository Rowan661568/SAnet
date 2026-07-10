#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import torch
import cv2
from pathlib import Path
from torch.utils.data import Dataset

class FAIR1M_SANet_Dataset(Dataset):
    """
    SANet 数据集读取器。

    当前工程使用 /mnt/md0/cyk/data 下的 YOLO 水平框数据：
    images/{train,val}/*.jpg 与 labels/{train,val}/*.txt 一一对应。
    YOLO 类别为 0~24；torchvision Faster R-CNN 约定 0 是背景类，
    因此这里会把目标类别自动映射为 1~25。
    """
    def __init__(self, json_path=None, img_dir=None, transforms=None, input_size=1024, small_area_thresh=70 * 70):
        super(FAIR1M_SANet_Dataset, self).__init__()
        self.img_dir = Path(img_dir)
        self.label_dir = Path(json_path)
        self.transforms = transforms
        self.input_size = int(input_size)
        self.small_area_thresh = float(small_area_thresh)

        if not self.img_dir.exists():
            raise FileNotFoundError(f"图像目录不存在: {self.img_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"标注目录不存在: {self.label_dir}")

        self.image_paths = sorted(
            p for p in self.img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        )
        if not self.image_paths:
            raise RuntimeError(f"图像目录为空: {self.img_dir}")

        missing_labels = [
            p.name for p in self.image_paths
            if not (self.label_dir / f"{p.stem}.txt").exists()
        ]
        if missing_labels:
            preview = ", ".join(missing_labels[:5])
            raise FileNotFoundError(f"发现 {len(missing_labels)} 张图片缺少同名标注文件，示例: {preview}")

        print(f"成功加载 YOLO 数据集: {self.img_dir} -> {len(self.image_paths)} 张图片。")

    def __len__(self):
        return len(self.image_paths)

    def _load_yolo_targets(self, label_path, orig_w, orig_h):
        boxes = []
        labels = []
        n_small = 0
        n_large = 0

        scale_x = self.input_size
        scale_y = self.input_size

        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue

            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"非法 YOLO 标注行: {label_path}: {line}")

            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:5])

            x1 = (x_center - width / 2.0) * scale_x
            y1 = (y_center - height / 2.0) * scale_y
            x2 = (x_center + width / 2.0) * scale_x
            y2 = (y_center + height / 2.0) * scale_y

            x1 = max(0.0, min(float(self.input_size), x1))
            y1 = max(0.0, min(float(self.input_size), y1))
            x2 = max(0.0, min(float(self.input_size), x2))
            y2 = max(0.0, min(float(self.input_size), y2))

            if x2 <= x1 or y2 <= y1:
                continue

            area = (x2 - x1) * (y2 - y1)
            if area <= self.small_area_thresh:
                n_small += 1
            else:
                n_large += 1

            boxes.append([x1, y1, x2, y2])
            labels.append(class_id + 1)

        if not boxes:
            sa_label = 0
        elif n_small >= n_large:
            sa_label = 1
        else:
            sa_label = 2

        return boxes, labels, sa_label

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"无法读取对应的图像文件，请检查路径: {img_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]

        # SANet 当前检测头固定按 1024x1024 的 ImageList 工作，因此训练时统一 resize。
        patch_img = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        boxes, labels, sa_label_value = self._load_yolo_targets(label_path, orig_w, orig_h)
        sa_label = torch.tensor(sa_label_value, dtype=torch.long)
            
        if len(boxes) == 0:
            boxes_tensor = torch.empty((0, 4), dtype=torch.float32)
            labels_tensor = torch.empty((0,), dtype=torch.int64)
        else:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            
        targets = {
            'boxes': boxes_tensor,
            'labels': labels_tensor
        }
        
        if self.transforms:
            patch_img, targets = self.transforms(patch_img, targets)
        else:
            patch_img = torch.from_numpy(patch_img.transpose((2, 0, 1))).float() / 255.0
            
        return patch_img, targets, sa_label

    @staticmethod
    def collate_fn(batch):
        """
        用于 PyTorch DataLoader 的自定义批量拼装函数。
        目的：因为每个切片内部包含的真值框数量不同，原生 DataLoader 无法直接使用 torch.stack 进行打包。
        """
        images = []
        targets = []
        sa_labels = []
        
        for sample in batch:
            images.append(sample[0])
            targets.append(sample[1])
            sa_labels.append(sample[2])
            
        # 图像已统一 resize 成 1024x1024，所以可以直接按 batch 维度堆叠
        images = torch.stack(images, dim=0)
        # sa_labels 是单纯的一维分类级别，也可以直接堆叠成一维张量 (B,)
        sa_labels = torch.stack(sa_labels, dim=0)
        # targets 保持 List[Dict] 形式不变，交由后面的双分支检测头内部处理
        
        return images, targets, sa_labels