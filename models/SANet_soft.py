#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
SANet 软分配 SA 版本：仅将 sa_module 换为 SAModuleSoft，其余与 SANet.py 相同。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .SA_RA import RAModule
from .SA_RA_soft import SAModuleSoft
from .FPN import R50FPNBackbone


class SANetSoft(nn.Module):
    """SANet + 软分配 SA（ASAM/DGFUM）。"""

    def __init__(self, sa_module, ra_module):
        super().__init__()
        self.backbone = R50FPNBackbone(pretrained=True, out_channels=256)
        self.sa_module = sa_module
        self.ra_module = ra_module

    def forward(self, images, targets=None, sa_labels=None):
        features = self.backbone(images)
        sa_features = features["3"] if isinstance(features, dict) else features

        if self.training:
            if targets is None or sa_labels is None:
                raise ValueError("训练模式下必须提供 targets 和 sa_labels")

            sa_logits = self.sa_module(sa_features)
            loss_sa = F.cross_entropy(sa_logits, sa_labels)
            loss_det = self.ra_module.forward_train(features, targets, sa_labels)
            losses = {"loss_sa": loss_sa}
            losses.update(loss_det)
            return losses

        sa_logits = self.sa_module(sa_features)
        y_pred = torch.argmax(sa_logits, dim=1)

        if (y_pred == 0).all():
            return [
                {
                    "boxes": torch.empty(0, 4, device=images.device),
                    "scores": torch.empty(0, device=images.device),
                    "labels": torch.empty(0, dtype=torch.int64, device=images.device),
                }
                for _ in range(images.shape[0])
            ]

        return self.ra_module(features, y_pred)


def build_sanet_soft(num_classes=38):
    """构造完整 SANetSoft（与 train.py 中检测头配置一致）。"""
    in_channels = 256
    from .SA_RA_soft import TorchvisionDetectorHead

    sa_module = SAModuleSoft(in_channels=in_channels)
    precision_det = TorchvisionDetectorHead(
        in_channels=in_channels,
        num_classes=num_classes,
        anchor_sizes=(16, 32, 64, 128),
    )
    speed_det = TorchvisionDetectorHead(
        in_channels=in_channels,
        num_classes=num_classes,
        anchor_sizes=(128, 256, 512, 1024),
    )
    ra_module = RAModule(precision_detector=precision_det, speed_detector=speed_det)
    return SANetSoft(sa_module=sa_module, ra_module=ra_module)
