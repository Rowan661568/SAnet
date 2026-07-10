#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
SA 模块 — 软分配（Soft Assignment）实现。

与 SA_RA.py（硬分配 argmax）对比见 models/README_SA.md。
RA 检测头与硬版共用，从 SA_RA 导入。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .SA_RA import RAModule, TorchvisionDetectorHead

__all__ = [
    "ASAMSoft",
    "DGFUMSoft",
    "SDM",
    "SAModuleSoft",
    "RAModule",
    "TorchvisionDetectorHead",
]


class ASAMSoft(nn.Module):
    """自适应语义分析模块（软分配）：输出 logits 与像素级 softmax 概率。"""

    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=5, padding=2)

    def forward(self, F_feat):
        logits = self.conv(F_feat)
        probs = F.softmax(logits, dim=1)
        return logits, probs


class DGFUMSoft(nn.Module):
    """动态图特征更新模块（软分配）：全程用概率权重，可导。"""

    def __init__(self, in_channels, num_classes=3, gamma=1.0, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.eps = eps
        self.mahalanobis_transform = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, F_feat, probs):
        """
        Args:
            F_feat: (B, C, H, W)
            probs:  (B, K, H, W)  ASAM softmax，K=num_classes
        Returns:
            F_star: (B, C, H, W)
        """
        B, C, H, W = F_feat.shape
        K = self.num_classes
        F_flat = F_feat.view(B, C, -1)
        P = probs.view(B, K, -1)

        denom = P.sum(dim=2).clamp(min=self.eps)
        nodes = torch.einsum("bkn,bcn->bkc", P, F_flat) / denom.unsqueeze(-1)

        nodes = nodes.reshape(B * K, C)
        nodes = self.mahalanobis_transform(nodes).reshape(B, K, C)

        dist_matrix = torch.cdist(nodes, nodes, p=2).pow(2)
        M = F.softmax(-self.gamma * dist_matrix, dim=-1)
        updated_nodes = torch.bmm(M, nodes)

        F_star_flat = torch.einsum("bkc,bkn->bcn", updated_nodes, P)
        return F_star_flat.view(B, C, H, W)


class SDM(nn.Module):
    """场景决策模块（与硬版结构相同）。"""

    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, F_star):
        out = self.conv(F_star)
        return self.pool(out).flatten(1)


class SAModuleSoft(nn.Module):
    """
    Situation-Aware Module（软分配版）。

    训练与推理在 ASAM→DGFUM 上均使用 softmax 权重，避免 train/infer 不一致。
    对外接口与 SAModule 一致：forward(features) -> patch 级 logits (B, 3)。
    """

    def __init__(self, in_channels, num_classes=3, dgfum_gamma=1.0):
        super().__init__()
        self.asam = ASAMSoft(in_channels, num_classes=num_classes)
        self.dgfum = DGFUMSoft(in_channels, num_classes=num_classes, gamma=dgfum_gamma)
        self.sdm = SDM(in_channels, num_classes=num_classes)

    def forward(self, features):
        _logits, probs = self.asam(features)
        F_star = self.dgfum(features, probs)
        return self.sdm(F_star)

    def forward_with_aux(self, features):
        """返回 (patch_logits, pixel_probs)，便于可视化或辅助损失。"""
        logits, probs = self.asam(features)
        F_star = self.dgfum(features, probs)
        return self.sdm(F_star), probs
