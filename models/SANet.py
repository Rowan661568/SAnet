#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

# 依据你的目录结构，从同级目录下的 SA_RA.py 导入组员写的模块
from .SA_RA import SAModule, RAModule
from .FPN import R50FPNBackbone

class SANet(nn.Module):
    """
    SANet 顶层集成模型
    整合了 Backbone, SA Module (情境感知), 和 RA Module (区域自适应)
    """
    def __init__(self, sa_module, ra_module):
        super(SANet, self).__init__()
        
        # 1. 挂载 R50-FPN Backbone，输出 4 个尺度、通道数统一为 256 的特征图
        self.backbone = R50FPNBackbone(pretrained=True, out_channels=256)
        
        # 2. 挂载组员开发的两个核心模块
        self.sa_module = sa_module
        self.ra_module = ra_module

    def forward(self, images, targets=None, sa_labels=None):
        """
        根据模型当前处于 train() 还是 eval() 模式，执行不同的逻辑。
        
        images: (B, 3, 1024, 1024) 图像切片张量
        targets: 训练时必需，真实框和类别列表
        sa_labels: 训练时必需，(B,) 切片分布等级标签 (0, 1, 2)
        """
        # 提取骨干特征：OrderedDict[str, Tensor]，包含 4 个 FPN 尺度
        features = self.backbone(images)
        # SA 模块只负责 patch 级区域分布判断，使用最高语义层特征即可
        sa_features = features["3"] if isinstance(features, dict) else features

        # ---------------- 训练模式 ----------------
        if self.training:
            if targets is None or sa_labels is None:
                raise ValueError("训练模式下必须提供 targets 和 sa_labels")
            
            # 1. 计算 SA 模块的交叉熵损失
            sa_logits = self.sa_module(sa_features)
            loss_sa = F.cross_entropy(sa_logits, sa_labels)
            
            # 2. 计算 RA 模块（双分支检测器）的损失
            # 训练时强制使用真实的 sa_labels 进行路由，避免前期预测不准导致检测头崩溃
            # 注意：这里调用的是 ra_module 的前向训练方法（你需要提醒组员实现这个训练逻辑）
            loss_det = self.ra_module.forward_train(features, targets, sa_labels)
            
            # 3. 汇总所有的 Loss 字典并返回
            losses = {"loss_sa": loss_sa}
            losses.update(loss_det) 
            return losses

        # ---------------- 推理模式 (Eval) ----------------
        else:
            # 1. SA 模块进行场景分类预测
            sa_logits = self.sa_module(sa_features)
            y_pred = torch.argmax(sa_logits, dim=1)
            
            # 2. 如果全图切片都是背景 (0)，直接返回空结果以节省算力
            if (y_pred == 0).all():
                return [{'boxes': torch.empty(0, 4, device=images.device), 
                         'scores': torch.empty(0, device=images.device), 
                         'labels': torch.empty(0, dtype=torch.int64, device=images.device)} 
                        for _ in range(images.shape[0])]
            
            # 3. RA 模块根据预测的分布等级输出最终检测框
            detections = self.ra_module(features, y_pred)
            return detections