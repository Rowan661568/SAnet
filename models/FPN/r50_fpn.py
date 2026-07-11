#!/usr/bin/env python3
# 指定脚本解释器为系统环境中的 python3；作为模块 import 时不影响运行。
# -*- coding:utf-8 -*-
# 声明源码文件使用 UTF-8 编码，保证中文注释不会乱码。

import torch.nn as nn
# 导入 PyTorch 的神经网络模块，后面自定义 Backbone 类需要继承 nn.Module。
import torchvision.models as models
# 导入 torchvision 中的模型库，这里用它提供的 ResNet50。
from torchvision.models._utils import IntermediateLayerGetter
# IntermediateLayerGetter 可以从一个已有网络中截取中间层输出。
# 这里用于取 ResNet50 的 layer1、layer2、layer3、layer4 四个 stage 特征。
from torchvision.ops import FeaturePyramidNetwork
# FeaturePyramidNetwork 是 torchvision 实现的 FPN 颈部结构。
# 它会把不同通道数、不同尺度的特征统一成相同通道数的多尺度特征。


class R50FPNBackbone(nn.Module):
    # 定义 ResNet50 + FPN 的 Backbone 类，供 SANet 顶层模型调用。
    """ResNet50 backbone with an FPN neck for multi-scale detection."""
    # 简短说明：该模块用 ResNet50 提取特征，再接 FPN 输出多尺度检测特征。

    def __init__(self, pretrained=True, out_channels=256):
        # pretrained=True 表示加载 torchvision 的 ImageNet 预训练 ResNet50 权重。
        # out_channels=256 表示 FPN 输出的每个尺度特征都统一为 256 通道。
        super().__init__()
        # 初始化 nn.Module 父类，确保参数注册、子模块注册等 PyTorch 机制正常工作。
        resnet = models.resnet50(pretrained=pretrained)
        # 构建 ResNet50 主干网络。
        # 输入图像经过 conv1、bn1、relu、maxpool 和 layer1~layer4 后产生不同尺度特征。

        self.body = IntermediateLayerGetter(
            # self.body 是被截取后的 ResNet 主干。
            # forward 时会返回指定中间层的输出，而不是只返回 ResNet 最后的分类结果。
            resnet,
            # 原始 ResNet50 模型。
            return_layers={
                # return_layers 指定“原 ResNet 层名 -> 输出字典中的新名字”。
                "layer1": "0",
                # 取 ResNet 的 layer1 输出，命名为 features["0"]。
                # 对 1024x1024 输入，通常约为 256x256，通道数 256。
                "layer2": "1",
                # 取 ResNet 的 layer2 输出，命名为 features["1"]。
                # 对 1024x1024 输入，通常约为 128x128，通道数 512。
                "layer3": "2",
                # 取 ResNet 的 layer3 输出，命名为 features["2"]。
                # 对 1024x1024 输入，通常约为 64x64，通道数 1024。
                "layer4": "3",
                # 取 ResNet 的 layer4 输出，命名为 features["3"]。
                # 对 1024x1024 输入，通常约为 32x32，通道数 2048。
            },
        )
        self.fpn = FeaturePyramidNetwork(
            # self.fpn 是 FPN 颈部，用来融合多层 ResNet 特征。
            in_channels_list=[256, 512, 1024, 2048],
            # 对应 layer1~layer4 的输入通道数，必须和上面取出的四层 ResNet 特征一致。
            out_channels=out_channels,
            # FPN 每个输出尺度的通道数。
            # 当前 SANet 检测头和 SA 模块都按 256 通道设计，所以默认 out_channels=256。
        )
        self.out_channels = out_channels
        # 保存输出通道数，方便外部模块查询 Backbone 输出特征的通道维度。

    def forward(self, images):
        # images 是输入图像 batch，形状通常为 (B, 3, H, W)，当前训练中为 (B, 3, 1024, 1024)。
        features = self.body(images)
        # 先经过 ResNet50 主干，拿到四层中间特征：
        # features["0"], features["1"], features["2"], features["3"]。
        # 此时四层特征通道数分别为 256、512、1024、2048。
        return self.fpn(features)
        # 将四层 ResNet 特征送入 FPN。
        # 返回 OrderedDict，key 仍是 "0"、"1"、"2"、"3"，
        # 但每层通道数都变成 out_channels，即默认 256。
        # SANet 后续：
        # - SA Module 使用 features["3"] 做 patch 级情境判断；
        # - RA 检测头使用全部 FPN 特征做多尺度检测。
