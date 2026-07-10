#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import torch.nn as nn
import torchvision.models as models
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import FeaturePyramidNetwork


class R50FPNBackbone(nn.Module):
    """ResNet50 backbone with an FPN neck for multi-scale detection."""

    def __init__(self, pretrained=True, out_channels=256):
        super().__init__()
        resnet = models.resnet50(pretrained=pretrained)

        self.body = IntermediateLayerGetter(
            resnet,
            return_layers={
                "layer1": "0",
                "layer2": "1",
                "layer3": "2",
                "layer4": "3",
            },
        )
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[256, 512, 1024, 2048],
            out_channels=out_channels,
        )
        self.out_channels = out_channels

    def forward(self, images):
        features = self.body(images)
        return self.fpn(features)
