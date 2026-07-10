import torch
import torch.nn as nn

from .FPN import R50FPNBackbone

class SANet_Inference_Pipeline(nn.Module):
    def __init__(self, sa_module, ra_module):
        super().__init__()
        # 加载 R50-FPN Backbone，输出多尺度特征
        self.backbone = R50FPNBackbone(pretrained=True, out_channels=256)
        
        # 挂载组员开发的模块
        self.sa_module = sa_module
        self.ra_module = ra_module

    def forward(self, patch_batch):
        """
        patch_batch: (B, 3, 1024, 1024) 的张量
        """
        # 1. Backbone 提取多尺度 FPN 特征
        features = self.backbone(patch_batch)
        sa_features = features["3"]
        
        # 2. 调用 SA 模块进行情境感知预测
        sa_logits = self.sa_module(sa_features)
        y_pred = torch.argmax(sa_logits, dim=1) # 得到 0, 1, 或 2
        
        # 如果整个 Batch 都是 0 (无目标)，直接返回空结果
        if (y_pred == 0).all():
            return [
                {
                    'boxes': torch.empty((0, 4), device=patch_batch.device),
                    'scores': torch.empty(0, device=patch_batch.device),
                    'labels': torch.empty(0, dtype=torch.int64, device=patch_batch.device),
                }
                for _ in range(len(y_pred))
            ]
            
        # 3. 调用 RA 模块获取检测结果 (RA 内部会处理 y_pred == 0 的忽略逻辑)
        detections = self.ra_module(features, y_pred)
        
        return detections