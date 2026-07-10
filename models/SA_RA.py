import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.image_list import ImageList # 【修复点】导入 ImageList

# ==========================================
# 1. SA Module (Situation-Aware Module) 子模块
# ==========================================

class ASAM(nn.Module):
    """自适应语义分析模块"""
    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=5, padding=2)

    def forward(self, F_feat):
        F_bar = self.conv(F_feat)
        semantic_ids = torch.argmax(F_bar, dim=1) 
        return semantic_ids

class DGFUM(nn.Module):
    """动态图特征更新模块"""
    def __init__(self, in_channels, num_classes=3, gamma=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.mahalanobis_transform = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, F_feat, semantic_ids):
        B, C, H, W = F_feat.shape
        F_flat = F_feat.view(B, C, -1)
        ids_flat = semantic_ids.view(B, -1)

        updated_features_batch = []
        
        for b in range(B):
            nodes = []
            for n in range(self.num_classes):
                mask = (ids_flat[b] == n).unsqueeze(0)
                if mask.sum() > 0:
                    node_feat = (F_flat[b] * mask).sum(dim=1) / mask.sum()
                else:
                    node_feat = torch.zeros(C, device=F_feat.device)
                nodes.append(node_feat)
            
            nodes = torch.stack(nodes)
            transformed_nodes = self.mahalanobis_transform(nodes)
            dist_matrix = torch.cdist(transformed_nodes, transformed_nodes, p=2) ** 2
            M = torch.exp(-self.gamma * dist_matrix)
            updated_nodes = torch.matmul(M, nodes)
            
            F_star_b = torch.zeros_like(F_flat[b])
            for n in range(self.num_classes):
                mask = (ids_flat[b] == n).unsqueeze(0)
                F_star_b += (updated_nodes[n].unsqueeze(1) * mask)
            
            updated_features_batch.append(F_star_b)
            
        F_star = torch.stack(updated_features_batch).view(B, C, H, W)
        return F_star

class SDM(nn.Module):
    """场景决策模块"""
    def __init__(self, in_channels, num_classes=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, F_star):
        out = self.conv(F_star)
        logits = self.pool(out).flatten(1)
        return logits

class SAModule(nn.Module):
    """完整的 Situation-Aware Module"""
    def __init__(self, in_channels):
        super().__init__()
        self.asam = ASAM(in_channels)
        self.dgfum = DGFUM(in_channels)
        self.sdm = SDM(in_channels)

    def forward(self, features):
        semantic_ids = self.asam(features)
        F_star = self.dgfum(features, semantic_ids)
        logits = self.sdm(F_star)
        return logits

# ==========================================
# 2. RA Module (Region-Adaptive Module) 
# ==========================================

class RAModule(nn.Module):
    """区域自适应模块"""
    def __init__(self, precision_detector, speed_detector):
        super().__init__()
        self.precision_detector = precision_detector
        self.speed_detector = speed_detector

    @staticmethod
    def _select_features(features, indices):
        if isinstance(features, torch.Tensor):
            return features[indices]
        return {name: feat[indices] for name, feat in features.items()}

    @staticmethod
    def _feature_device(features):
        if isinstance(features, torch.Tensor):
            return features.device
        return next(iter(features.values())).device

    def forward_train(self, features, targets, sa_labels):
        loss_dict = {}
        
        idx_precision = (sa_labels == 1).nonzero(as_tuple=True)[0]
        idx_speed = (sa_labels == 2).nonzero(as_tuple=True)[0]

        if len(idx_precision) > 0:
            feat_prec = self._select_features(features, idx_precision)
            # 【修复点】Tensor 无法直接作为 list 的 index，必须加 .item()
            targets_prec = [targets[i.item()] for i in idx_precision]
            
            loss_prec = self.precision_detector(feat_prec, targets_prec)
            for k, v in loss_prec.items():
                loss_dict[f"{k}_prec"] = v

        if len(idx_speed) > 0:
            feat_speed = self._select_features(features, idx_speed)
            # 【修复点】Tensor 无法直接作为 list 的 index，必须加 .item()
            targets_speed = [targets[i.item()] for i in idx_speed]
            
            loss_speed = self.speed_detector(feat_speed, targets_speed)
            for k, v in loss_speed.items():
                loss_dict[f"{k}_speed"] = v

        return loss_dict

    def forward(self, features, y_pred):
        B = y_pred.shape[0]
        device = self._feature_device(features)
        results = [{
            'boxes': torch.empty((0, 4), device=device),
            'scores': torch.empty(0, device=device),
            'labels': torch.empty(0, dtype=torch.int64, device=device)
        } for _ in range(B)]
        
        idx_precision = (y_pred == 1).nonzero(as_tuple=True)[0]
        idx_speed = (y_pred == 2).nonzero(as_tuple=True)[0]

        if len(idx_precision) > 0:
            feat_prec = self._select_features(features, idx_precision)
            res_prec = self.precision_detector(feat_prec)
            for i, original_idx in enumerate(idx_precision):
                # 【修复点】同样需要 .item()
                results[original_idx.item()] = res_prec[i]
                
        if len(idx_speed) > 0:
            feat_speed = self._select_features(features, idx_speed)
            res_speed = self.speed_detector(feat_speed)
            for i, original_idx in enumerate(idx_speed):
                # 【修复点】同样需要 .item()
                results[original_idx.item()] = res_speed[i]

        return results
    
class TorchvisionDetectorHead(nn.Module):
    """基于 torchvision 封装的纯检测头"""
    def __init__(self, in_channels=256, num_classes=38, anchor_sizes=(32, 64, 128, 256), featmap_names=('0', '1', '2', '3')):
        super().__init__()

        self.featmap_names = list(featmap_names)
        if all(isinstance(size, int) for size in anchor_sizes):
            sizes = list(anchor_sizes)
            while len(sizes) < len(self.featmap_names):
                sizes.append(sizes[-1] * 2)
            anchor_sizes = tuple((size,) for size in sizes[:len(self.featmap_names)])

        anchor_generator = AnchorGenerator(
            sizes=anchor_sizes,
            aspect_ratios=tuple((0.5, 1.0, 2.0) for _ in anchor_sizes)
        )
        
        rpn_head = RPNHead(in_channels, anchor_generator.num_anchors_per_location()[0])
        self.rpn = RegionProposalNetwork(
            anchor_generator=anchor_generator, head=rpn_head,
            fg_iou_thresh=0.7, bg_iou_thresh=0.3,
            batch_size_per_image=256, positive_fraction=0.5,
            pre_nms_top_n={'training': 2000, 'testing': 1000},
            post_nms_top_n={'training': 2000, 'testing': 1000},
            nms_thresh=0.7
        )
        
        box_roi_pool = MultiScaleRoIAlign(featmap_names=self.featmap_names, output_size=7, sampling_ratio=2)
        
        resolution = box_roi_pool.output_size[0]
        box_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels * resolution ** 2, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU()
        )
        
        box_predictor = FastRCNNPredictor(1024, num_classes)
        
        self.roi_heads = RoIHeads(
            box_roi_pool=box_roi_pool, box_head=box_head, box_predictor=box_predictor,
            fg_iou_thresh=0.5, bg_iou_thresh=0.5,
            batch_size_per_image=512, positive_fraction=0.25,
            bbox_reg_weights=None, score_thresh=0.05,
            nms_thresh=0.5, detections_per_img=100
        )

    def forward(self, features, targets=None, image_shapes=None):
        if isinstance(features, torch.Tensor):
            features = {'0': features}
        else:
            features = {name: features[name] for name in self.featmap_names if name in features}
            
        B = list(features.values())[0].shape[0]
        device = list(features.values())[0].device
            
        if image_shapes is None:
            image_shapes = [(1024, 1024) for _ in range(B)]
            
        # 【修复点】构建 torchvision RPN 严格要求的 ImageList 对象
        dummy_tensors = torch.empty((B, 3, 1024, 1024), device=device)
        image_list = ImageList(dummy_tensors, image_shapes)
            
        proposals, proposal_losses = self.rpn(image_list, features, targets)
        detections, detector_losses = self.roi_heads(features, proposals, image_shapes, targets)
        
        if self.training:
            losses = {}
            losses.update(proposal_losses)
            losses.update(detector_losses)
            return losses
        else:
            return detections