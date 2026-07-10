import torch
import torchvision

def process_large_image_hbb(image, pipeline_model, preprocess_fn, device="cuda"):
    """
    处理单张大图的完整推理流程，包含切片、特征提取、SA/RA推断、HBB坐标映射及全局NMS。
    
    参数:
        image: 原始大尺寸图像 (H, W, C) numpy array
        pipeline_model: 包含了 Backbone + SA + RA 的联合模型
        preprocess_fn: 图像预处理函数，负责将 numpy 切片列表转换为 tensor 并归一化
        device: 推理设备
    """
    # 1. 图像切片 (复用之前的 slice_large_image 函数)
    # 论文中设定切片大小为 1024x1024，测试阶段步长设为 824 [cite: 1454]
    patches, offsets = slice_large_image(image, patch_size=1024, stride=824)
    
    global_boxes = []
    global_scores = []
    global_labels = []
    
    pipeline_model.eval()
    pipeline_model.to(device)
    
    # 论文实验中测试阶段的 batch size 设置为 1 [cite: 1456]，
    # 但实际为了充分利用 GPU，可以适当增大（这里设为 4，具体请视显卡显存而定）
    batch_size = 4 
    
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_patches = patches[i : i+batch_size]
            batch_offsets = offsets[i : i+batch_size]
            
            # --- 预处理模块 ---
            # 将 numpy 数组转换为 PyTorch 期望的 (B, C, H, W) 格式，并完成均值方差归一化
            tensor_batch = preprocess_fn(batch_patches).to(device) 
            
            # --- 局部检测结果推断 ---
            batch_detections = pipeline_model(tensor_batch)
            
            # --- 局部坐标映射回全局大图坐标 ---
            for j, det in enumerate(batch_detections):
                # 如果当前切片没有检测到任何目标，直接跳过
                if det['boxes'].shape[0] == 0:
                    continue
                    
                offset_x, offset_y = batch_offsets[j]
                
                # 提取当前的水平边界框 (N, 4)，格式必须为 [x_min, y_min, x_max, y_max]
                shifted_boxes = det['boxes'].clone()
                
                # 确定使用水平框 (HBB) 后，只需对 x 和 y 坐标分别加上全局偏移量
                shifted_boxes[:, 0] += offset_x  # x_min
                shifted_boxes[:, 1] += offset_y  # y_min
                shifted_boxes[:, 2] += offset_x  # x_max
                shifted_boxes[:, 3] += offset_y  # y_max
                
                global_boxes.append(shifted_boxes)
                global_scores.append(det['scores'])
                global_labels.append(det['labels'])
                
    # --- 4. 全局结果聚合与 NMS ---
    # 如果整张大图在所有切片里都没有任何检测结果，返回空张量
    if len(global_boxes) == 0:
        return torch.empty((0, 4)), torch.empty(0), torch.empty(0)
        
    # 拼接全图所有的有效检测结果
    global_boxes = torch.cat(global_boxes, dim=0)
    global_scores = torch.cat(global_scores, dim=0)
    global_labels = torch.cat(global_labels, dim=0)
    
    # 执行全局 NMS
    # 论文中明确提到，映射回原大图后，应用阈值为 0.1 的 NMS 来消除冗余边界框 [cite: 1454]
    # 注意：这里推荐使用 batched_nms 而不是 nms。batched_nms 会按类别独立进行非极大值抑制，
    # 这样一辆车（类别A）和一个集装箱（类别B）如果重叠度较高，就不会被互相误杀。
    keep_indices = torchvision.ops.batched_nms(
        boxes=global_boxes, 
        scores=global_scores, 
        idxs=global_labels, 
        iou_threshold=0.1
    )
    
    final_boxes = global_boxes[keep_indices]
    final_scores = global_scores[keep_indices]
    final_labels = global_labels[keep_indices]
    
    return final_boxes, final_scores, final_labels