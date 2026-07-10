import numpy as np
import cv2

def slice_large_image(image, patch_size=1024, stride=824):
    """
    将大尺寸图像裁剪为带有坐标偏移的局部切片。
    如果图像尺寸小于 patch_size，会自动进行边缘 Padding。
    """
    H, W, C = image.shape
    
    # === 针对 FAIR1M 的安全补丁：自动 Padding ===
    pad_h = max(0, patch_size - H)
    pad_w = max(0, patch_size - W)
    
    # 如果原图真的比 1024 还小，我们在右边和下边补零（或纯色填充）
    if pad_h > 0 or pad_w > 0:
        # 使用 cv2.copyMakeBorder 进行边缘填充 (BORDER_CONSTANT 默认填黑边)
        image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        H, W, C = image.shape # 更新填充后的尺寸
    # ============================================

    patches = []
    offsets = []
    
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            # 处理边界情况，确保切片大小严格为 patch_size
            y_start = min(y, max(0, H - patch_size))
            x_start = min(x, max(0, W - patch_size))
            y_end = y_start + patch_size
            x_end = x_start + patch_size
            
            patch = image[y_start:y_end, x_start:x_end, :]
            patches.append(patch)
            offsets.append((x_start, y_start))
            
            if x_start + patch_size >= W:
                break
        if y_start + patch_size >= H:
            break
            
    return patches, offsets