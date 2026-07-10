import os
import json
from tqdm import tqdm

def calculate_intersection_and_clip(bbox, patch_coords, patch_size=1024):
    """
    计算 BBox 与切片的交集，并返回局部坐标和交并比(此处采用交叉面积占比)。
    bbox: [x, y, w, h] 全局坐标
    patch_coords: (px, py) 切片的左上角全局坐标
    """
    bx, by, bw, bh = bbox
    px, py = patch_coords
    
    # 1. 计算全局坐标系下的边界
    ix_min = max(bx, px)
    iy_min = max(by, py)
    ix_max = min(bx + bw, px + patch_size)
    iy_max = min(by + bh, py + patch_size)
    
    # 2. 计算交集长宽与面积
    iw = max(0, ix_max - ix_min)
    ih = max(0, iy_max - iy_min)
    inter_area = iw * ih
    
    # 原 BBox 面积
    bbox_area = bw * bh
    if bbox_area == 0:
        return None, 0.0
        
    # 计算交集面积占原目标面积的比例 (Intersection Ratio)
    inter_ratio = inter_area / bbox_area
    
    # 3. 转换为切片内部的局部坐标 (Local Coordinates)
    local_x = ix_min - px
    local_y = iy_min - py
    local_bbox = [local_x, local_y, iw, ih]
    
    return local_bbox, inter_ratio

def generate_sanet_labels_engineered(
    coco_json_path, 
    save_path, 
    patch_size=1024, 
    stride=824, 
    min_inter_ratio=0.5
):
    print(f"正在加载标注文件: {coco_json_path} ...")
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)

    # 构建快速索引字典，提升检索速度
    imgid2info = {img['id']: img for img in coco_data['images']}
    imgid2anns = {img['id']: [] for img in coco_data['images']}
    for ann in coco_data['annotations']:
        imgid2anns[ann['image_id']].append(ann)

    sanet_dataset = []
    
    print("开始生成切片与 SA 标签...")
    # 使用 tqdm 包装，实时查看处理进度与预估时间
    for img_id, img_info in tqdm(imgid2info.items(), desc="处理图像"):
        img_w, img_h = img_info['width'], img_info['height']
        anns = imgid2anns[img_id]

        # 如果图像本身比切片还小，做个防越界保护
        img_w = max(img_w, patch_size)
        img_h = max(img_h, patch_size)

        for y in range(0, img_h, stride):
            for x in range(0, img_w, stride):
                # 严格对齐右下角边界，防止越界填黑边
                y_start = min(y, img_h - patch_size)
                x_start = min(x, img_w - patch_size)
                
                patch_anns = []
                n_small = 0
                n_large = 0
                
                for ann in anns:
                    local_bbox, inter_ratio = calculate_intersection_and_clip(
                        ann['bbox'], 
                        (x_start, y_start), 
                        patch_size
                    )
                    
                    # 只有当目标在切片内的可视面积比例 >= min_inter_ratio 时，才判定为有效目标
                    if inter_ratio >= min_inter_ratio:
                        # 论文规则：依据面积判断大小目标 (70*70 = 4900)
                        # 注意：这里我们使用目标截断后的实际可见面积来判断
                        _, _, local_w, local_h = local_bbox
                        visible_area = local_w * local_h
                        
                        if visible_area <= 4900:
                            n_small += 1
                        else:
                            n_large += 1
                            
                        patch_anns.append({
                            'category_id': ann['category_id'],
                            'bbox': local_bbox,
                            'inter_ratio': round(inter_ratio, 3) # 记录比例，方便后续 debug
                        })

                # SA 标签判定逻辑
                if n_small == 0 and n_large == 0:
                    sa_label = 0
                elif n_small >= n_large:
                    sa_label = 1
                else:
                    sa_label = 2

                sanet_dataset.append({
                    'image_name': img_info['file_name'],
                    'patch_coords': [x_start, y_start],
                    'sa_label': sa_label,
                    'annotations': patch_anns
                })

                if x_start + patch_size >= img_w: break
            if y_start + patch_size >= img_h: break

    # 写入文件
    print(f"\n正在保存生成的 JSON 到 {save_path} ...")
    with open(save_path, 'w') as f:
        json.dump(sanet_dataset, f)
    
    # 打印一些统计数据供你核对
    count_0 = sum(1 for d in sanet_dataset if d['sa_label'] == 0)
    count_1 = sum(1 for d in sanet_dataset if d['sa_label'] == 1)
    count_2 = sum(1 for d in sanet_dataset if d['sa_label'] == 2)
    print(f"处理完成！共生成切片 {len(sanet_dataset)} 个。")
    print(f"标签分布 -> 背景(0): {count_0}, 小目标(1): {count_1}, 大目标(2): {count_2}")

if __name__ == "__main__":
    # 配置你服务器上的绝对路径
    DATA_DIR = "/mnt/md0/zyd/Data2/FAIR1M_FINAL"
    
    train_input = os.path.join(DATA_DIR, "annotations/train_split.json")
    train_output = os.path.join(DATA_DIR, "annotations/sanet_train_1024.json")
    
    val_input = os.path.join(DATA_DIR, "annotations/val_split.json")
    val_output = os.path.join(DATA_DIR, "annotations/sanet_val_1024.json")
    
    print("=== 开始处理训练集 ===")
    generate_sanet_labels_engineered(train_input, train_output)
    
    print("=== 开始处理验证集 ===")
    generate_sanet_labels_engineered(val_input, val_output)