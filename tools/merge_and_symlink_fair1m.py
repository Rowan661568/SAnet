#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
import sys
import xml.etree.ElementTree as ET
import json
import cv2
from tqdm import tqdm

def get_fair1m_explicit_paths(root_dir):
    """
    根据用户提供的精确路径，挨个遍历指定的子文件夹，不进行全局搜索。
    """
    image_paths = {} # {filename_no_ext: full_absolute_path}
    xml_paths = {}   # {filename_no_ext: full_absolute_path}
    
    # 精确指定你给出的图片文件夹列表
    image_dirs = [
        os.path.join(root_dir, "train/part1/images"),
        os.path.join(root_dir, "train/part2/images-1"),
        os.path.join(root_dir, "train/part2/images-2")
    ]
    
    # 精确指定你给出的标签文件夹列表
    xml_dirs = [
        os.path.join(root_dir, "train/part1/labelXml"),
        os.path.join(root_dir, "train/part2/labelXml")
    ]
    
    print("[*] 正在按照精确路径列表扫描文件...")
    
    # 1. 遍历指定的图片文件夹
    for img_dir in image_dirs:
        if not os.path.exists(img_dir):
            print(f"[-] 警告: 找不到图片路径 {img_dir}")
            continue
        for file in os.listdir(img_dir):
            if file.endswith('.tif'):
                name_no_ext = os.path.splitext(file)[0]
                image_paths[name_no_ext] = os.path.join(img_dir, file)
                
    # 2. 遍历指定的 XML 文件夹
    for xml_dir in xml_dirs:
        if not os.path.exists(xml_dir):
            print(f"[-] 警告: 找不到标签路径 {xml_dir}")
            continue
        for file in os.listdir(xml_dir):
            if file.endswith('.xml'):
                name_no_ext = os.path.splitext(file)[0]
                xml_paths[name_no_ext] = os.path.join(xml_dir, file)
                
    return image_paths, xml_paths

def parse_xml_to_coco_bbox(xml_path, image_id, categories):
    """
    解析 FAIR1M 原生 XML 标注的多边形点集，转换为 COCO 格式的水平框(HBB)
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print(f"\n[-] 警告: XML 文件解析损坏，跳过: {xml_path}, 错误: {e}")
        return []
    
    annotations = []
    for obj in root.findall('objects/object'):
        poss_res = obj.find('possibleresult/name')
        if poss_res is None or poss_res.text is None:
            continue
        cls_name = poss_res.text.strip()
        
        if cls_name not in categories: 
            continue
        
        points = []
        for point in obj.findall('points/point'):
            if point.text and ',' in point.text:
                try:
                    pt_x = float(point.text.split(',')[0])
                    pt_y = float(point.text.split(',')[1])
                    points.append([pt_x, pt_y])
                except ValueError:
                    continue
        
        if len(points) < 3: 
            continue 
        
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        width = x_max - x_min
        height = y_max - y_min
        
        annotations.append({
            "image_id": image_id,
            "category_id": categories[cls_name],
            "bbox": [round(x_min, 2), round(y_min, 2), round(width, 2), round(height, 2)],
            "area": round(width * height, 2),
            "iscrowd": 0
        })
    return annotations

def main():
    # 严格配置你指定的绝对路径
    src_root_dir = "/mnt/md0/zyd/Data2/FAIR1M"
    dst_img_dir = "/mnt/md0/zyd/Data2/FAIR1M_FINAL/images"
    dst_ann_dir = "/mnt/md0/zyd/Data2/FAIR1M_FINAL/annotations"
    
    save_json_path = os.path.join(dst_ann_dir, "train_full.json")
    
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_ann_dir, exist_ok=True)

    classes = [
        'Boeing737', 'Boeing747', 'Boeing777', 'Boeing787', 'ARJ21', 
        'C919', 'A321', 'A330', 'A350', 'A220', 'other-airplane', 
        'Passenger Ship', 'Motorboat', 'Fishing Boat', 'Tugboat', 
        'Engineering Ship', 'Liquid Cargo Ship', 'Dry Cargo Ship', 
        'Warship', 'other-ship', 'Small Car', 'Bus', 'Cargo Truck', 
        'Dump Truck', 'Van', 'Trailer', 'Tractor', 'Excavator', 
        'Truck Tractor', 'other-vehicle', 'Basketball Court', 
        'Tennis Court', 'Football Field', 'Baseball Field', 
        'Intersection', 'Roundabout', 'Bridge'
    ]
    categories = {name: i + 1 for i, name in enumerate(classes)}
    
    # 1. 精确定点扫描
    image_paths, xml_paths = get_fair1m_explicit_paths(src_root_dir)
    print(f"[+] 扫描完毕。共检索到图片: {len(image_paths)} 张，XML标注: {len(xml_paths)} 个。")
    
    coco_data = {
        "images": [], 
        "annotations": [], 
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(classes)]
    }
    
    img_id = 0
    ann_id = 0
    success_count = 0
    
    print("\n[*] 开始进行图片软链接与标签合并...")
    for name, img_path in tqdm(image_paths.items(), desc="处理进度"):
        if name not in xml_paths:
            continue 
        
        # 读取尺寸
        img_mat = cv2.imread(img_path)
        if img_mat is None:
            continue 
        h, w, _ = img_mat.shape
        
        # 软链接图片
        base_img_name = os.path.basename(img_path) 
        target_link_path = os.path.join(dst_img_dir, base_img_name)
        if not os.path.exists(target_link_path) and not os.path.islink(target_link_path):
            os.symlink(img_path, target_link_path)
            
        coco_data["images"].append({
            "id": img_id,
            "width": w,
            "height": h,
            "file_name": base_img_name 
        })
        
        # 解析标签
        anns = parse_xml_to_coco_bbox(xml_paths[name], img_id, categories)
        for ann in anns:
            ann["id"] = ann_id
            coco_data["annotations"].append(ann)
            ann_id += 1
            
        img_id += 1
        success_count += 1
        
    print(f"\n[*] 正在将 COCO 字典写入文件: {save_json_path} ...")
    with open(save_json_path, 'w') as f:
        json.dump(coco_data, f)
        
    print("=" * 60)
    print(f"[+] 大功告成！成功软链接并合并图片数: {success_count} 张")
    print(f"[+] 总检测框(BBox): {ann_id} 个")
    print(f"[+] 统一合并后的标签路径: {save_json_path}")
    print(f"[+] 统一软复制后的图片路径: {dst_img_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()