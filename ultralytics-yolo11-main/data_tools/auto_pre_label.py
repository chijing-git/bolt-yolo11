import os
import json
import cv2
from ultralytics import YOLO

#/************************************************************
# 专家级 LabelMe 自动预标注流水线   
# 仅利用 best.pt 权重，无需 yaml 配置。自动生成带有严格 group_id 的检测框。
# 适用于 LabelMe 5.10+，生成的 JSON 文件完全兼容最新版本的 LabelMe，且不包含冗余的 imageData 字段。
# 该脚本会遍历指定文件夹下的所有图片，使用 YOLO 模型进行推理，并将检测结果转换为 LabelMe 的 JSON 格式，自动分配唯一的 group_id，确保每个目标框都被正确标识。
# 使用前请确保已安装 ultralytics 库，并将 MODEL_WEIGHTS 和 IMAGE

def auto_annotate_labelme(model_path, image_dir, conf_threshold=0.6):
    """
    专家级 LabelMe 自动预标注流水线
    仅利用 best.pt 权重，无需 yaml 配置。自动生成带有严格 group_id 的检测框。
    """
    print(f"[*] 正在加载强监督模型权重: {model_path}")
    # 1. 极简加载：只认权重，直接读取内部的类别字典
    model = YOLO(model_path)
    print(f"[*] 模型内置类别字典已提取: {model.names}")
    
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    
    # 2. 遍历指定文件夹下的所有图片
    for filename in os.listdir(image_dir):
        if not filename.lower().endswith(valid_extensions):
            continue
            
        image_path = os.path.join(image_dir, filename)
        
        # 使用 OpenCV 读取图片获取宽高，兼容底层张量逻辑
        img = cv2.imread(image_path)
        if img is None:
            print(f"[!] 警告: 无法读取图像 {filename}，已跳过。")
            continue
        h, w = img.shape[:2]
        
        # 3. 模型执行严苛推理 (宁缺毋滥，置信度阈值把控)
        results = model(image_path, conf=conf_threshold, verbose=False)
        
        # 4. 构建绝对兼容 LabelMe 5.10+ 的原生 JSON 骨架
        # 这里坚决不保存 imageData(Base64)，保持文件极度清爽
        labelme_data = {
            "version": "5.10.1",
            "flags": {},
            "shapes": [],
            "imagePath": filename,
            "imageData": None, 
            "imageHeight": h,
            "imageWidth": w
        }
        
        # 5. 解析底层张量并注入几何逻辑
        group_id_counter = 1
        
        # result.boxes 包含了这张图片里所有的检测框
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # 提取绝对坐标 (x1, y1, x2, y2) 并转换为 Python 原生浮点数
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # 提取类别 ID 并映射为英文标签名称 (如 'hex_bolt')
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id] 
                
                # 组装单一目标的拓扑结构
                shape = {
                    "label": class_name,
                    "points": [
                        [x1, y1],
                        [x2, y2]
                    ],
                    "group_id": group_id_counter, # 核心绑定：全自动分配唯一 ID
                    "description": "",
                    "shape_type": "rectangle",
                    "flags": {}
                }
                labelme_data["shapes"].append(shape)
                group_id_counter += 1 # ID 递增，绝不重复
                
        # 6. 生成同名 JSON，完美执行“混合文件夹”防错策略
        json_path = os.path.splitext(image_path)[0] + ".json"
        
        # 专家级数据保护锁：如果文件已存在，则跳过（绝对防止覆盖你的人工标注）
        if os.path.exists(json_path):
            print(f"[-] 跳过: {filename} (JSON 已存在，保护原有数据)")
            continue
            
        # 只有在检测到目标时才生成 JSON（如果你希望没有目标的图也生成空 JSON，可以把这个 if 去掉）
        if group_id_counter > 1:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(labelme_data, f, ensure_ascii=False, indent=2)
            print(f"[+] 成功预标注: {filename} -> 注入 {group_id_counter - 1} 个高精度目标框")
        else:
            print(f"[~] 未检测到目标: {filename}")

if __name__ == "__main__":
    # =========================================================================
    # 【专家配置区】 所有的路径都在这里！
    # =========================================================================
    
    # 1. 你的 YOLO 模型权重绝对路径 (你训练好的 Bounding Box 模型)
    MODEL_WEIGHTS = r"E:\yolov11_code\ultralytics-8.3.39\runs\detect\boundingbox0123\weights\best.pt"
    
    # 2. 你的【图片文件夹】绝对路径 (你想给哪个文件夹里的图片做预标注，就填哪个)
    # 代码会直接把生成的 .json 文件塞进这个文件夹里，和图片放在一起
    IMAGE_DIRECTORY = r"E:\yolo_picture\bolt_pose_far_approch_0121\bolt_real_dataset" 
    
    # =========================================================================
    # 开始执行降维打击s
    # 置信度设为 0.6，确保画出来的框都是极其准确的
    # =========================================================================
    auto_annotate_labelme(
        model_path=MODEL_WEIGHTS, 
        image_dir=IMAGE_DIRECTORY, 
        conf_threshold=0.6
    )