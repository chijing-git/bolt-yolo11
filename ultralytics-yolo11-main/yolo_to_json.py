import json
import os
import cv2
import glob
from tqdm import tqdm

# ================= ⚙️ 配置区域 (请修改为你自己的路径) =================
# 增强后的图片路径
IMG_DIR = r"E:/yolo_picture/bolt_pose_far_approch_0121/far/zengqiang_bolt/images"
# 增强后的标签路径
TXT_DIR = r"E:/yolo_picture/bolt_pose_far_approch_0121/far/zengqiang_bolt/labels"

# 你的类别顺序 (必须和 classes.txt 一致)
CLASSES = ["hex_bolt", "socket_bolt"]
# =================================================================

img_paths = glob.glob(os.path.join(IMG_DIR, "*.jpg")) + glob.glob(os.path.join(IMG_DIR, "*.png"))

for img_path in tqdm(img_paths, desc="正在生成 JSON 标签"):
    img = cv2.imread(img_path)
    if img is None: continue
    h, w, _ = img.shape
    
    base_name = os.path.basename(img_path).rsplit('.', 1)[0]
    txt_path = os.path.join(TXT_DIR, base_name + ".txt")
    
    if not os.path.exists(txt_path): continue

    # 构建标准的 X-AnyLabeling JSON 结构
    json_data = {
        "version": "2.1.0",
        "flags": {},
        "shapes": [],
        "imagePath": os.path.basename(img_path),
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w
    }

    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5: continue
            
            cls_id = int(float(parts[0]))
            x_c, y_c, bw, bh = map(float, parts[1:])
            
            # --- 关键：将 YOLO 归一化坐标转为像素坐标 ---
            x1 = float((x_c - bw / 2) * w)
            y1 = float((y_c - bh / 2) * h)
            x2 = float((x_c + bw / 2) * w)
            y2 = float((y_c + bh / 2) * h)

            shape = {
                "label": CLASSES[cls_id],
                "points": [[x1, y1], [x2, y2]], # 两个点定义一个矩形
                "group_id": None,
                "description": "",
                "shape_type": "rectangle",      # 强制指定为矩形
                "flags": {}
            }
            json_data["shapes"].append(shape)

    # 重点：JSON 文件必须和图片放在同一个文件夹下
    json_save_path = os.path.join(IMG_DIR, base_name + ".json")
    with open(json_save_path, 'w', encoding='utf-8') as jf:
        json.dump(json_data, jf, indent=2, ensure_ascii=False)

print(f"\n✅ 转换完成！请直接在 X-AnyLabeling 中 Open Dir 打开图片文件夹即可。")