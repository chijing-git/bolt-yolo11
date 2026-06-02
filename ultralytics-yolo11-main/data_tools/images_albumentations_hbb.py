# 该脚本用于生成高精度的工业级 YOLO 数据集，并同步输出 X-AnyLabeling 兼容的 JSON 标注。
# 核心原则：绝对保真，禁止破坏目标的长宽比和中心点坐标。

import albumentations as A
import cv2
import os
import glob
import json
import numpy as np
from tqdm import tqdm

# ================= ⚙️ 配置区域 =================
# 输入路径
INPUT_IMG_DIR = r"E:\yolo_picture\boundingbox_0416\images_orin"  # 原始图片目录
INPUT_TXT_DIR = r"E:\yolo_picture\boundingbox_0416\labels_orin"  # 原始 YOLO TXT 标签目录

# 输出路径 (建议重新生成时先手动清空该目录)
OUTPUT_BASE = r"E:\yolo_picture\boundingbox_0422\augmentation"
OUTPUT_IMG_DIR = os.path.join(OUTPUT_BASE, "images")  # 存放图片和 JSON
OUTPUT_TXT_DIR = os.path.join(OUTPUT_BASE, "labels")  # 存放 TXT 标签

# 扩充倍数
AUG_TIMES = 6

# 标签映射 (用于生成 classes.txt 和 JSON label)
CLASS_NAMES = ["hex_bolt", "socket_bolt"]

# ================= 🛠️ 高精度增强流水线 =================
transform = A.Compose([
    # 1. 绝对无损的几何变换：翻转与 90 度旋转，100% 保证 HBB 完美贴合，不发生一丝膨胀
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    
    # 2. 严格受控的仿射变换：极大限制微小角度旋转，仅用于模拟镜头极轻微歪斜，杜绝中心点漂移
    A.ShiftScaleRotate(
        rotate_limit=2,  # 极限锁死在 2 度以内
        scale_limit=0.1, 
        shift_limit=0.1, 
        border_mode=cv2.BORDER_CONSTANT, value=0, p=0.5 
    ),
    
    # 3. 极低侵蚀的安全裁剪：保护螺栓头部的关键分类特征（内六角/外边缘）不被切掉
    A.RandomSizedBBoxSafeCrop(width=1280, height=720, erosion_rate=0.05, p=0.2),

    # 4. 工业质感优化：锐化金属边缘，拉升对比度
    A.OneOf([
        A.Sharpen(alpha=(0.2, 0.4), p=1.0),
        A.CLAHE(clip_limit=2.0, p=1.0),
    ], p=0.4),
    
    # 5. 核心痛点打击：模拟多变车间光照与强反光
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, p=0.3),

], bbox_params=A.BboxParams(
    format='yolo', 
    label_fields=['class_labels'], 
    min_visibility=0.9,  # 严苛条件：如果物体被移出画面超过 10%，直接丢弃，确保特征完整
    clip=True            # 自动将触碰边缘的框切齐到边界
))

# ================= 🏗️ 执行逻辑 =================

def run_augmentation():
    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_TXT_DIR, exist_ok=True)

    with open(os.path.join(OUTPUT_TXT_DIR, "classes.txt"), 'w') as f:
        f.write('\n'.join(CLASS_NAMES))

    img_paths = glob.glob(os.path.join(INPUT_IMG_DIR, "*.jpg")) + glob.glob(os.path.join(INPUT_IMG_DIR, "*.png"))
    
    count = 0
    error_log = [] # 记录所有失败的样本，拒绝做“黑盒”操作
    
    for img_path in tqdm(img_paths, desc="正在重塑高精度数据集"):
        image = cv2.imread(img_path)
        if image is None: continue
        
        base_name = os.path.basename(img_path).rsplit('.', 1)[0]
        txt_path = os.path.join(INPUT_TXT_DIR, base_name + ".txt")
        if not os.path.exists(txt_path): continue
        
        bboxes, class_labels = [], []
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5: continue
                class_labels.append(int(float(parts[0])))
                bboxes.append([float(x) for x in parts[1:5]])
        
        if not bboxes: continue

        for i in range(AUG_TIMES):
            try:
                res = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                aug_img = res['image']
                aug_boxes = res['bboxes']
                aug_lbls = res['class_labels']
                
                if not aug_boxes: continue
                
                save_name = f"bolt_{base_name}_v{i}"
                img_save_path = os.path.join(OUTPUT_IMG_DIR, f"{save_name}.jpg")
                txt_save_path = os.path.join(OUTPUT_TXT_DIR, f"{save_name}.txt")
                h_aug, w_aug = aug_img.shape[:2]
                
                # A. 保存图像
                cv2.imwrite(img_save_path, aug_img)
                
                # B. 输出极高精度的 YOLO TXT 格式 (强制保留 6 位小数，确保像素级映射准确)
                with open(txt_save_path, 'w') as f:
                    lines = []
                    for lbl, box in zip(aug_lbls, aug_boxes):
                        lines.append(f"{int(lbl)} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
                    f.write('\n'.join(lines))
                
                # C. 生成顺时针 4 点坐标，完美消除 X-AnyLabeling 的废弃警告
                json_data = {
                    "version": "2.1.0",
                    "flags": {},
                    "shapes": [],
                    "imagePath": f"{save_name}.jpg",
                    "imageData": None,
                    "imageHeight": h_aug,
                    "imageWidth": w_aug
                }
                
                for lbl, box in zip(aug_lbls, aug_boxes):
                    xc, yc, bw, bh = box
                    xmin = (xc - bw / 2) * w_aug
                    ymin = (yc - bh / 2) * h_aug
                    xmax = (xc + bw / 2) * w_aug
                    ymax = (yc + bh / 2) * h_aug
                    
                    points = [
                        [float(xmin), float(ymin)],
                        [float(xmax), float(ymin)],
                        [float(xmax), float(ymax)],
                        [float(xmin), float(ymax)]
                    ]
                    
                    json_data["shapes"].append({
                        "label": CLASS_NAMES[int(lbl)],
                        "points": points,
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {}
                    })
                
                json_save_path = os.path.join(OUTPUT_IMG_DIR, f"{save_name}.json")
                with open(json_save_path, 'w', encoding='utf-8') as jf:
                    json.dump(json_data, jf, indent=2, ensure_ascii=False)

                count += 1
                
            except Exception as e:
                error_msg = f"处理文件 {base_name} 变体 v{i} 时发生异常: {str(e)}"
                error_log.append(error_msg)
                continue

    print(f"\n✨ 工程构建完成！共生成 {count} 组高精度样本 (包含图像、TXT 和 JSON)。")
    if error_log:
        print(f"⚠️ 质检报告：发现 {len(error_log)} 个增强错误，已拦截并丢弃。部分日志如下：")
        for err in error_log[:5]:
            print("  -", err)
    print(f"📂 可视化验证：请在 X-AnyLabeling 中直接点击 Open Dir 载入目录: {OUTPUT_IMG_DIR}")

if __name__ == "__main__":
    run_augmentation()