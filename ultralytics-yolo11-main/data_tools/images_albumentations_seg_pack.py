"""
 images_albumentations_seg.py — 螺栓分割数据集离线增强脚本

 ▸ 功能概述：
   对已划分好的 train/val 分割数据集进行离线数据增强。
   - train 集：每张原始图生成 AUG_TIMES 张增强样本（原始图也保留）
   - val 集：原封不动复制（不做任何增强，保证评估客观性）

  ▸ 输入：dataset_clean_seg_split  (split_seg.py 的输出)
    ├── images/train/   训练图片
    ├── images/val/     验证图片
    ├── labels/train/   训练标签（YOLO seg polygon）
    └── labels/val/     验证标签

  ▸ 输出：ultralytics-yolo11-main/dataset/dataset_clean_seg_split_aug/
   (与原始数据完全隔离的全新目录)

 ▸ 四类螺栓类别映射：
   0: hex_bolt      六角螺栓
   1: socket_bolt    内六角螺栓
   2: flange_bolt    法兰面螺栓
   3: crosshead_bolt 十字槽螺栓

 ▸ 增强策略（AUG_TIMES=4，每张生成 4 个变体）：
   ┌─────────────────────────────────────────────────────────────┐
   │ 像素级变换（不影响 polygon 坐标）：                            │
   │   • MotionBlur         运动模糊（模拟机械臂动态残影）          │
   │   • CLAHE              金属高光纹理增强（clip_limit=4.0）      │
   │   • GaussNoise         低照度 CMOS 噪声                       │
   │   • ISONoise           传感器增益噪声                         │
   │   • ImageCompression   JPEG 压缩伪影（模拟相机取流）           │
   │   • HueSaturationValue 色温波动（模拟产线光源变化）            │
   │   • RandomBrightnessContrast  光照突变（过曝/阴影模拟）        │
   ├─────────────────────────────────────────────────────────────┤
   │ 空间变换（同步更新 polygon 坐标）：                            │
   │   • HorizontalFlip     水平翻转                               │
   │   • VerticalFlip       垂直翻转                               │
   │   • RandomRotate90     90° 旋转（螺栓方向无关）                │
   ├─────────────────────────────────────────────────────────────┤
   │ 已剔除：                                                      │
   │   ✗ CoarseDropout     避免 mask 穿孔导致分割训练不稳定         │
   └─────────────────────────────────────────────────────────────┘

 ▸ 核心技术要点：
   1. polygon 顶点通过 KeypointParams(format='xy') 管理
   2. OpenCV BGR ↔ Albumentations RGB 通道转换已严谨处理
   3. label_fields=['class_labels'] 确保类别 ID 正确传递

 ▸ 配置说明：
   AUG_TIMES = 4   → 增强倍数（每张 train 图生成 4 张新图）
   如需调整策略：修改下方 transform 的 A.Compose 列表

 ▸ 执行方式：
   python images_albumentations_seg.py

 ▸ 运行顺序（整体数据流水线）：
   ① convert_json_to_seg_txt.py  → JSON → YOLO seg txt
   ② count_classes.py            → 统计各类别实例数
   ③ split_seg.py                → 划分 train/val
   ④ images_albumentations_seg.py → 离线增强（仅 train，本脚本）
   ⑤ train_yolo11n_seg.py        → 模型训练

 ▸ 预期输出规模（截止 2026-05-21）：
   原始 train: ~500~600 张  →  增强后: ~2,500~3,000 张 (包含原始)
   val:        ~100~140 张  →  不变（无增强）

 ▸ 依赖：albumentations, opencv-python, numpy, tqdm
"""

# 核心原则：
#   1. 仅增强 train 集，val 集原封不动复制（保证评估客观性）
#   2. 像素级变换（CLAHE、噪声、亮度等）通过 KeypointParams 自然与 polygon 坐标解耦
#   3. 空间变换（Flip、Rotate90）由 albumentations 自动同步更新 polygon 坐标
#   4. 剔除 CoarseDropout —— 避免 mask 穿孔导致分割训练不稳定
#   5. 【专家修正】严谨处理 OpenCV(BGR) 与 Albumentations(RGB) 的通道转换

import albumentations as A
import cv2
import os
import glob
import numpy as np
from tqdm import tqdm
import shutil

# ================= 配置区域 =================
# 输入：已划分好的数据集（train + val）
INPUT_BASE = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_dedup_0522_seg_split"

# 输出：增强后的新数据集，放置在项目 dataset 目录下（与原始数据完全隔离）
OUTPUT_BASE = r"E:\Bolt_Assembly_MLOps\ultralytics-yolo11-main\dataset\dataset_dedup_0522_seg_split_aug"

# 增强倍数：每张原始 train 图生成 AUG_TIMES 张新图
AUG_TIMES = 4

# 类别映射
CLASS_NAMES = ["hex_bolt", "socket_bolt", "flange_bolt", "crosshead_bolt"]

# ================= 增强流水线 =================
# 【设计说明】
#   - 使用 KeypointParams(format='xy') 管理 polygon 顶点坐标
#   - 像素级变换（CLAHE/GaussNoise/ISONoise/ImageCompression/HueSaturationValue/
#     RandomBrightnessContrast）：仅作用于 image，不改变 keypoints
#   - 空间变换（HorizontalFlip/VerticalFlip/RandomRotate90）：同步作用于 image 和 keypoints
#   - 运动模糊（MotionBlur）：仅作用于 image，keypoints 不变
#   - 已剔除 CoarseDropout：防止 mask 穿孔效应导致分割训练不稳定
#   - label_fields=['class_labels'] 确保每个 keypoint 组对应的类别 ID 正确传递
transform = A.Compose([
    # 1. 运动模糊：模拟机械臂 Eye-in-Hand 移动取流时的动态残影
    A.MotionBlur(blur_limit=7, p=0.3),

    # 2. 金属高光纹理增强（CLAHE）：仅作用于 Image，不动坐标
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),

    # 3. 暗光与噪声模拟：低照度 CMOS 噪声、传感器增益噪声
    A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
    A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),

    # 4. 图像压缩伪影 + 光源色温波动
    A.ImageCompression(quality_range=(60, 100), p=0.3),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),

    # 5. 光照突变：模拟产线单侧强光突发过曝或大面积阴影
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),

    # 6. 安全的几何变换：90° 旋转 + 水平/垂直翻转（螺栓方向无关，不会产生 mask 膨胀）
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),

], keypoint_params=A.KeypointParams(
    format='xy',                # 每个 keypoint 是 (x, y) 像素坐标
    remove_invisible=False,     # 保留所有点，避免 polygon 断边
    label_fields=['class_labels']  # 关键：将类别 ID 与 keypoint 组绑定
))


# ================= 辅助函数 =================

def parse_yolo_seg_label(txt_path, img_w, img_h):
    """
    解析 YOLO seg txt 文件，返回：
      polygons: list of list of (x, y) 像素坐标
      class_ids: list of int
    """
    polygons = []
    class_ids = []
    if not os.path.exists(txt_path):
        return polygons, class_ids

    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:  # 至少 class_id + 3个点(6个坐标)
                continue
            cls_id = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
            # 归一化坐标 → 像素坐标
            points = []
            for i in range(0, len(coords), 2):
                x = coords[i] * img_w
                y = coords[i + 1] * img_h
                points.append((x, y))
            polygons.append(points)
            class_ids.append(cls_id)
    return polygons, class_ids


def yolo_seg_to_txt(polygons, class_ids, img_w, img_h):
    """将 polygon 像素坐标转回 YOLO seg 归一化格式字符串"""
    lines = []
    for cls_id, points in zip(class_ids, polygons):
        norm_parts = [str(int(cls_id))]
        for (x, y) in points:
            xn = x / img_w
            yn = y / img_h
            xn = max(0.0, min(1.0, xn))
            yn = max(0.0, min(1.0, yn))
            norm_parts.append(f"{xn:.6f}")
            norm_parts.append(f"{yn:.6f}")
        lines.append(" ".join(norm_parts))
    return "\n".join(lines)


def process_train_set():
    """增强 train 集：每张图生成 AUG_TIMES 张新图，原始图也保留"""
    input_img_dir = os.path.join(INPUT_BASE, "images", "train")
    input_lbl_dir = os.path.join(INPUT_BASE, "labels", "train")
    output_img_dir = os.path.join(OUTPUT_BASE, "images", "train")
    output_lbl_dir = os.path.join(OUTPUT_BASE, "labels", "train")

    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_lbl_dir, exist_ok=True)

    img_paths = (glob.glob(os.path.join(input_img_dir, "*.jpg")) +
                 glob.glob(os.path.join(input_img_dir, "*.png")) +
                 glob.glob(os.path.join(input_img_dir, "*.bmp")))

    if not img_paths:
        print(f"❌ 错误：train 图片目录为空 {input_img_dir}")
        return

    aug_count = 0
    copy_count = 0
    error_log = []

    for img_path in tqdm(img_paths, desc="增强 train 集"):
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            continue

        h, w = image_bgr.shape[:2]
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        txt_path = os.path.join(input_lbl_dir, base_name + ".txt")

        # 1. 先复制原始图片和标签到输出目录（保留原始样本）
        dst_img = os.path.join(output_img_dir, f"{base_name}.jpg")
        dst_lbl = os.path.join(output_lbl_dir, f"{base_name}.txt")
        cv2.imwrite(dst_img, image_bgr)
        if os.path.exists(txt_path):
            shutil.copy(txt_path, dst_lbl)
        copy_count += 1

        # 2. 解析标签
        polygons, class_ids = parse_yolo_seg_label(txt_path, w, h)
        if not polygons:
            continue

        # 【核心修正】：将 OpenCV 的 BGR 转换为 RGB，再送入 Albumentations
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # 3. 生成 AUG_TIMES 张增强样本
        for aug_idx in range(AUG_TIMES):
            try:
                # 将所有 polygon 的顶点展平为 keypoints 列表
                # 同时记录每个点属于哪个 polygon（用于 label_fields 中的 class_labels）
                all_keypoints = []
                all_class_labels = []  # 每个 keypoint 对应的 class_id

                for cls_id, pts in zip(class_ids, polygons):
                    for (px, py) in pts:
                        all_keypoints.append((px, py))
                        all_class_labels.append(int(cls_id))

                if not all_keypoints:
                    continue

                # 执行增强（传入 RGB 图像）
                res = transform(
                    image=image_rgb,
                    keypoints=all_keypoints,
                    class_labels=all_class_labels
                )

                aug_img_rgb = res['image']
                aug_keypoints = res['keypoints']  # list of (x, y)
                aug_class_labels = res['class_labels']

                if not aug_keypoints:
                    continue

                # 【核心修正】：将 Albumentations 输出的 RGB 转回 BGR 用于保存
                aug_img_bgr = cv2.cvtColor(aug_img_rgb, cv2.COLOR_RGB2BGR)

                # 重建 polygon 列表
                h_aug, w_aug = aug_img_bgr.shape[:2]

                # 按原始分组重建 polygon
                point_idx = 0
                aug_polygons = []
                aug_cls_ids = []
                for cls_id, original_pts in zip(class_ids, polygons):
                    num_pts = len(original_pts)
                    poly_pts = []
                    valid = True
                    for j in range(num_pts):
                        if point_idx >= len(aug_keypoints):
                            valid = False
                            break
                        kp = aug_keypoints[point_idx]
                        # albumentations 返回的是 (x, y) tuple
                        poly_pts.append((float(kp[0]), float(kp[1])))
                        point_idx += 1
                    if valid and len(poly_pts) >= 3:
                        aug_polygons.append(poly_pts)
                        aug_cls_ids.append(cls_id)

                if not aug_polygons:
                    continue

                # 保存增强后的图片和标签
                save_name = f"{base_name}_aug{aug_idx}"
                aug_img_path = os.path.join(output_img_dir, f"{save_name}.jpg")
                aug_lbl_path = os.path.join(output_lbl_dir, f"{save_name}.txt")

                cv2.imwrite(aug_img_path, aug_img_bgr)
                lbl_content = yolo_seg_to_txt(aug_polygons, aug_cls_ids, w_aug, h_aug)
                with open(aug_lbl_path, 'w') as f:
                    f.write(lbl_content)

                aug_count += 1

            except Exception as e:
                error_msg = f"处理 {base_name} 变体 aug{aug_idx} 时异常: {str(e)}"
                error_log.append(error_msg)

    print(f"\n✅ Train 集处理完成！")
    print(f"   原始样本（直接复制）: {copy_count}")
    print(f"   增强生成样本: {aug_count}")
    print(f"   train 集总样本数: {copy_count + aug_count}")

    if error_log:
        print(f"\n⚠️ 质检报告：发现 {len(error_log)} 个增强错误，已丢弃。前5条：")
        for err in error_log[:5]:
            print("  -", err)


def copy_val_set():
    """复制 val 集：不做任何增强，保持评估客观性"""
    for sub in ["images", "labels"]:
        src = os.path.join(INPUT_BASE, sub, "val")
        dst = os.path.join(OUTPUT_BASE, sub, "val")

        if not os.path.exists(src):
            print(f"⚠️ 源 val 目录不存在: {src}，跳过")
            continue

        os.makedirs(dst, exist_ok=True)

        file_count = 0
        for fname in os.listdir(src):
            src_file = os.path.join(src, fname)
            dst_file = os.path.join(dst, fname)
            if os.path.isfile(src_file):
                shutil.copy2(src_file, dst_file)
                file_count += 1

        print(f"   val/{sub}: 复制 {file_count} 个文件（无增强）")


# ================= 主流程 =================

if __name__ == "__main__":
    print("=" * 60)
    print("螺栓分割数据集离线增强 (YOLO Polygon)")
    print(f"输入路径: {INPUT_BASE}")
    print(f"输出路径: {OUTPUT_BASE}")
    print(f"增强倍数: {AUG_TIMES}x")
    print(f"仅增强 train 集，val 集原封不动")
    print("=" * 60)

    print("\n📦 Step 1/3: 清理输出目录...")
    if os.path.exists(OUTPUT_BASE):
        shutil.rmtree(OUTPUT_BASE)
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    print("\n🚀 Step 2/3: 增强 train 集...")
    process_train_set()

    print("\n📋 Step 3/3: 复制 val 集（无增强）...")
    copy_val_set()

    print("\n" + "=" * 60)
    print("✨ 全部完成！新数据集位于:")
    print(f"   {OUTPUT_BASE}")
    print()
    print("下一步：更新 YAML 中的 path 字段为以上路径，即可开始训练。")
    print("=" * 60)