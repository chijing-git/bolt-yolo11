"""
 merge_0522.py — 合并 dataset_clean (0516, 647张) + data/0521 (0521, 252张)

 ▸ 数据来源:
    - 0516: data/boundingbox/data_images_orin/processed_output_0516/dataset_clean/ (647张)
    - 0521: data/0521/ (252张, 已用 convert_0521_to_seg.py 生成 labels/)

 ▸ 输出: dataset_clean_merged_temp/ (临时合并目录，约850张)
    - images/  所有 png 图片
    - labels/  所有 YOLO seg txt 标签

 ▸ 输出后将执行 dedup_0522.py 去重

 ▸ 日期: 2026-05-22
"""

import os
import shutil
import glob

SOURCE_A_IMG = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean\images"
SOURCE_A_LBL = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean\labels"

SOURCE_B_IMG = r"E:\Bolt_Assembly_MLOps\data\0521"
SOURCE_B_LBL = r"E:\Bolt_Assembly_MLOps\data\0521\labels"

OUTPUT_BASE = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean_merged_temp"
OUTPUT_IMG = os.path.join(OUTPUT_BASE, "images")
OUTPUT_LBL = os.path.join(OUTPUT_BASE, "labels")

os.makedirs(OUTPUT_IMG, exist_ok=True)
os.makedirs(OUTPUT_LBL, exist_ok=True)

count_a = 0
count_b = 0
conflict_count = 0

# 复制 0516 数据 (dataset_clean)
print("[1/2] 复制 0516 数据 (dataset_clean)...")
for img_file in os.listdir(SOURCE_A_IMG):
    if img_file.lower().endswith(('.jpg', '.png', '.bmp', '.jpeg')):
        base = os.path.splitext(img_file)[0]
        # 复制图片
        shutil.copy2(os.path.join(SOURCE_A_IMG, img_file),
                     os.path.join(OUTPUT_IMG, img_file))
        # 复制标签
        for ext in ['.txt', '.json']:
            lbl_path = os.path.join(SOURCE_A_LBL, base + ext)
            if os.path.exists(lbl_path):
                shutil.copy2(lbl_path, os.path.join(OUTPUT_LBL, base + ext))
                count_a += 1
                break

# 复制 0521 数据 (新数据)
print("[2/2] 复制 0521 数据 (新采集)...")
for img_file in os.listdir(SOURCE_B_IMG):
    if img_file.lower().endswith(('.jpg', '.png', '.bmp', '.jpeg')):
        base = os.path.splitext(img_file)[0]
        dst_img = os.path.join(OUTPUT_IMG, img_file)
        dst_lbl = os.path.join(OUTPUT_LBL, base + ".txt")
        src_lbl = os.path.join(SOURCE_B_LBL, base + ".txt")

        # 检查是否有标签
        if not os.path.exists(src_lbl):
            print(f"  ⚠️ 跳过（无标签）: {img_file}")
            continue

        # 检查命名冲突
        if os.path.exists(dst_img):
            print(f"  ⚠️ 命名冲突，以 0521 覆盖: {img_file}")
            conflict_count += 1

        shutil.copy2(os.path.join(SOURCE_B_IMG, img_file), dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        count_b += 1

print()
print("=" * 50)
print("✅ 合并完成！")
print(f"  0516 数据: {count_a} 对 (图片+标签)")
print(f"  0521 数据: {count_b} 对 (图片+标签)")
print(f"  命名冲突（0521 覆盖）: {conflict_count}")
print(f"  合并总计: {count_a + count_b} 对")
print(f"  临时输出: {OUTPUT_BASE}")
print()
print("下一步: python dedup_0522.py")