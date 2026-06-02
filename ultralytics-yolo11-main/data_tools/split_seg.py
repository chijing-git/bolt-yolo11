"""
 split_seg.py — 将分割数据集随机划分为 train/val（YOLO 目录结构）

 ▸ 功能概述：
   从原始 images/ + labels/ 目录中，按指定比例随机划分为训练集和验证集，
   输出标准 YOLO 目录结构：
     output/
       ├── images/train/    训练图片
       ├── images/val/      验证图片
       ├── labels/train/    训练标签
       └── labels/val/      验证标签

 ▸ 输入：E:\...\dataset_clean\images\  +  E:\...\dataset_clean\labels\
 ▸ 输出：E:\...\dataset_clean_seg_split\  (全新目录，不影响原始数据)

 ▸ 四类螺栓类别映射：
   0: hex_bolt      六角螺栓
   1: socket_bolt    内六角螺栓
   2: flange_bolt    法兰面螺栓
   3: crosshead_bolt 十字槽螺栓

 ▸ 配置说明：
   train_ratio = 0.8  → 80% 训练，20% 验证
   如需调整比例，修改下方 train_ratio 变量即可

 ▸ 执行方式：
   python split_seg.py

 ▸ 运行顺序（整体数据流水线）：
   ① convert_json_to_seg_txt.py  → JSON → YOLO seg txt
   ② count_classes.py            → 统计各类别实例数
   ③ split_seg.py                → 划分 train/val（本脚本）
   ④ images_albumentations_seg.py → 离线增强（仅 train）
   ⑤ train_yolo11n_seg.py        → 模型训练

 ▸ 依赖：Python 3.8+，标准库 os/random/shutil
"""
import os
import random
import shutil

# ================= 配置区域 =================
# 1. 原始数据集路径 (必须包含原始的 images 和 labels 文件夹)
source_dataset_path = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_dedup_0522\dataset_clean"

# 2. 自定义输出的"新数据集"总文件夹路径和名称
output_dataset_path = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_dedup_0522_seg_split"

# 3. 划分比例（train_ratio 为训练集占比，余下为验证集）
train_ratio = 0.8
# ===========================================

# 锁定原始目录（只读不写，绝对安全）
images_dir = os.path.join(source_dataset_path, "images")
labels_dir = os.path.join(source_dataset_path, "labels")  # 分割标签目录

# 在全新的输出路径下，构建标准 YOLO 目录结构
train_images_dir = os.path.join(output_dataset_path, "images", "train")
val_images_dir = os.path.join(output_dataset_path, "images", "val")
train_labels_dir = os.path.join(output_dataset_path, "labels", "train")
val_labels_dir = os.path.join(output_dataset_path, "labels", "val")

print(f"正在目标位置创建全新的数据集结构: {output_dataset_path} ...")
for d in [train_images_dir, val_images_dir, train_labels_dir, val_labels_dir]:
    os.makedirs(d, exist_ok=True)

# 专家级检查：确认原始路径是否合法
if not os.path.exists(images_dir):
    print(f"❌ 错误：找不到原始图片目录 {images_dir}，请检查 source_dataset_path")
    exit()
if not os.path.exists(labels_dir):
    print(f"❌ 错误：找不到原始分割标签目录 {labels_dir}，请检查 source_dataset_path")
    exit()

image_files = [f for f in os.listdir(images_dir)
               if os.path.isfile(os.path.join(images_dir, f))
               and f.lower().endswith((".jpg", ".png", ".bmp", ".jpeg"))]

if not image_files:
    print("❌ 错误：在原始 images 目录下没有找到图片文件！")
    exit()

# 打乱顺序，确保数据分布均匀
random.shuffle(image_files)

total = len(image_files)
train_size = int(total * train_ratio)
val_size = total - train_size

train_images = image_files[:train_size]
val_images = image_files[train_size:]

def process_files(file_list, images_dest, labels_dest):
    for img_file in file_list:
        # 1. 复制图片到全新目录
        src_img = os.path.join(images_dir, img_file)
        dst_img = os.path.join(images_dest, img_file)
        shutil.copy(src_img, dst_img)

        # 2. 复制分割标签（.txt）到全新目录
        base_name = img_file.rsplit(".", 1)[0]
        label_file = base_name + ".txt"
        src_label = os.path.join(labels_dir, label_file)
        dst_label = os.path.join(labels_dest, label_file)

        if os.path.exists(src_label):
            shutil.copy(src_label, dst_label)

print("正在处理并导出训练集文件...")
process_files(train_images, train_images_dir, train_labels_dir)

print("正在处理并导出验证集文件...")
process_files(val_images, val_images_dir, val_labels_dir)

print("-" * 30)
print(f"✅ 处理完成！已成功剥离并生成全新的独立数据集。")
print(f"📁 你的原始数据原封不动，新数据集位于: {output_dataset_path}")
print(f"📊 总数: {total}")
print(f"🚆 训练集 (train): {len(train_images)} 张")
print(f"🔍 验证集 (val)  : {len(val_images)} 张")