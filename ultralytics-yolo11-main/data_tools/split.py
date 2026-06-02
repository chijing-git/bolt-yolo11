#将数据集按照一定比例划分为训练集、验证集和测试集，并重新组织目录结构。

import os
import random
import shutil


# 数据集路径
dataset_path = r"E:\yolo_picture\boundingbox_0416\augmentation"

# 原始图片与标签目录（还没分train/val/test）
images_dir = os.path.join(dataset_path, "images")
labels_dir = os.path.join(dataset_path, "labels")

# 新的目录结构
train_images_dir = os.path.join(dataset_path, "images", "train")
val_images_dir = os.path.join(dataset_path, "images", "val")
test_images_dir = os.path.join(dataset_path, "images", "test")

train_labels_dir = os.path.join(dataset_path, "labels", "train")
val_labels_dir = os.path.join(dataset_path, "labels", "val")
test_labels_dir = os.path.join(dataset_path, "labels", "test")

# 创建目录
# for d in [train_images_dir, val_images_dir, 
#           train_labels_dir, val_labels_dir]:
#     os.makedirs(d, exist_ok=True)
for d in [train_images_dir, val_images_dir, test_images_dir,
          train_labels_dir, val_labels_dir, test_labels_dir]:
    os.makedirs(d, exist_ok=True)

# 获取所有图片文件
image_files = [f for f in os.listdir(images_dir) if f.endswith((".jpg", ".png", ".bmp", ".jpeg"))]

# 打乱顺序
random.shuffle(image_files)

# 划分数量
total = len(image_files)
# train_size = int(total * 0.8)
# val_size = int(total * 0.2)
train_size = int(total * 0.75)
val_size = int(total * 0.15)
test_size = total - train_size - val_size

train_images = image_files[:train_size]
val_images = image_files[train_size:train_size+val_size]
test_images = image_files[train_size+val_size:]

# 移动文件
def move_files(file_list, images_dest, labels_dest):
    for img_file in file_list:
        label_file = img_file.rsplit(".", 1)[0] + ".txt"
        shutil.move(os.path.join(images_dir, img_file), os.path.join(images_dest, img_file))
        if os.path.exists(os.path.join(labels_dir, label_file)):
            shutil.move(os.path.join(labels_dir, label_file), os.path.join(labels_dest, label_file))

move_files(train_images, train_images_dir, train_labels_dir)
move_files(val_images, val_images_dir, val_labels_dir)
move_files(test_images, test_images_dir, test_labels_dir)
# print(f"✅ 已分配图片：训练集 {len(train_images)} 张，验证集 {len(val_images)} 张")
print(f"✅ 已分配图片：训练集 {len(train_images)} 张，验证集 {len(val_images)} 张，测试集 {len(test_images)} 张。")