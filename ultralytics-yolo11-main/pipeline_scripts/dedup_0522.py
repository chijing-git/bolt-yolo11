"""
 dedup_0522.py — ResNet50 余弦相似度去重 (threshold=0.98)

 ▸ 数据来源: dataset_clean_merged_temp/ (849对 合并数据)
 ▸ 方法: ResNet50 提取 2048 维深度特征 → 余弦相似度矩阵 → ≥0.98 去重
 ▸ 输出:
    - dataset_dedup_0522/dataset_clean/  干净数据（用于后续训练）
    - dataset_dedup_0522/duplicates/      被移除的重复数据（备份）
 
 ▸ 阈值选择: 0.98（只杀视频连续帧中几乎一样的图，保留不同角度拍的同一螺栓）
 
 ▸ 日期: 2026-05-22
 ▸ 流水线位置: Step 3/7 (merge → dedup → count → split → aug → train)
"""

import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import shutil

# ================= 配置区域 =================
INPUT_IMG_DIR = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean_merged_temp\images"
INPUT_LBL_DIR = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean_merged_temp\labels"
OUTPUT_BASE  = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_dedup_0522"

THRESHOLD = 0.98  # 余弦相似度阈值，≥此值视为重复
# ============================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] 使用设备: {device}")

# 加载 ResNet50 特征提取器
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(device)
feature_extractor.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 输出目录
clean_img_dir = os.path.join(OUTPUT_BASE, "dataset_clean", "images")
clean_lbl_dir = os.path.join(OUTPUT_BASE, "dataset_clean", "labels")
dup_img_dir   = os.path.join(OUTPUT_BASE, "duplicates", "images")
dup_lbl_dir   = os.path.join(OUTPUT_BASE, "duplicates", "labels")

for d in [clean_img_dir, clean_lbl_dir, dup_img_dir, dup_lbl_dir]:
    os.makedirs(d, exist_ok=True)

# 1. 扫描图片
image_paths = [os.path.join(INPUT_IMG_DIR, f) for f in os.listdir(INPUT_IMG_DIR)
               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
print(f"[Info] 待检测图片: {len(image_paths)} 张")

# 2. 提取 ResNet50 特征
features = []
valid_paths = []
print("[Process] 提取深度特征...")
with torch.no_grad():
    for img_path in tqdm(image_paths):
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = preprocess(img).unsqueeze(0).to(device)
            feat = feature_extractor(img_tensor).cpu().numpy().flatten()
            features.append(feat)
            valid_paths.append(img_path)
        except Exception as e:
            print(f"\n[Error] 无法读取 {img_path}: {e}")

features = np.array(features)
num_images = len(features)
print(f"成功提取 {num_images} 张图片的特征")

# 3. 计算余弦相似度矩阵，找出 ≥0.98 的配对
print("[Process] 计算相似度矩阵...")
sim_matrix = cosine_similarity(features)

similar_pairs = []
for i in range(num_images):
    for j in range(i + 1, num_images):
        if sim_matrix[i, j] >= THRESHOLD:
            similar_pairs.append({
                "img1": valid_paths[i],
                "img2": valid_paths[j],
                "sim": sim_matrix[i, j]
            })

similar_pairs.sort(key=lambda x: x['sim'], reverse=True)

print(f"\n=== 查重报告 ===")
if similar_pairs:
    print(f"发现 {len(similar_pairs)} 对高度相似图片（threshold={THRESHOLD}）")
    for i, pair in enumerate(similar_pairs[:10]):
        n1 = os.path.basename(pair['img1'])
        n2 = os.path.basename(pair['img2'])
        print(f"  #{i+1}: {n1}  ↔  {n2}  (sim={pair['sim']:.4f})")
    if len(similar_pairs) > 10:
        print(f"  ... 共 {len(similar_pairs)} 对")
else:
    print("未发现高度相似图像，无需去重。")

# 4. 分流：保留先出现的，移除后出现的
deleted_set = set()
for pair in similar_pairs:
    img1, img2 = pair['img1'], pair['img2']
    if img1 not in deleted_set and img2 not in deleted_set:
        deleted_set.add(img2)  # 移除后出现的

# 5. 复制文件
print("\n[Process] 图文同步分流...")
clean_count = 0
dup_count = 0
missing_lbl = 0

for img_path in tqdm(valid_paths, desc="分流进度"):
    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]

    if img_path in deleted_set:
        tgt_img = dup_img_dir
        tgt_lbl = dup_lbl_dir
        dup_count += 1
    else:
        tgt_img = clean_img_dir
        tgt_lbl = clean_lbl_dir
        clean_count += 1

    # 复制图片
    shutil.copy2(img_path, os.path.join(tgt_img, filename))

    # 复制标签（支持 .txt 和 .json）
    for ext in ['.txt', '.json']:
        lbl_src = os.path.join(INPUT_LBL_DIR, base_name + ext)
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, os.path.join(tgt_lbl, base_name + ext))
            break
    else:
        missing_lbl += 1

print()
print("=" * 50)
print("✅ 去重完成！")
print(f"  📊 干净数据: {clean_count} 对  →  {clean_img_dir}")
print(f"  🗑️  重复数据: {dup_count} 对    →  {dup_img_dir}")
print(f"  ⚠️  缺少标签: {missing_lbl} 张")
print(f"  阈值: {THRESHOLD}")
print()
print("下一步: python count_classes.py (对 dataset_dedup_0522/dataset_clean)")