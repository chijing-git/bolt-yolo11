import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import shutil

class DatasetDeduplicator:
    def __init__(self, image_dir, label_dir, output_base_dir, threshold=0.98):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.output_base_dir = output_base_dir
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Info] 正在使用设备: {self.device}")
        
        # [核心修复] 预先加载所有标签文件，建立强大的映射字典，彻底解决匹配失败问题
        self.label_map = self._build_label_map()
        
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(self.device)
        self.feature_extractor.eval()

        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _build_label_map(self):
        """扫描标签文件夹，建立 文件名(小写) -> 真实绝对路径 的映射字典"""
        label_map = {}
        if not os.path.exists(self.label_dir):
            print(f"[Error] 严重错误：找不到标签文件夹 {self.label_dir}")
            return label_map
            
        print("[Process] 正在预扫描标签文件夹，建立精准映射...")
        valid_exts = ['.txt', '.json', '.xml']
        for f in os.listdir(self.label_dir):
            name, ext = os.path.splitext(f)
            # 支持常见标签格式，且不区分扩展名大小写
            if ext.lower() in valid_exts:
                # 用小写名字作为 key，保证图片和标签匹配时无视大小写差异
                label_map[name.lower()] = os.path.join(self.label_dir, f)
        
        print(f"✅ 成功映射了 {len(label_map)} 个标签文件。")
        return label_map

    def extract_features(self):
        image_paths = [os.path.join(self.image_dir, f) for f in os.listdir(self.image_dir) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        if not image_paths:
            print(f"[Warning] 在 {self.image_dir} 中未找到图像文件，请检查路径。")
            return [], []

        features = []
        valid_paths = []

        print("[Process] 正在提取图像深度特征...")
        with torch.no_grad():
            for img_path in tqdm(image_paths):
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
                    feature = self.feature_extractor(img_tensor).cpu().numpy().flatten()
                    features.append(feature)
                    valid_paths.append(img_path)
                except Exception as e:
                    print(f"\n[Error] 无法读取图像 {img_path}: {e}")

        return np.array(features), valid_paths

    def find_similar_pairs(self, features, image_paths):
        num_images = len(features)
        if num_images < 2:
            return []

        print(f"[Process] 正在计算 {num_images} 张图像的特征相似度矩阵...")
        sim_matrix = cosine_similarity(features)
        
        similar_pairs = []
        for i in range(num_images):
            for j in range(i + 1, num_images):
                if sim_matrix[i, j] >= self.threshold:
                    similar_pairs.append({
                        "image1": image_paths[i],
                        "image2": image_paths[j],
                        "similarity": sim_matrix[i, j]
                    })
        
        similar_pairs.sort(key=lambda x: x['similarity'], reverse=True)
        return similar_pairs

    def process_duplicates_safely(self, similar_pairs, all_image_paths):
        deleted_set = set()
        for pair in similar_pairs:
            img1 = pair['image1']
            img2 = pair['image2']
            if img1 not in deleted_set and img2 not in deleted_set:
                deleted_set.add(img2)

        # 创建目录
        clean_img_dir = os.path.join(self.output_base_dir, "dataset_clean", "images")
        clean_label_dir = os.path.join(self.output_base_dir, "dataset_clean", "labels")
        dup_img_dir = os.path.join(self.output_base_dir, "dataset_duplicates", "images")
        dup_label_dir = os.path.join(self.output_base_dir, "dataset_duplicates", "labels")

        for d in [clean_img_dir, clean_label_dir, dup_img_dir, dup_label_dir]:
            os.makedirs(d, exist_ok=True)

        print(f"\n[Process] 正在执行图文同步分流...")

        clean_count = 0
        dup_count = 0
        missing_label_count = 0 # 记录没有对应标签的图片数量

        for img_path in tqdm(all_image_paths, desc="分流进度"):
            filename_img = os.path.basename(img_path)
            base_name = os.path.splitext(filename_img)[0]
            base_name_lower = base_name.lower() # 转小写，去映射字典里查
            
            # 判断目标文件夹
            if img_path in deleted_set:
                target_img_dir = dup_img_dir
                target_label_dir = dup_label_dir
                dup_count += 1
            else:
                target_img_dir = clean_img_dir
                target_label_dir = clean_label_dir
                clean_count += 1

            # 1. 复制图片
            shutil.copy2(img_path, os.path.join(target_img_dir, filename_img))
            
            # 2. 复制标签 (利用预先建立的强大字典精准匹配)
            if base_name_lower in self.label_map:
                assoc_file_path = self.label_map[base_name_lower]
                # 获取原始标签的文件名（保留原有的后缀名）
                label_filename = os.path.basename(assoc_file_path) 
                shutil.copy2(assoc_file_path, os.path.join(target_label_dir, label_filename))
            else:
                missing_label_count += 1

        print(f"\n[Done] 分流完成！原文件夹完全未被修改。")
        print(f"📊 干净数据 (用于训练): {clean_count} 组")
        print(f"🗑️ 重复数据 (已被隔离): {dup_count} 组")
        if missing_label_count > 0:
            print(f"⚠️ 注意: 有 {missing_label_count} 张图片在标签文件夹中未找到对应的标签文件。(如果是纯背景无标注的负样本图，属于正常现象)")


    def run(self):
        features, image_paths = self.extract_features()
        if len(features) == 0:
            return
            
        similar_pairs = self.find_similar_pairs(features, image_paths)
        
        print("\n=== 查重分析报告 ===")
        if not similar_pairs:
            print(f"在阈值 {self.threshold} 下，未发现高度相似的图像数据。")
            self.process_duplicates_safely([], image_paths)
        else:
            print(f"警告：发现 {len(similar_pairs)} 对高度相似的图像！")
            self.process_duplicates_safely(similar_pairs, image_paths)

if __name__ == "__main__":
    # 原数据路径
    IMAGE_DIRECTORY = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\images" 
    LABEL_DIRECTORY = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\labels" 
    
    # 统一输出路径
    OUTPUT_DIRECTORY = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516"
    
    deduplicator = DatasetDeduplicator(
        image_dir=IMAGE_DIRECTORY, 
        label_dir=LABEL_DIRECTORY, 
        output_base_dir=OUTPUT_DIRECTORY, 
        threshold=0.98
    )
    deduplicator.run()