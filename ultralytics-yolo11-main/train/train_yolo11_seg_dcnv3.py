"""
 train_yolo11_seg_dcnv3.py — YOLO11s-seg + DynamicConv 螺栓实例分割训练脚本

 ▸ 与基线的区别：
   将 backbone 中 P4/P5 层的 C3k2 替换为 C3k2_DynamicConv（可变形卷积 v3），
   增强模型对不同视角下螺栓几何形变的适应能力。
   其余架构、参数与基线完全一致，确保性能差异 100% 来自 DynamicConv 模块。

 ▸ 硬件适配：RTX 5070 12GB → batch=24

 ▸ 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_dcnv3.py
"""
import sys
import os
# 优先使用本地修改版 ultralytics（包含 C3k2_DynamicConv 等自定义模块）
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 使用 DynamicConv 改进架构，并加载 yolo11s-seg COCO 预训练权重
    # 匹配的层（Conv/BN/SPPF 等）直接迁移，C3k2_DynamicConv 新层随机初始化
    model = YOLO(
        r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel\yolo11-seg-C3k2-DynamicConv.yaml'
    ).load('yolo11s-seg.pt')

    model.train(
        data=r'F:\bolt_detection_project\bolt_training_pack\yaml_configs\dataset_seg_path_aug.yaml',
        task='segment',
        cache=False,

        imgsz=640,

        epochs=150,
        patience=10,

        batch=24,
        workers=8,
        optimizer='AdamW',
        project='runs/train',

        name='bolt_yolo11s_seg_dynamicconv_aug_640',

        # ================= 控制变量：关闭在线增强 =================
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        verbose=False,
        # ==============================================================
    )
