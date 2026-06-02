"""
 train_yolo11_seg_wiouv3_dcnv4.py — YOLO11s-seg + WIoU v3 + DCNv4

   Model C: 在抗噪基座(WIoU v3)上，用 DCNv4 替换 backbone P4/P5 的 C3k2 模块，
   增强对几何形变（螺栓不同角度/姿态）的建模能力。

   ▸ YOLO(yaml).load(pretrained) → 匹配层加载预训练权重，DCNv4 层随机初始化
   ▸ amp=False — 自定义 DCNv4 模块在 AMP 下可能数值不稳定

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_dcnv4.py
"""
import sys, os, warnings, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    yaml_path = r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel\yolo11-seg-C3k2-DCNV4.yaml'

    model = YOLO(yaml_path).load('yolo11s-seg.pt')

    model.train(
        data=r'F:\bolt_detection_project\bolt_training_pack\yaml_configs\dataset_seg_path_aug.yaml',
        task='segment',
        cache=False,

        imgsz=640,

        epochs=150,
        patience=30,

        batch=24,
        workers=8,
        optimizer='AdamW',
        project=r'F:\bolt_detection_project\bolt_training_pack\runs\train',

        name='bolt_yolo11s_seg_wiouv3_dcnv4_aug_640',

        # ============= WIoU v3 ==============
        use_wiseiou=True,
        # ====================================

        # ============= 控制变量：关闭在线增强 ===============
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        amp=False,
        verbose=False,
        # ===================================================
    )
