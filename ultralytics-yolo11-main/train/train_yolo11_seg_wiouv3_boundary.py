"""
 train_yolo11_seg_wiouv3_boundary.py — YOLO11s-seg + WIoU v3 + Boundary Loss

 ▸ 联合改进：
   1. WIoU v3: 平滑 box loss 震荡（use_wiseiou=True）
   2. Boundary Loss: 锐化 mask 边缘（Sobel 边缘提取 + Dice loss）
      loss_seg = loss_bce + 0.5 * loss_boundary

 ▸ 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_boundary.py
"""
import sys
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

# Suppress all warnings BEFORE any heavy imports
import warnings
warnings.filterwarnings('ignore')

# Load ultralytics first (triggers full import chain once)
from ultralytics import YOLO

# Now apply Boundary Loss monkey-patch (ultralytics modules already loaded)
from custom_modules import apply_boundary_patch
apply_boundary_patch(lambda_boundary=0.1)

if __name__ == '__main__':
    model = YOLO('yolo11s-seg.pt')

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

        name='bolt_yolo11s_seg_wiouv3_boundary_lambda0.1_aug_640',

        # ============= WIoU v3 + Boundary Loss ==============
        use_wiseiou=True,
        use_boundary_loss=True,
        lambda_boundary=0.1,
        # ====================================================

        # ============= 控制变量：关闭在线增强 ===============
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        verbose=False,
        # ====================================================
    )
