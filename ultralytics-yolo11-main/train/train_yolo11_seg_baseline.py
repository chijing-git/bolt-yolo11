"""
 train_yolo11_seg_baseline.py — YOLO11s-seg CIoU 基线训练脚本

 ▸ 用途：作为 WIoU v3 改进的对比基线，使用默认 CIoU 损失函数。
   除损失函数外，所有参数与 WIoU v3 脚本完全一致。

 ▸ 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_baseline.py
"""
import sys
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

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

        name='bolt_yolo11s_seg_baseline_aug_640',

        # ================ 控制变量：关闭在线增强 ================
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        verbose=False,
        # ======================================================
    )
