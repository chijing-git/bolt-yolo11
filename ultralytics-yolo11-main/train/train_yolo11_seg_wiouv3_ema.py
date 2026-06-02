"""
 train_yolo11_seg_wiouv3_ema.py — YOLO11s-seg + WIoU v3 + EMA

   Model D: 在抗噪基座(WIoU v3)上，用 C3k2_EMA 替换 backbone P3/P4 的 C3k2 模块。
   EMA (Efficient Multi-scale Attention) 通过 group-norm + 跨空间(H×W)注意力
   重加权特征图，增强微小螺栓的细节响应。

   ▸ P3 (高分辨率 1/8) + P4 (中分辨率 1/16) 替换为 C3k2_EMA
   ▸ P5 保持标准 C3k2（深层语义特征不需要额外注意力扰动）
   ▸ 纯 PyTorch 模块，无需 CUDA 编译

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_ema.py
"""
import sys, os, warnings, traceback
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    yaml_path = r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel\yolo11s-seg-C3k2-EMA.yaml'

    model = YOLO(yaml_path).load('yolo11s-seg.pt')

    model.train(
        data=r'F:\bolt_detection_project\bolt_training_pack\yaml_configs\dataset_seg_path_aug.yaml',
        task='segment',
        cache=False,

        imgsz=640,

        epochs=150,
        patience=30,

        batch=8,
        workers=0,
        optimizer='AdamW',
        project=r'F:\bolt_detection_project\bolt_training_pack\runs\train',

        name='bolt_yolo11s_seg_wiouv3_ema_aug_640',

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
