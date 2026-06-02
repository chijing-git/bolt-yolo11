"""
 train_yolo11_seg_wiouv3_dwt.py — YOLO11s-seg + WIoU v3 + WaveletPool (DWT)

   Model H: 在抗噪基座(WIoU v3)上，在 backbone 浅层 P2/P3 用 Haar 离散小波变换
   (WaveletPool) 替换 stride-2 Conv。DWT 拆分 1 低频 + 3 高频子带，无损保留
   细节最丰富的浅层边缘信息。深层 P4/P5 保持标准 Conv 避免通道爆炸。

   ▸ 替换位置：Backbone P2 (1/4) + P3 (1/8) → WaveletPool
   ▸ P4/P5 + Head 保持标准 Conv(s=2)
   ▸ 纯数学操作（F.conv2d with Haar filters），零编译、零额外参数

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_dwt.py
"""
import sys, os, warnings, traceback

# NOTE: WaveletPool on RTX 5070 + PyTorch 2.12 nightly fails due to
# groups=C,stride=2 conv CUDA bug. Use --amp or stable PyTorch.
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    yaml_path = r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel\yolo11s-seg-WaveletPool.yaml'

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

        name='bolt_yolo11s_seg_wiouv3_dwt_aug_640',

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
        amp=True,
        verbose=False,
        # ===================================================
    )
