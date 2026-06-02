"""
 train_yolo11_seg_wiouv3_dcnv3_P3.py — YOLO11s-seg + WIoU v3 + DCNv3 at P3 (Pure PyTorch)

   Model C-P3: 与 Model C (yolo11s-seg-C3k2-DCNV3-pytorch) 的区别 —
   DCNv3 仅放在 backbone P3 (高分辨率 1/8)，P4/P5 使用标准 C3k2。

   假设：DCNv3 在 P3 高分辨率层进行可变形采样，保留更丰富的边界细节，
   有助于 mask 分割，而 P4/P5 的低分辨率形变采样会丢失细节。

   ▸ DCNv3 at P3 only (not P4/P5)
   ▸ 纯 PyTorch 实现，无需 CUDA 编译
   ▸ 注入式模块：通过 monkey-patch 将 C3k2_DCNv3_pytorch 注入 tasks 命名空间

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_dcnv3_P3.py
"""
import sys, os, warnings, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')

# Inject pure-PyTorch DCNv3 blocks into ultralytics namespace before building model
from custom_modules.dcnv3_pytorch_blocks import C3k2_DCNv3_pytorch
import ultralytics.nn.tasks as tasks
tasks.C3k2_DCNv3_pytorch = C3k2_DCNv3_pytorch
tasks.C3K2_CLASS = tasks.C3K2_CLASS + (C3k2_DCNv3_pytorch,)  # ensure proper arg parsing

from ultralytics import YOLO

if __name__ == '__main__':
    yaml_path = r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel\yolo11s-seg-C3k2-DCNV3-pytorch-P3.yaml'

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

        name='bolt_yolo11s_seg_wiouv3_dcnv3_pytorch_P3_aug_640',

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
