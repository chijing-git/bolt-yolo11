"""
 train_yolo11_seg_wiouv3_pki.py — YOLO11s-seg + WIoU v3 + PKI (Poly Kernel Inception)

   Model I: 在抗噪基座(WIoU v3)上，用 C3k2_PKIModule 替换 backbone 所有 C3k2。
   PKI 并行使用 3×3、5×5、7×7、9×9、11×11 深度可分离卷积 + Context Anchor
   Attention (CAA)，让模型自适应选择最优感受野，完美适配非正投影下的螺栓形变轮廓。

   ▸ 替换位置：Backbone 全部 4 个 C3k2 → C3k2_PKIModule
   ▸ 纯标准卷积组成（无 CUDA 编译依赖），效果逼近 DCN
   ▸ CAA 通过条带池化 + 十字卷积生成上下文锚注意力

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_pki.py
"""
import sys, os, warnings, traceback
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    yaml_path = r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel\yolo11s-seg-PKI.yaml'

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

        name='bolt_yolo11s_seg_wiouv3_pki_aug_640',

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
