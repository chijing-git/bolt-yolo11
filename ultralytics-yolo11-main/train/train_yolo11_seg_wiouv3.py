"""
 train_yolo11_seg_wiouv3.py — YOLO11s-seg + WIoU v3 螺栓实例分割训练脚本

 ▸ 与基线的区别：
   将边界框回归损失从 CIoU 替换为 WIoU v3（Wise-IoU，非单调聚焦机制），
   通过动态梯度增益平滑高质量波动数据下的 Loss 震荡。
   其余架构、参数与基线完全一致，确保性能差异 100% 来自 WIoU v3 损失函数。

 ▸ WIoU v3 核心机制：
   - 非单调 FM（monotonous=False）：beta / (delta * alpha^(beta-delta))
   - 高 IoU 样本（低 beta）→ 小梯度增益，避免过拟合
   - 低 IoU 样本（高 beta）→ 大梯度增益，加速收敛
   - iou_mean 动量追踪（momentum=1e-2）作为动态归一化基准

 ▸ 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3.py
"""
import sys
import os
# 修复 CUDA 内存碎片化问题
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 优先使用本地修改版 ultralytics（包含 WIoU v3 可配置开关）
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 使用官方 yolo11s-seg 架构 + COCO 预训练权重
    # WIoU v3 通过 use_wiseiou=True 启用，不影响其他训练脚本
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

        name='bolt_yolo11s_seg_wiouv3_aug_640',

        # ================= WIoU v3 损失函数开关 =================
        use_wiseiou=True,  # True: WIoU v3 / False: 默认 CIoU
        # =======================================================

        # ================= 控制变量：关闭在线增强 =================
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        verbose=False,
        # =========================================================
    )
