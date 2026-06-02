"""
 train_yolo11_seg_wiouv3_edge.py — YOLO11s-seg + WIoU v3 + CoordEdgeRefine

   Model J: 在抗噪基座(WIoU v3)上，通过 forward hook 在 Segment head 的
   mask prototype 输出端注入 CoordEdgeRefine 模块。

   CoordEdgeRefine 基于隐式神经表示 (INR / Implicit Neural Representation)：
     - 边缘检测 conv 定位 mask 过渡带像素
     - 归一化 (x, y) 坐标编码提供亚像素位置信息
     - 小型 MLP 对边缘像素进行坐标条件化特征修正
     - Edge-gated blending：仅细化边缘，保留平坦区域

   论文叙事：
   "为满足 6D 姿态对齐对掩码锐度的极高要求，本文在分割头末端引入基于坐标的
    隐式神经表示，对螺栓边缘的模糊带进行了亚像素级的动态重采样与渲染。"

   注意：
     - 使用标准 yolo11s-seg 架构（无需修改 YAML）
     - CoordEdgeRefine 通过 register_forward_hook 注入
     - 模块极小（~50K 参数），几乎不影响训练速度

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/train_yolo11_seg_wiouv3_edge.py
"""
import sys, os, warnings, traceback
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')
from ultralytics import YOLO
from custom_modules.coord_edge_refine import apply_edge_refine_hook

if __name__ == '__main__':
    yaml_path = r'F:\bolt_detection_project\bolt_training_pack\ultralytics\cfg\models\11\yolo11-seg.yaml'

    model = YOLO(yaml_path).load('yolo11s-seg.pt')

    # Inject CoordEdgeRefine via forward hook on Segment head
    edge_refiner, hook_handle = apply_edge_refine_hook(model, proto_channels=32, hidden_dim=48)
    print(f"CoordEdgeRefine injected: {sum(p.numel() for p in edge_refiner.parameters())} params")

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

        name='bolt_yolo11s_seg_wiouv3_edge_aug_640',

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
