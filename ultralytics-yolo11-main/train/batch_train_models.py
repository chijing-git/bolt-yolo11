"""
 batch_train_models.py — YOLO11s-seg 批量训练脚本
 依次训练 3 个改进架构：PConv, iRMB, AKConv
 （DynamicConv 已在单独训练中）

 执行方式：
   cd F:\bolt_detection_project\bolt_training_pack
   python scripts/batch_train_models.py
"""
import sys
import os
import gc
import traceback

import torch

# 优先使用本地修改版 ultralytics（包含自定义模块）
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# ===================== 训练配置 =====================
DATA_YAML = r'F:\bolt_detection_project\bolt_training_pack\yaml_configs\dataset_seg_path_aug.yaml'
PRETRAINED = 'yolo11s-seg.pt'
YAML_DIR = r'F:\bolt_detection_project\bolt_training_pack\cfg_models_11_seg_novel'

MODELS = [
    {
        'yaml': 'yolo11-seg-C3k2-PConv.yaml',
        'name': 'bolt_yolo11s_seg_pconv_aug_640',
    },
    {
        'yaml': 'yolo11-seg-C3k2-iRMB.yaml',
        'name': 'bolt_yolo11s_seg_irmb_aug_640',
    },
    {
        'yaml': 'yolo11-seg-C3k2-AKConv.yaml',
        'name': 'bolt_yolo11s_seg_akconv_aug_640',
    },
]

# ===================== 通用训练参数 =====================
TRAIN_KWARGS = dict(
    data=DATA_YAML,
    task='segment',
    cache='ram',       # 将数据缓存至内存，消除每 epoch 磁盘 I/O 瓶颈
    imgsz=640,
    epochs=150,
    patience=20,       # 放宽早停阈值，给不稳定自定义架构前几 epoch 震荡的容错时间
    batch=16,          # RTX 5070 12GB: AMP 开下 ~6.5GB，安全余量充足
    workers=4,         # 降低 dataloader 预取显存压力
    optimizer='AdamW',
    project='runs/train',
    # 控制变量：关闭在线增强（作为 baseline 对比组）
    degrees=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    fliplr=0.0,
    flipud=0.0,
    mosaic=0.0,
    verbose=False,
    amp=True,          # 恢复 AMP 混合精度，显存直降 ~50%（RTX 5070 12GB 必须在安全线内）
)

# ===================== 主流程 =====================
if __name__ == '__main__':
    total = len(MODELS)
    for i, cfg in enumerate(MODELS, 1):
        yaml_path = os.path.join(YAML_DIR, cfg['yaml'])
        name = cfg['name']
        print(f"\n{'='*60}")
        print(f"[{i}/{total}] 开始训练: {name}")
        print(f"模型 YAML: {yaml_path}")
        print(f"{'='*60}\n")

        model = None
        try:
            model = YOLO(yaml_path).load(PRETRAINED)
            model.train(name=name, **TRAIN_KWARGS)
            print(f"\n[{i}/{total}] {name} 训练完成！\n")
        except torch.cuda.OutOfMemoryError as e:
            print(f"\n[{i}/{total}] {name} OOM (显存不足): {e}")
            traceback.print_exc()
            # 显存耗尽后强制清理，避免级联崩溃后续模型
        except Exception as e:
            print(f"\n[{i}/{total}] {name} 训练失败: {e}")
            traceback.print_exc()
        finally:
            # 显存清理三件套：每个模型训练后释放所有 CUDA 缓存
            if model is not None:
                del model
            torch.cuda.empty_cache()
            gc.collect()

    print(f"\n{'='*60}")
    print("所有模型训练结束！")
    print(f"{'='*60}")
