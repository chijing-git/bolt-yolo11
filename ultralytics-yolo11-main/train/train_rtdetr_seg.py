"""
 train_rtdetr_seg.py — RT-DETR-L-seg 螺栓实例分割训练脚本

 ▸ 功能概述：
   使用 RT-DETR-L-seg 模型对四类螺栓进行实例分割训练。
   从 rtdetr-l-seg.yaml 构建模型（含分割头），加载 rtdetr-l.pt 预训练权重，
   通过指定的 YAML 数据集配置进行训练。

 ▸ 四类螺栓类别映射：
   0: hex_bolt      六角螺栓
   1: socket_bolt    内六角螺栓
   2: flange_bolt    法兰面螺栓
   3: crosshead_bolt 十字槽螺栓

 ▸ 训练参数说明：
   model     : 'rtdetr-l-seg.yaml'  RT-DETR-L 分割架构配置
   pretrained: 'rtdetr-l.pt'       RT-DETR-L 检测预训练权重（骨干网络+编码器迁移）
   imgsz     : 640               输入分辨率
   epochs    : 150               总训练轮数
   patience  : 30                早停轮数
   batch     : 4                 RT-DETR-L 较大，需降低batch
   optimizer : 'AdamW'           AdamW 优化器
   amp       : False             RT-DETR + AMP 可能导致 NaN

 ▸ GPU 配置：
   RTX 5070 12GB, 建议 batch=4

 ▸ 执行方式：
   python train_rtdetr_seg.py
"""
import warnings, os, sys

# Ensure local ultralytics (with seg support) is used, not pip-installed version
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
warnings.filterwarnings("ignore")

from ultralytics import RTDETR

if __name__ == "__main__":
    model = RTDETR(os.path.join(ROOT, "ultralytics", "cfg", "models", "rtdetr", "rtdetr-l-seg.yaml"))

    model.train(
        data=os.path.join(ROOT, "yaml_configs", "dataset_seg_path_aug.yaml"),
        task="segment",
        imgsz=640,
        epochs=150,
        patience=30,
        batch=4,
        workers=4,
        optimizer="AdamW",
        lr0=0.0001,  # RT-DETR needs lower lr
        project="runs/train",
        name="bolt_rtdetr_l_seg_aug_640",
        amp=False,
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        verbose=True,
    )
