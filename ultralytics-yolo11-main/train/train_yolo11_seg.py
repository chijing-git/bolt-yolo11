"""
 train_yolo11s_seg.py — YOLO11s-seg 螺栓实例分割训练脚本

 ▸ 功能概述：
   使用 YOLO11s-seg 模型对四类螺栓进行实例分割训练。
   加载 yolo11s-seg.pt 预训练权重，通过指定的 YAML 数据集配置进行训练。

 ▸ 四类螺栓类别映射：
   0: hex_bolt      六角螺栓（外六角头）
   1: socket_bolt    内六角螺栓（圆柱头内六角）
   2: flange_bolt    法兰面螺栓（带法兰面的六角/内六角螺栓）
   3: crosshead_bolt 十字槽螺栓（盘头/沉头十字槽）

 ▸ 数据集配置：
   训练时 data= 参数指向以下两个 YAML 之一：
   - dataset_seg_path.yaml     → 原始分割数据集（未经增强）
   - dataset_seg_path_aug.yaml → 离线增强数据集（4x 增强，推荐）

 ▸ 训练参数说明：
   model     : 'yolo11s-seg.pt'  YOLO11s 分割预训练权重（COCO 预训练）
   task      : 'segment'         分割任务模式
   imgsz     : 640               输入分辨率（保持与检测基线一致）
   epochs    : 150               总训练轮数
   patience  : 30                早停轮数（30 轮无提升则停止）
   batch     : 12                批次大小（s模型更大，RTX4050 6G需降低batch）
   optimizer : 'AdamW'           AdamW 优化器
   project   : 'runs/train'      结果输出根目录
   name      : 自定义实验名称    便于 TensorBoard 对比

 ▸ 关键说明（离线增强模式）：
   使用 dataset_seg_path_aug.yaml 时，需关闭在线增强参数：
     degrees=0.0, scale=0.0, shear=0.0, perspective=0.0,
     fliplr=0.0, flipud=0.0, mosaic=0.0
   这样性能差异 100% 由网络架构决定，便于后续改进对比。

 ▸ GPU 配置：
   # os.environ["CUDA_VISIBLE_DEVICES"]="-1"  → CPU（不推荐）
   # os.environ["CUDA_VISIBLE_DEVICES"]="0"   → GPU 0
   # 多卡训练参考 YOLOV11配置文件.md

 ▸ 权重保存说明：
   训练正常结束后自动保存 4 个模型：
   - best.pt / last.pt           → FP16 格式（默认）
   - best_fp32.pt / last_fp32.pt → FP32 格式（部分模块对 FP16 敏感时使用）

 ▸ 训练过程中 loss 出现 NaN → 尝试关闭 AMP：取消下方 amp=False 的注释

 ▸ 执行方式：
   python train_yolo11n_seg.py

 ▸ 运行顺序（整体数据流水线）：
   ① convert_json_to_seg_txt.py  → JSON → YOLO seg txt
   ② count_classes.py            → 统计各类别实例数
   ③ split_seg.py                → 划分 train/val
   ④ images_albumentations_seg.py → 离线增强（仅 train）
   ⑤ train_yolo11n_seg.py        → 模型训练（本脚本，现已改为 yolo11s-seg）

 ▸ 参考：
   官方训练参数文档: https://docs.ultralytics.com/modes/train/
   YOLO11 配置文件路径: ultralytics/cfg/models/11

 ▸ 依赖：ultralytics, torch
"""
import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
# 多卡训练参考<YOLOV11配置文件.md>下方常见错误和解决方案
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# BILIBILI UP 魔傀面具
# 训练参数官方详解链接：https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings:~:text=a%20training%20run.-,Train%20Settings,-The%20training%20settings

# 训练过程中loss出现nan，可以尝试关闭AMP，就是把下方amp=False的注释去掉。
# 训练时候输出的AMP Check使用的YOLO11n的权重不是代表载入了预训练权重的意思，只是用于测试AMP，正常的不需要理会。

# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!

# 在20250502更新中，修改保存权重的逻辑，训练结束(注意是正常训练结束后，手动停止的没有)后统一会保存4个模型，
# 分别是best.pt、last.pt、best_fp32.pt、last_fp32.pt，其中不带fp32后缀的是fp16格式保存的，
# 但由于有些模块对fp16非常敏感，会出现后续使用val.py的时候精度为0的情况，这种情况下可以用后缀带fp32去测试。

# 想找到哪些yaml是做轻量化的话可以用get_all_yaml_param_and_flops.py脚本，这个脚本里面有对应的教程视频。

# YOLO11配置文件路径：ultralytics/cfg/models/11
# YOLO12配置文件路径：ultralytics/cfg/models/12 预训练权重在这里下:https://github.com/sunsmarterjie/yolov12 Turbo版本
# YOLO13配置文件路径：ultralytics/cfg/models/13 预训练权重在这里下:https://github.com/iMoonLab/yolov13


if __name__ == '__main__':
    # 1. 【核心修改】：加载官方原生 yolo11s-seg 模型（分割任务）
    # 使用 yolo11s-seg.pt 预训练权重，YOLO 会自动加载分割架构和权重
    model = YOLO('yolo11s-seg.pt')

    model.train(
        data=r'E:\Bolt_Assembly_MLOps\ultralytics-yolo11-main\dataset_seg_path_aug.yaml',
        task='segment',  # 指定为分割任务
        cache=False,

        # [绝对锁定变量]：保持 640 分辨率！
        imgsz=640,

        epochs=150,
        patience=30,

        batch=12,
        workers=8,
        optimizer='AdamW',
        project='runs/train',

        # 2. 【重命名】：标明这是官方 s 版本的 seg 基线模型，方便后续在 TensorBoard 里对比
        name='bolt_yolo11s_seg_aug_640',

        # ================= 🛡️ 核心防御：绝对控制变量 =================
        # 重要：既然是作为对比基线，这里的增强参数也必须全是 0.0。
        # 这样以后你跑其他版本时，性能差异就100%是网络架构带来的，而不是增强策略带来的。
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        verbose=False,  # 关闭实时进度条，减少终端输出
        # ==============================================================
    )