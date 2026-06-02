"""
train_dino_adapter.py — VFM-YOLO-Segmenter 单体训练入口
========================================================

功能概述
--------
  将 DINOv2 (Frozen) + Feature Adapter + YOLO11 Neck + Segment Head
  组装为 DINOSegmenter，使用 CustomBboxLoss (WIoU v3) 进行训练。

硬件适配
--------
  - 目标显卡: RTX 4050 笔记本版 (6GB 显存)
  - Batch Size: 2~4，配合梯度累加模拟更大 batch
  - FP16 混合精度 (AMP) 默认开启
  - 所有归一化层: GroupNorm（BatchNorm 在 BS=2 下统计量崩塌）

关键设计
--------
  1. DINOv2 backbone → torch.hub.load 加载 → requires_grad = False 彻底冻结
  2. Adapter → 从零训练，将 ViT tokens 转为多尺度空间特征
  3. Neck → 从零训练（GN 版 PAN-FPN，无法复用 BN 版预训练权重）
  4. Head → 从零训练（GN 版 Segment Head）
  5. Loss → CustomBboxLoss(WIoU v3) + BCE cls + BCE mask
  6. Optimizer → 仅 Adapter + Neck + Head 参数参与梯度更新

执行方式
--------
  python train_dino_adapter.py

依赖
----
  - torch, torchvision
  - ultralytics (仅用于数据加载、TaskAlignedAssigner 工具)
  - vfm_dino_segmenter (本项目的模型定义模块)
  - custom_modules.custom_loss (CustomBboxLoss with WIoU v3)
"""

import os
import sys
import gc
import math
import time
import yaml
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

# 抑制 ultralytics 日志洪水
warnings.filterwarnings("ignore")
os.environ.setdefault("YOLO_VERBOSE", "false")

# ============================================================================
# 项目路径设置
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
ULTRALYTICS_ROOT = PROJECT_ROOT / "ultralytics-yolo11-main"

# 将 ultralytics 库和自定义模块加入 Python path
if str(ULTRALYTICS_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================================
# 导入：ultralytics 工具（仅用于数据加载、标签分配等，不修改源码）
# ============================================================================
from ultralytics.data.build import build_yolo_dataset, InfiniteDataLoader
from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors, dist2bbox
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.data.utils import IMG_FORMATS

# 导入我们的自定义模块
from vfm_dino_segmenter import DINOSegmenter, ConvGN, autopad
from custom_modules.custom_loss import CustomBboxLoss


# ============================================================================
# Section 1: 训练超参数配置
# ============================================================================

class TrainingConfig:
    """集中管理全部训练超参数"""

    # ---- 模型 ----
    DINO_MODEL_NAME: str = "dinov2_vits14"  # ViT-Small/14 (最小、最快)
    INPUT_SIZE: int = 672                   # 必须被 14 (ViT patch) 和 32 (YOLO stride) 整除
    NC: int = 4                             # 螺栓类别数
    NM: int = 32                            # mask 系数维度
    NPR: int = 256                          # proto 模块中间通道
    DEPTH: float = 0.5                      # YOLO depth_multiple (s=0.5)
    WIDTH: float = 0.5                      # YOLO width_multiple (s=0.5)
    FREEZE_BACKBONE: bool = True            # 冻结 DINOv2

    # ---- 数据 ----
    DATA_YAML: str = str(ULTRALYTICS_ROOT / "dataset_seg_path_aug.yaml")
    WORKERS: int = 4                        # DataLoader workers

    # ---- 训练 ----
    BATCH_SIZE: int = 4                     # 单步 batch（RTX 4050 6GB 上限）
    ACCUMULATE: int = 4                     # 梯度累加步数 → 等效 batch = 4 * 4 = 16
    EPOCHS: int = 200
    LR: float = 1e-3                        # 基础学习率
    LR_ADAPTER: float = 1.0                 # Adapter 学习率倍率
    LR_NECK: float = 1.0                    # Neck 学习率倍率
    LR_HEAD: float = 1.0                    # Head 学习率倍率
    WEIGHT_DECAY: float = 5e-4
    MOMENTUM: float = 0.937                 # AdamW beta1
    WARMUP_EPOCHS: int = 3                  # 线性 warmup 轮数
    WARMUP_MOMENTUM: float = 0.8            # warmup 起始动量

    # ---- FP16 ----
    AMP: bool = True                        # 自动混合精度

    # ---- 调度器 ----
    COSINE_LR: bool = True                  # 余弦退火调度

    # ---- 保存 ----
    PROJECT_DIR: str = str(PROJECT_ROOT / "runs" / "train" / "dino_adapter")
    SAVE_INTERVAL: int = 20                 # 每 N 轮保存一次检查点

    # ---- 设备 ----
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# Section 2: 数据流水线
# ============================================================================

def load_dataset_config(yaml_path: str) -> dict:
    """加载 YOLO 格式数据集 YAML 配置。"""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    # 解析相对路径
    base_dir = Path(yaml_path).parent
    if not Path(data["path"]).is_absolute():
        data["path"] = str(base_dir / data["path"])
    return data


def create_dataloaders(cfg: TrainingConfig):
    """创建训练和验证 DataLoader。

    使用 ultralytics 原生的 build_yolo_dataset 和 InfiniteDataLoader，
    保证数据预处理、增强、批处理与官方完全一致。
    """
    data_cfg = load_dataset_config(cfg.DATA_YAML)

    # 构造 ultralytics 需要的配置对象
    hyp = SimpleNamespace(
        imgsz=cfg.INPUT_SIZE,
        rect=False,
        cache=False,
        single_cls=False,
        task="segment",
        classes=None,
        close_mosaic=0,
        # 关闭在线增强（离线增强数据集已包含增强）
        degrees=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        translate=0.0,
    )

    # 训练集
    train_path = str(Path(data_cfg["path"]) / data_cfg["train"])
    train_dataset = build_yolo_dataset(
        cfg=hyp,
        img_path=train_path,
        batch=cfg.BATCH_SIZE,
        data=data_cfg,
        mode="train",
        stride=32,
    )

    # 验证集
    val_path = str(Path(data_cfg["path"]) / data_cfg["val"])
    val_dataset = build_yolo_dataset(
        cfg=hyp,
        img_path=val_path,
        batch=cfg.BATCH_SIZE,
        data=data_cfg,
        mode="val",
        stride=32,
    )

    # InfiniteDataLoader (支持迭代器耗尽后自动重置)
    train_loader = InfiniteDataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.WORKERS,
        pin_memory=True,
        collate_fn=getattr(train_dataset, "collate_fn", None),
        drop_last=True,  # 避免最后 batch 大小不一致影响 GN
    )

    val_loader = InfiniteDataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.WORKERS,
        pin_memory=True,
        collate_fn=getattr(val_dataset, "collate_fn", None),
        drop_last=False,
    )

    print(f"\n📦 数据集加载完成")
    print(f"  Train: {len(train_dataset)} 张图像 → {len(train_loader)} batches (bs={cfg.BATCH_SIZE})")
    print(f"  Val:   {len(val_dataset)} 张图像 → {len(val_loader)} batches (bs={cfg.BATCH_SIZE})")
    print(f"  等效 Batch Size: {cfg.BATCH_SIZE} × {cfg.ACCUMULATE} = {cfg.BATCH_SIZE * cfg.ACCUMULATE}")

    return train_loader, val_loader, train_dataset, val_dataset, data_cfg


# ============================================================================
# Section 3: 损失函数（CustomBboxLoss + WIoU v3 集成）
# ============================================================================
#
# 策略：继承 ultralytics 的 v8SegmentationLoss，仅替换 bbox_loss 为
# CustomBboxLoss(WIoU v3)。这样：
#   - TaskAlignedAssigner / 标签预处理 / mask loss 完全复用官方已验证逻辑
#   - Bbox loss 使用用户自定义的 WIoU v3 计算
#   - 避免重新实现复杂且容易出错的 mask loss 计算
# ============================================================================

from ultralytics.utils.loss import v8SegmentationLoss


class _ModelWrapper:
    """轻量包装器：让 DINOSegmenter 对外暴露 v8SegmentationLoss 期望的属性。

    v8DetectionLoss.__init__ → v8SegmentationLoss.__init__ 需要：
      - model.model[-1]:     Segment head (提供 reg_max, nc, stride)
      - model.args:          超参数 namespace (提供 box/cls/dfl loss gains)
      - model.args.overlap_mask: mask overlap 开关
    """

    def __init__(self, segmenter: DINOSegmenter):
        self._segmenter = segmenter
        # model.model[-1] 指向 segment head
        self.model = nn.ModuleList([segmenter.head])
        # 超参数：包含 YOLO 默认 loss gains（对标 DEFAULT_CFG）
        self.args = SimpleNamespace(
            box=7.5,         # box loss gain
            cls=0.5,         # cls loss gain
            dfl=1.5,         # dfl loss gain
            overlap_mask=True,
            # 以下为 v8DetectionLoss preprocess 可能需要的属性
            label_smoothing=0.0,
        )
        self.stride = segmenter.stride


class DINOSegLoss(v8SegmentationLoss):
    """继承 v8SegmentationLoss，将 BboxLoss 替换为 CustomBboxLoss (WIoU v3)。

    所有标签分配、mask loss、cls loss、DFL loss 的计算逻辑完全复用
    ultralytics 官方实现，仅 bbox regression loss 使用 WIoU v3。

    Args:
        segmenter: DINOSegmenter 实例
    """

    def __init__(self, segmenter: DINOSegmenter):
        wrapper = _ModelWrapper(segmenter)
        # 调用 v8DetectionLoss.__init__ → v8SegmentationLoss.__init__
        super().__init__(wrapper)

        # ★ 核心修改：替换 bbox_loss 为 CustomBboxLoss (WIoU v3)
        self.bbox_loss = CustomBboxLoss(
            reg_max=segmenter.head.reg_max,
            use_wiou_v3=True,
        )
        print("✅ 损失函数: v8SegmentationLoss + CustomBboxLoss (WIoU v3)")

    # v8SegmentationLoss.__call__ 会调用 self.bbox_loss(...)
    # 该方法签名与原 BboxLoss.forward 完全兼容：
    #   forward(pred_dist, pred_bboxes, anchor_points, target_bboxes,
    #           target_scores, target_scores_sum, fg_mask, mpdiou_hw=None)
    # 因此无需覆写 __call__，直接继承即可。


# ============================================================================
# Section 4: 训练引擎
# ============================================================================

class DINOTrainer:
    """DINOSegmenter 自定义训练器。

    核心特性：
      - AMP FP16 混合精度
      - 梯度累加
      - Cosine 学习率调度 + 线性 warmup
      - 仅更新 Adapter + Neck + Head 参数
    """

    def __init__(self, cfg: TrainingConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.DEVICE)
        self.scaler = GradScaler("cuda") if cfg.AMP else None

        # ---- 模型 ----
        self.model = self._build_model()

        # ---- 数据 ----
        self.train_loader, self.val_loader, \
            self.train_dataset, self.val_dataset, \
            self.data_cfg = create_dataloaders(cfg)

        # ---- 损失 ----
        self.criterion = DINOSegLoss(self.model, overlap_mask=True)
        self.criterion.device = self.device

        # ---- 优化器 ----
        self.optimizer = self._build_optimizer()

        # ---- 调度器 ----
        self.scheduler = self._build_scheduler()

        # ---- 训练状态 ----
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

        # ---- 输出目录 ----
        self.save_dir = Path(cfg.PROJECT_DIR)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _build_model(self) -> DINOSegmenter:
        """构建并初始化 DINOSegmenter。"""
        cfg = self.cfg
        print("\n" + "=" * 60)
        print("  🔧 构建 DINOSegmenter")
        print("=" * 60)
        print(f"  DINO Model:    {cfg.DINO_MODEL_NAME}")
        print(f"  Input Size:    {cfg.INPUT_SIZE}×{cfg.INPUT_SIZE}")
        print(f"  Classes:       {cfg.NC}")
        print(f"  Depth/Width:   {cfg.DEPTH}/{cfg.WIDTH}")
        print(f"  Freeze DINO:   {cfg.FREEZE_BACKBONE}")

        model = DINOSegmenter(
            nc=cfg.NC,
            nm=cfg.NM,
            npr=cfg.NPR,
            dino_model_name=cfg.DINO_MODEL_NAME,
            input_size=cfg.INPUT_SIZE,
            freeze_backbone=cfg.FREEZE_BACKBONE,
            depth_multiple=cfg.DEPTH,
            width_multiple=cfg.WIDTH,
        )
        model = model.to(self.device)
        return model

    def _build_optimizer(self) -> torch.optim.AdamW:
        """构建优化器：仅 Adapter + Neck + Head 参与梯度更新。"""
        param_groups = self.model.get_param_groups(
            lr=self.cfg.LR,
            adapter_lr_mult=self.cfg.LR_ADAPTER,
            neck_lr_mult=self.cfg.LR_NECK,
            head_lr_mult=self.cfg.LR_HEAD,
            weight_decay=self.cfg.WEIGHT_DECAY,
        )

        # 去重并验证参数分类
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.cfg.LR,
            betas=(self.cfg.MOMENTUM, 0.999),
            weight_decay=self.cfg.WEIGHT_DECAY,
        )

        # 打印参数分组
        print(f"\n📊 优化器参数分组:")
        for pg in param_groups:
            n_params = sum(p.numel() for p in pg["params"])
            print(f"  {pg['name']:12s}: {n_params:>10,} params"
                  f"  lr={pg['lr']:.2e}  wd={pg.get('weight_decay', 0):.1e}")

        return optimizer

    def _build_scheduler(self):
        """构建 learning rate 调度器（Cosine + Linear Warmup）。"""
        steps_per_epoch = len(self.train_loader)
        total_steps = self.cfg.EPOCHS * steps_per_epoch
        warmup_steps = self.cfg.WARMUP_EPOCHS * steps_per_epoch

        # Cosine annealing
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps - warmup_steps
        )

        # Warmup (linear)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        # 组合
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
        return scheduler

    def train(self):
        """主训练循环。"""
        cfg = self.cfg
        print(f"\n{'='*60}")
        print(f"  🚀 开始训练 DINOSegmenter")
        print(f"{'='*60}")
        print(f"  Epochs:        {cfg.EPOCHS}")
        print(f"  Batch Size:    {cfg.BATCH_SIZE}")
        print(f"  Accumulation:  {cfg.ACCUMULATE}")
        print(f"  Effective BS:  {cfg.BATCH_SIZE * cfg.ACCUMULATE}")
        print(f"  AMP:           {cfg.AMP}")
        print(f"  Save Dir:      {self.save_dir}")
        print(f"{'='*60}\n")

        for epoch in range(cfg.EPOCHS):
            self.current_epoch = epoch
            self.model.train()

            train_loss = self._run_epoch(train=True)
            val_loss = self._run_epoch(train=False)

            # 调度器步进
            self.scheduler.step()

            # 日志
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1:3d}/{cfg.EPOCHS} | "
                f"LR: {current_lr:.2e} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"{'✅ BEST' if val_loss < self.best_val_loss else ''}"
            )

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint("best.pt", epoch, val_loss)

            # 定期保存
            if (epoch + 1) % cfg.SAVE_INTERVAL == 0:
                self._save_checkpoint(f"epoch_{epoch+1:03d}.pt", epoch, val_loss)

            # 保存 latest
            self._save_checkpoint("last.pt", epoch, val_loss)

        print(f"\n✅ 训练完成！最佳 Val Loss: {self.best_val_loss:.4f}")
        print(f"   模型已保存至: {self.save_dir}")

    def _run_epoch(self, train: bool = True) -> float:
        """运行一个 epoch（训练或验证）。

        Args:
            train: True = 训练模式, False = 验证模式

        Returns:
            平均损失值
        """
        loader = self.train_loader if train else self.val_loader
        num_batches = len(loader)
        epoch_loss = 0.0
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(loader):
            # --- 数据移动到 GPU ---
            images = batch["img"].to(self.device, non_blocking=True)

            # 调整图像尺寸到 INPUT_SIZE
            if images.shape[-2:] != (self.cfg.INPUT_SIZE, self.cfg.INPUT_SIZE):
                images = F.interpolate(
                    images,
                    size=(self.cfg.INPUT_SIZE, self.cfg.INPUT_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )

            # --- 前向传播 ---
            with autocast("cuda", enabled=self.cfg.AMP):
                preds = self.model(images)
                total_loss, loss_items = self.criterion(preds, batch)

            # 梯度累加归一化
            total_loss = total_loss / self.cfg.ACCUMULATE

            if train:
                # --- 反向传播 ---
                if self.cfg.AMP:
                    self.scaler.scale(total_loss).backward()
                else:
                    total_loss.backward()

                # --- 梯度累加 ---
                if (batch_idx + 1) % self.cfg.ACCUMULATE == 0:
                    if self.cfg.AMP:
                        self.scaler.unscale_(self.optimizer)
                        # 梯度裁剪
                        torch.nn.utils.clip_grad_norm_(
                            self.model.get_trainable_params(), max_norm=10.0
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.get_trainable_params(), max_norm=10.0
                        )
                        self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

            epoch_loss += total_loss.item() * self.cfg.ACCUMULATE

            # 进度打印（每 20% 打印一次）
            if batch_idx % max(1, num_batches // 5) == 0:
                mode_str = "🟢 TRAIN" if train else "🔵 VAL"
                print(
                    f"  {mode_str} | "
                    f"[{batch_idx:4d}/{num_batches}] | "
                    f"Loss: {total_loss.item() * self.cfg.ACCUMULATE:.4f} | "
                    f"Box: {loss_items[0].item():.3f} "
                    f"Mask: {loss_items[1].item():.3f} "
                    f"Cls: {loss_items[2].item():.3f} "
                    f"DFL: {loss_items[3].item():.3f}"
                )

        return epoch_loss / num_batches

    def _save_checkpoint(self, filename: str, epoch: int, val_loss: float):
        """保存模型检查点。"""
        path = self.save_dir / filename
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "config": {
                "dino_model": self.cfg.DINO_MODEL_NAME,
                "input_size": self.cfg.INPUT_SIZE,
                "nc": self.cfg.NC,
                "nm": self.cfg.NM,
                "depth": self.cfg.DEPTH,
                "width": self.cfg.WIDTH,
            },
        }
        torch.save(checkpoint, path)

        # 同时保存 FP32 版本（避免部分模块对 FP16 敏感）
        if "best" in filename or "last" in filename:
            fp32_path = self.save_dir / filename.replace(".pt", "_fp32.pt")
            model_state = {
                k: v.float() for k, v in checkpoint["model_state_dict"].items()
            }
            torch.save({"model_state_dict": model_state}, fp32_path)


# ============================================================================
# Section 5: 推理辅助函数
# ============================================================================

def load_dino_segmenter(checkpoint_path: str, device: str = "cuda") -> DINOSegmenter:
    """从检查点加载 DINOSegmenter 用于推理。

    Args:
        checkpoint_path: .pt 检查点路径
        device: 目标设备

    Returns:
        加载了权重的 DINOSegmenter（eval 模式）
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = ckpt.get("config", {})
    model = DINOSegmenter(
        nc=config.get("nc", 4),
        nm=config.get("nm", 32),
        npr=256,
        dino_model_name=config.get("dino_model", "dinov2_vits14"),
        input_size=config.get("input_size", 672),
        freeze_backbone=True,
        depth_multiple=config.get("depth", 0.5),
        width_multiple=config.get("width", 0.5),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    print(f"✅ 模型已加载: {checkpoint_path}")
    return model


# ============================================================================
# Section 6: 训练入口
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  VFM-YOLO-Segmenter 训练脚本")
    print("  DINOv2 (Frozen) + Adapter + PAN-FPN + Segment Head")
    print("  CustomBboxLoss with WIoU v3")
    print("=" * 60)

    cfg = TrainingConfig()

    # 环境检查
    print(f"\n🖥️  环境信息:")
    print(f"  PyTorch:    {torch.__version__}")
    print(f"  CUDA:       {torch.version.cuda}")
    print(f"  Device:     {cfg.DEVICE}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        print(f"  GPU:        {gpu_name} ({gpu_mem:.1f} GB)")

    # 从头训练 → 不需要预训练权重
    print(f"\n⚠️  Neck + Head 从零训练（GN 版无法直接加载 BN 版 YOLO 权重）")
    print(f"   如果已有训练好的检查点，可通过 load_dino_segmenter() 加载后继续训练")

    # 启动训练
    trainer = DINOTrainer(cfg)
    trainer.train()
