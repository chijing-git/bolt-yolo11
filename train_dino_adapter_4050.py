"""
train_dino_adapter_4050.py — RTX 4050 6GB 安全训练脚本
======================================================

训练 DINOSegmenter: 只更新 Adapter + Neck + Head, DINOv2 完全冻结。
集成 WIoU v3 边界框损失 (custom_modules/custom_loss.py)。

硬件适配:
  ✓ Batch=4 + 梯度累加×4 = 有效 batch=16
  ✓ FP16 混合精度 (torch.cuda.amp)
  ✓ DINO forward 在 torch.no_grad() 中 (计算图断开, 6GB不会OOM)
  ✓ Adapter 使用 GroupNorm (无 BatchNorm)
  ✓ Neck/Head BN 统计量冻结 (track_running_stats=False)

用法:
  python train_dino_adapter_4050.py                        # 完整训练
  python train_dino_adapter_4050.py --epochs 1 --dry-run   # 冒烟测试
  python train_dino_adapter_4050.py --resume checkpoints/last.pt  # 断点续训
"""

import argparse
import math
import os
import sys
import time
import copy
import yaml
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
    print("Warning: tensorboard not installed, logging disabled")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dino_segmenter import (
    DINOSegmenter, DINOAdapter, ExtractedNeck,
    create_dino_segmenter, _adapt_head_for_nc, _freeze_bn_stats,
)


# ============================================================================
# Section 1: Combined Bbox Loss (WIoU v3 + DFL)
# ============================================================================

class CombinedBboxLoss(nn.Module):
    """WIoU v3 计算 IoU loss + DFLoss 计算 Distribution Focal Loss.

    CustomBboxLoss(use_wiou_v3=True) 只返回 IoU loss (DFL=0),
    因此这里额外计算 DFL 以匹配 v8DetectionLoss 期望的 (loss_iou, loss_dfl) 接口。
    """

    def __init__(self, reg_max: int = 16):
        super().__init__()
        from custom_modules.custom_loss import CustomBboxLoss
        from ultralytics.utils.loss import DFLoss

        self.wiou = CustomBboxLoss(reg_max=reg_max, use_wiou_v3=True)
        self.dfl_loss = DFLoss(reg_max)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, mpdiou_hw=None):
        """Compute WIoU v3 IoU loss + DFL loss.

        Args:
            pred_dist: distribution predictions [B, N, 4*reg_max]
            pred_bboxes: decoded boxes in feature space [B, N, 4]
            anchor_points: anchor centers [N, 2]
            target_bboxes: GT boxes in feature space [B, N, 4]
            target_scores: target scores [B, N, nc]
            target_scores_sum: sum of target scores (scalar)
            fg_mask: foreground mask [B, N]
            mpdiou_hw: optional MPDIoU size [B, N, 2]

        Returns:
            (loss_iou, loss_dfl)
        """
        from ultralytics.utils.loss import bbox2dist

        # WIoU v3 IoU loss
        loss_iou, _ = self.wiou(
            pred_dist, pred_bboxes, anchor_points,
            target_bboxes, target_scores, target_scores_sum, fg_mask
        )

        # DFL loss (separate from WIoU which doesn't compute DFL)
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(
            pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
            target_ltrb[fg_mask]
        ) * weight
        loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


# ============================================================================
# Section 2: Config & Utilities
# ============================================================================

def build_config(args) -> SimpleNamespace:
    """Build training configuration namespace.

    Starts from ultralytics DEFAULT_CFG and overrides with our settings.
    """
    from ultralytics.utils import DEFAULT_CFG

    # Copy default config
    cfg = copy.deepcopy(DEFAULT_CFG)

    # ── Dataset ──
    cfg.data = str(Path(args.data_yaml).resolve())
    cfg.imgsz = args.imgsz
    cfg.batch = args.batch_size
    cfg.workers = args.workers
    cfg.task = "segment"

    # ── Augmentation (conservative for pretrained backbone) ──
    cfg.hsv_h = 0.015
    cfg.hsv_s = 0.7
    cfg.hsv_v = 0.4
    cfg.degrees = 0.0        # no rotation for bolts (symmetric)
    cfg.translate = 0.1
    cfg.scale = 0.5
    cfg.shear = 0.0
    cfg.perspective = 0.0
    cfg.flipud = 0.0
    cfg.fliplr = 0.5         # horizontal flip OK for bolts
    cfg.mosaic = 0.0          # disabled — mosaic buffer eats VRAM on 6GB
    cfg.mixup = 0.0
    cfg.copy_paste = 0.0
    cfg.erasing = 0.4
    cfg.crop_fraction = 1.0

    # ── Training ──
    cfg.epochs = args.epochs
    cfg.patience = args.patience
    cfg.lr0 = args.lr
    cfg.lrf = args.lrf
    cfg.momentum = 0.937
    cfg.weight_decay = args.weight_decay
    cfg.warmup_epochs = args.warmup_epochs
    cfg.warmup_momentum = 0.8
    cfg.warmup_bias_lr = 0.1
    cfg.box = args.box_weight
    cfg.cls = args.cls_weight
    cfg.dfl = args.dfl_weight
    cfg.overlap_mask = True
    cfg.mask_ratio = 4

    # ── System ──
    cfg.amp = True           # FP16 mixed precision
    cfg.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.accumulate = args.accumulate  # gradient accumulation steps
    cfg.save_period = args.save_period
    cfg.project = args.project
    cfg.name = args.name

    # ── Other defaults needed by dataset ──
    cfg.rect = False
    cfg.cache = None
    cfg.single_cls = False
    cfg.classes = None
    cfg.fraction = 1.0
    cfg.close_mosaic = 10   # disable mosaic for last N epochs
    cfg.label_smoothing = 0.0
    cfg.nbs = 64            # nominal batch size (for loss normalization)
    cfg.optimizer = "AdamW"
    cfg.verbose = True
    cfg.seed = args.seed
    cfg.deterministic = True
    cfg.cos_lr = True       # cosine LR scheduler
    cfg.plots = True
    cfg.multi_scale = False # must be off — DINOv2 requires input divisible by 14

    return cfg


def create_data_yaml(dataset_path: str, output_path: str, nc: int = 4):
    """Create a corrected data.yaml pointing to the actual dataset location.

    Args:
        dataset_path: root path to the dataset (contains images/train, labels/train, etc.)
        output_path: where to write the yaml
        nc: number of classes
    """
    data = {
        "path": str(Path(dataset_path).resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": nc,
        "names": {
            0: "hex_bolt",
            1: "socket_bolt",
            2: "flange_bolt",
            3: "crosshead_bolt",
        },
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    print(f"📝 Created data config: {output_path}")
    print(f"   path: {data['path']}")
    return output_path


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================================
# Section 3: Data Loading
# ============================================================================

def create_dataloaders(cfg, data_yaml_path: str):
    """Create training and validation dataloaders using ultralytics pipeline.

    Args:
        cfg: training config namespace
        data_yaml_path: path to corrected data.yaml

    Returns:
        (train_loader, val_loader, dataset_info_dict)
    """
    from ultralytics.data.build import build_dataloader, build_yolo_dataset

    # Parse data YAML
    with open(data_yaml_path) as f:
        data_dict = yaml.safe_load(f)

    # Resolve absolute paths: join dataset root with relative paths
    dataset_root = Path(data_dict["path"])
    train_path = str(dataset_root / data_dict["train"])  # e.g. ".../images/train"
    val_path = str(dataset_root / data_dict["val"])      # e.g. ".../images/val"

    # Build training dataset
    print(f"\n📦 Building training dataset from: {train_path}")
    train_dataset = build_yolo_dataset(
        cfg, img_path=train_path, batch=cfg.batch,
        data=data_dict, mode="train", rect=False, stride=32,
    )
    print(f"   Training images: {train_dataset.ni}")

    # Build validation dataset (rect=False — DINOv2 needs images divisible by 14)
    print(f"📦 Building validation dataset from: {val_path}")
    val_dataset = build_yolo_dataset(
        cfg, img_path=val_path, batch=cfg.batch,
        data=data_dict, mode="val", rect=False, stride=32,
    )
    print(f"   Validation images: {val_dataset.ni}")

    # Create dataloaders
    train_loader = build_dataloader(
        train_dataset, cfg.batch, cfg.workers, shuffle=True, rank=-1
    )
    val_loader = build_dataloader(
        val_dataset, cfg.batch, cfg.workers, shuffle=False, rank=-1
    )

    return train_loader, val_loader, data_dict


# ============================================================================
# Section 4: Training Engine
# ============================================================================

class DINOTrainer:
    """Training loop for DINOSegmenter with WIoU v3 loss."""

    def __init__(self, model: DINOSegmenter, cfg, train_loader, val_loader,
                 device: torch.device):
        self.model = model
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # ── Loss criterion ──
        from ultralytics.utils.loss import v8SegmentationLoss
        self.criterion = v8SegmentationLoss(model)
        # Replace BboxLoss with our WIoU v3 + DFL combination
        self.criterion.bbox_loss = CombinedBboxLoss(reg_max=16)

        # ── Gradient accumulation ──
        self.accumulate = cfg.accumulate

        # ── Optimizer ──
        self._setup_optimizer()

        # ── Mixed precision ──
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

        # ── Logging ──
        self.save_dir = Path(cfg.project) / cfg.name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.save_dir / "logs")) if SummaryWriter else None
        self.best_val_loss = float("inf")
        self.start_epoch = 0

        # CSV logging (YOLO-compatible results.csv)
        self.csv_path = self.save_dir / "results.csv"
        self._write_csv_header()

    def _save_config(self):
        """Save training hyperparameters as YAML."""
        config_dict = {k: str(v) if isinstance(v, Path) else v
                       for k, v in vars(self.cfg).items()
                       if not k.startswith("_")}
        with open(self.save_dir / "hyp.yaml", "w") as f:
            yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)

    def _write_csv_header(self):
        """Write YOLO-compatible results.csv header."""
        header = (
            "epoch,train/box_loss,train/seg_loss,train/cls_loss,train/dfl_loss,"
            "train/total_loss,val/box_loss,val/seg_loss,val/cls_loss,val/dfl_loss,"
            "val/total_loss,lr\n"
        )
        with open(self.csv_path, "w") as f:
            f.write(header)

    def _log_csv(self, epoch, train_losses, val_losses, lr):
        """Append one row to results.csv."""
        row = (
            f"{epoch},"
            f"{train_losses['box']:.6f},{train_losses['seg']:.6f},"
            f"{train_losses['cls']:.6f},{train_losses['dfl']:.6f},"
            f"{train_losses['total']:.6f},"
            f"{val_losses['box']:.6f},{val_losses['seg']:.6f},"
            f"{val_losses['cls']:.6f},{val_losses['dfl']:.6f},"
            f"{val_losses['total']:.6f},"
            f"{lr:.8f}\n"
        )
        with open(self.csv_path, "a") as f:
            f.write(row)

    def _setup_optimizer(self):
        """Configure optimizer with per-module learning rates."""
        param_groups = self.model.get_param_groups(
            lr=self.cfg.lr0,
            adapter_lr_mult=1.0,
            neck_lr_mult=1.0,
            head_lr_mult=1.0,
            weight_decay=self.cfg.weight_decay,
        )

        self.optimizer = torch.optim.AdamW(
            param_groups, lr=self.cfg.lr0, weight_decay=self.cfg.weight_decay
        )

        # Cosine LR scheduler
        total_iters = len(self.train_loader) * self.cfg.epochs // self.accumulate
        warmup_iters = len(self.train_loader) * self.cfg.warmup_epochs // self.accumulate

        # Linear warmup → Cosine decay
        def lr_lambda(current_iter):
            if current_iter < warmup_iters:
                # Linear warmup
                alpha = current_iter / max(1, warmup_iters)
                return alpha * (1 - self.cfg.warmup_bias_lr) + self.cfg.warmup_bias_lr
            else:
                # Cosine annealing
                progress = (current_iter - warmup_iters) / max(1, total_iters - warmup_iters)
                return self.cfg.lrf + (1 - self.cfg.lrf) * 0.5 * (1 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda
        )

    def _preprocess_batch(self, batch: dict) -> torch.Tensor:
        """Convert batch images to [0, 1] float tensor on device."""
        imgs = batch["img"].to(self.device, non_blocking=True).float() / 255.0
        return imgs

    def train_one_epoch(self, epoch: int) -> dict:
        """Train for one epoch. Returns average loss dict."""
        self.model.train()

        epoch_loss = torch.zeros(4, device=self.device)
        num_batches = len(self.train_loader)
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            imgs = self._preprocess_batch(batch)

            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(enabled=self.cfg.amp):
                preds = self.model(imgs)
                loss, loss_items = self.criterion(preds, batch)

            # Scale loss for gradient accumulation
            loss = loss / self.accumulate
            self.scaler.scale(loss).backward()

            # Gradient accumulation step
            if (batch_idx + 1) % self.accumulate == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                trainable = [p for p in self.model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()

            # Logging
            epoch_loss += loss_items

            if batch_idx % 20 == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                if torch.cuda.is_available():
                    cur = torch.cuda.memory_allocated() / 1024**3
                    peak = torch.cuda.max_memory_allocated() / 1024**3
                    pct = cur / 6.0 * 100  # 6GB total
                    mem_str = f"VRAM={cur:.1f}/{peak:.1f}GB peak ({pct:.0f}%)"
                else:
                    mem_str = "VRAM=N/A"
                print(
                    f"  Epoch {epoch:3d} | "
                    f"Batch {batch_idx:4d}/{num_batches} | "
                    f"box={loss_items[0]:.3f} seg={loss_items[1]:.3f} "
                    f"cls={loss_items[2]:.3f} dfl={loss_items[3]:.3f} | "
                    f"LR={lr:.2e} | {mem_str}"
                )

            # Periodic cache cleanup (every accumulation cycle)
            if (batch_idx + 1) % self.accumulate == 0:
                torch.cuda.empty_cache()

        avg_loss = epoch_loss / num_batches
        return {
            "box": avg_loss[0].item(),
            "seg": avg_loss[1].item(),
            "cls": avg_loss[2].item(),
            "dfl": avg_loss[3].item(),
            "total": avg_loss.sum().item(),
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation. Returns average loss dict."""
        self.model.eval()

        val_loss = torch.zeros(4, device=self.device)
        num_batches = len(self.val_loader)

        for batch in self.val_loader:
            imgs = self._preprocess_batch(batch)

            with torch.cuda.amp.autocast(enabled=self.cfg.amp):
                preds = self.model(imgs)
                _, loss_items = self.criterion(preds, batch)

            val_loss += loss_items

        avg_loss = val_loss / num_batches
        return {
            "box": avg_loss[0].item(),
            "seg": avg_loss[1].item(),
            "cls": avg_loss[2].item(),
            "dfl": avg_loss[3].item(),
            "total": avg_loss.sum().item(),
        }

    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False):
        """Save model checkpoint."""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "val_loss": val_loss,
            "cfg": self.cfg,
        }

        # Regular checkpoint
        path = self.save_dir / f"epoch_{epoch:03d}.pt"
        torch.save(ckpt, path)

        # Best checkpoint
        if is_best:
            best_path = self.save_dir / "best.pt"
            torch.save(ckpt, best_path)
            print(f"  🏆 New best model: {best_path} (val_loss={val_loss:.4f})")

        # Latest (for resume)
        latest_path = self.save_dir / "last.pt"
        torch.save(ckpt, latest_path)

    def train(self):
        """Main training loop."""
        print(f"\n{'='*60}")
        print(f"  DINOSegmenter Training — RTX 4050 6GB Safe Mode")
        print(f"{'='*60}")
        print(f"  Dataset:     {self.cfg.data}")
        print(f"  Image size:  {self.cfg.imgsz} (LCM of 14,32)")
        print(f"  Batch:       {self.cfg.batch} x{self.accumulate} accumulate = {self.cfg.batch * self.accumulate} effective")
        print(f"  Epochs:      {self.cfg.epochs}")
        print(f"  LR:          {self.cfg.lr0} -> {self.cfg.lrf}")
        print(f"  FP16 AMP:    {'ON' if self.cfg.amp else 'OFF'}")
        print(f"  Mosaic:      {'ON' if self.cfg.mosaic else 'OFF (VRAM safe)'}")
        print(f"  Checkpoint:  ON (neck C3k2/Conv layers)")
        print(f"  Optimizer:   AdamW (wd={self.cfg.weight_decay})")
        print(f"  Loss:        WIoU v3 + DFL + BCE + Seg")
        print(f"  Save dir:    {self.save_dir}")
        print(f"{'='*60}\n")

        # Save training config for reproducibility
        self._save_config()

        for epoch in range(self.start_epoch, self.cfg.epochs):
            t0 = time.time()

            # ── Close mosaic augmentation for final epochs ──
            if epoch >= self.cfg.epochs - self.cfg.close_mosaic:
                if hasattr(self.train_loader.dataset, 'mosaic') and self.train_loader.dataset.mosaic:
                    print(f"  🔒 Closing mosaic augmentation at epoch {epoch}")
                    self.train_loader.dataset.mosaic = False

            # ── Train ──
            train_losses = self.train_one_epoch(epoch)
            train_time = time.time() - t0

            # ── Validate ──
            t1 = time.time()
            val_losses = self.validate()
            val_time = time.time() - t1

            # ── Log ──
            val_total = val_losses["total"]
            is_best = val_total < self.best_val_loss
            if is_best:
                self.best_val_loss = val_total

            # TensorBoard
            if self.writer:
                self.writer.add_scalars("Loss", {
                    "train_box": train_losses["box"],
                    "train_seg": train_losses["seg"],
                    "train_cls": train_losses["cls"],
                    "train_dfl": train_losses["dfl"],
                    "train_total": train_losses["total"],
                    "val_box": val_losses["box"],
                    "val_seg": val_losses["seg"],
                    "val_cls": val_losses["cls"],
                    "val_dfl": val_losses["dfl"],
                    "val_total": val_total,
                }, epoch)
                self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)

            # Console
            if torch.cuda.is_available():
                cur = torch.cuda.memory_allocated() / 1024**3
                peak = torch.cuda.max_memory_allocated() / 1024**3
                vram_str = f"VRAM={cur:.1f}GB (peak {peak:.1f}GB)"
            else:
                vram_str = ""
            print(
                f"\n  Epoch {epoch:3d} | "
                f"Train: box={train_losses['box']:.4f} seg={train_losses['seg']:.4f} "
                f"cls={train_losses['cls']:.4f} dfl={train_losses['dfl']:.4f} "
                f"total={train_losses['total']:.4f} | "
                f"Val: total={val_total:.4f} {'🏆' if is_best else ''} | "
                f"Time: {train_time:.1f}s + {val_time:.1f}s | "
                f"{vram_str}"
            )

            # ── CSV log ──
            self._log_csv(epoch, train_losses, val_losses,
                         self.optimizer.param_groups[0]["lr"])

            # ── Save ──
            if epoch % self.cfg.save_period == 0 or is_best or epoch == self.cfg.epochs - 1:
                self.save_checkpoint(epoch, val_total, is_best)

            # ── Early stopping ──
            if hasattr(self, '_best_epoch'):
                if epoch - self._best_epoch >= self.cfg.patience:
                    print(f"\n  ⏹️  Early stopping at epoch {epoch} "
                          f"(no improvement for {self.cfg.patience} epochs)")
                    break
            if is_best:
                self._best_epoch = epoch

        if self.writer:
            self.writer.close()
        print(f"\n{'='*60}")
        print(f"  Training Complete! Best val_loss: {self.best_val_loss:.4f}")
        print(f"  Checkpoints: {self.save_dir}")
        print(f"{'='*60}")

    def resume(self, checkpoint_path: str):
        """Resume training from a checkpoint."""
        print(f"📂 Resuming from: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt.get("scheduler_state_dict", {}))
        self.scaler.load_state_dict(ckpt.get("scaler_state_dict", {}))
        self.best_val_loss = ckpt["val_loss"]
        self.start_epoch = ckpt["epoch"] + 1

        print(f"   Resumed at epoch {self.start_epoch}, best_val_loss={self.best_val_loss:.4f}")


# ============================================================================
# Section 5: Main Entry
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="DINOSegmenter Training — RTX 4050 6GB Safe"
    )

    # ── Dataset ──
    parser.add_argument("--dataset", type=str,
                        default="E:/Bolt_Assembly_MLOps/data/gaijin/dataset_dedup_0522_seg_split_aug",
                        help="Path to dataset root (contains images/train, labels/train, ...)")
    parser.add_argument("--data-yaml", type=str, default="configs/dino_seg_data.yaml",
                        help="Path to write corrected data.yaml")

    # ── Model ──
    parser.add_argument("--imgsz", type=int, default=448,
                        help="Input image size (must be divisible by 14 and 32). 448 saves ~3x VRAM vs 672.")
    parser.add_argument("--yolo-ckpt", type=str, default="yolo11s-seg.pt",
                        help="Path to YOLO11s-seg pretrained weights")
    parser.add_argument("--dino-model", type=str, default="dinov2_vits14",
                        help="DINOv2 model name")
    parser.add_argument("--nc", type=int, default=4,
                        help="Number of classes")

    # ── Training ──
    parser.add_argument("--epochs", type=int, default=100,
                        help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Batch size (2 for 6GB safety, effective=16 with accum=8)")
    parser.add_argument("--accumulate", type=int, default=8,
                        help="Gradient accumulation steps (2x8=16 effective batch)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Base learning rate")
    parser.add_argument("--lrf", type=float, default=0.01,
                        help="Final LR factor (lr * lrf)")
    parser.add_argument("--weight-decay", type=float, default=5e-4,
                        help="Weight decay for AdamW")
    parser.add_argument("--warmup-epochs", type=int, default=3,
                        help="Warmup epochs")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience")

    # ── Loss weights ──
    parser.add_argument("--box-weight", type=float, default=7.5,
                        help="Box loss weight")
    parser.add_argument("--cls-weight", type=float, default=0.5,
                        help="Classification loss weight")
    parser.add_argument("--dfl-weight", type=float, default=1.5,
                        help="DFL loss weight")

    # ── System ──
    parser.add_argument("--workers", type=int, default=1,
                        help="DataLoader workers (1 or 0 saves VRAM on 6GB GPU)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda / cpu)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--project", type=str, default="runs/dino_segmenter",
                        help="Project directory for saving runs")
    parser.add_argument("--name", type=str, default=None,
                        help="Run name (default: timestamp)")
    parser.add_argument("--save-period", type=int, default=5,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint path")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run 1 epoch without saving for smoke testing")

    args = parser.parse_args()

    # ── Setup ──
    if args.name is None:
        args.name = datetime.now().strftime("%Y%m%d_%H%M%S")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    print(f"🖥️  Device: {device}")
    if device.type == "cuda":
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   GPU: {torch.cuda.get_device_name(0)} ({total_vram:.1f} GB)")

    # ── Data config ──
    data_yaml_path = create_data_yaml(args.dataset, args.data_yaml, nc=args.nc)
    cfg = build_config(args)

    # ── Build model ──
    print(f"\n🔧 Building DINOSegmenter...")
    model = create_dino_segmenter(
        nc=args.nc,
        dino_model=args.dino_model,
        input_size=args.imgsz,
        freeze_backbone=True,
        yolo_ckpt=args.yolo_ckpt,
    )
    model = model.to(device)

    # ── Data loaders ──
    train_loader, val_loader, data_dict = create_dataloaders(cfg, data_yaml_path)
    print(f"   Classes: {data_dict['names']}")

    # ── Trainer ──
    trainer = DINOTrainer(model, cfg, train_loader, val_loader, device)

    if args.resume:
        trainer.resume(args.resume)

    if args.dry_run:
        print("\n🔬 DRY RUN — 1 epoch smoke test...\n")
        trainer.cfg.epochs = 1
        trainer.cfg.save_period = 999  # don't save
        trainer.train()
        print("\n✅ Dry run complete — no OOM, forward/backward OK")
    else:
        trainer.train()


if __name__ == "__main__":
    main()
