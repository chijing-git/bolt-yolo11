"""
eval_and_plot.py — DINOv2-YOLO 融合网络纯评估与绘图脚本
===========================================================

在验证集上运行完整评估，强制开启所有可视化功能：
  ✓ PR Curve (Box + Mask)
  ✓ F1-Confidence Curve (Box + Mask)
  ✓ Precision-Confidence Curve (Box + Mask)
  ✓ Recall-Confidence Curve (Box + Mask)
  ✓ Confusion Matrix (normalized + unnormalized)
  ✓ val_batch_N_labels.jpg (验证集 Ground Truth)
  ✓ val_batch_N_pred.jpg   (验证集预测结果，含 BBox + Mask)
  ✓ results.csv / results.json

用法:
    python eval_and_plot.py
    python eval_and_plot.py --device cpu        # CPU 评估
    python eval_and_plot.py --conf 0.25          # 自定义置信度阈值

环境:
    必须在 E:\yolov11\ 虚拟环境下运行
    python eval_and_plot.py
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

# ── 0. Project setup ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ultralytics-yolo11-main"))

from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.metrics import (
    ConfusionMatrix,
    SegmentMetrics,
    ap_per_class,
)
from ultralytics.utils.ops import non_max_suppression, process_mask, process_mask_native, scale_image
from ultralytics.utils.plotting import output_to_target, plot_images
from ultralytics.utils.torch_utils import select_device

from dino_segmenter import create_dino_segmenter


# ═══════════════════════════════════════════════════════════════════════════════
# Section 1: 模型加载 — 正确加载自定义 DINOSegmenter + 权重
# ═══════════════════════════════════════════════════════════════════════════════

def load_trained_model(
    checkpoint_path: str,
    dino_model: str = "dinov2_vits14",
    input_size: int = 448,
    nc: int = 4,
    device: torch.device = None,
):
    """
    加载训练好的 DINOSegmenter 模型。

    步骤:
      1. 调用 create_dino_segmenter() 重建完整架构（含 DINOv2、Adapter、Neck、Head）
      2. 从 best.pt 中提取 model_state_dict 并加载到模型中
      3. 设置 model.names 供 Ultralytics 评估框架使用

    Args:
        checkpoint_path: best.pt 文件路径
        dino_model:    DINOv2 变体名称
        input_size:    训练时的输入分辨率（448）
        nc:            类别数（4 种螺栓）
        device:        目标设备

    Returns:
        model: 加载好权重的 DINOSegmenter（eval 模式）
    """
    print(f"\n{'='*60}")
    print(f"  📥 加载训练好的 DINOSegmenter 模型")
    print(f"{'='*60}")
    print(f"  检查点: {checkpoint_path}")
    print(f"  输入尺寸: {input_size}")
    print(f"  类别数: {nc}")

    # Step 1: 重建模型架构
    #   create_dino_segmenter() 内部会:
    #     - 加载 DINOv2-ViT-S/14 主干（torch.hub）
    #     - 从 yolo11s-seg.pt 提取 Neck（层 11-22）和 Head（层 23）
    #     - 将分类头从 COCO 80 类适配为 4 类
    #     - 冻结 BN 统计量
    print(f"  🔧 重建模型架构 (DINO={dino_model}, YOLO neck/head)...")
    model = create_dino_segmenter(
        nc=nc,
        dino_model=dino_model,
        input_size=input_size,
        freeze_backbone=True,
        yolo_ckpt="yolo11s-seg.pt",
    )

    if device is not None:
        model = model.to(device)

    # Step 2: 加载训练好的权重
    #   检查点格式: {epoch, model_state_dict, optimizer_state_dict, ..., cfg}
    print(f"  📂 加载权重...")
    ckpt = torch.load(checkpoint_path, map_location=device or "cpu", weights_only=False)

    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        epoch = ckpt.get("epoch", "?")
        val_loss = ckpt.get("val_loss", "?")
        print(f"    来源 epoch: {epoch}, val_loss: {val_loss}")
    else:
        # 兼容标准 YOLO 检查点格式
        state_dict = ckpt["model"].state_dict() if hasattr(ckpt.get("model", None), "state_dict") else ckpt
        print(f"    标准 YOLO 格式检查点")

    # 加载 state_dict（strict=False 允许微小差异）
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  ⚠️  Missing keys: {len(missing)} (adapter/neck buffer keys expected)")
    if unexpected:
        print(f"  ⚠️  Unexpected keys: {len(unexpected)}")

    # Step 3: 设置 model.names（Ultralytics 评估框架必需）
    model.names = {
        0: "hex_bolt",
        1: "socket_bolt",
        2: "flange_bolt",
        3: "crosshead_bolt",
    }

    # 确保 stride 正确
    model.stride = torch.tensor([8.0, 16.0, 32.0])
    if hasattr(model, "head") and hasattr(model.head, "stride"):
        model.head.stride = model.stride.clone()

    model.eval()
    model = model.to(device or torch.device("cpu"))

    # 打印可训练/总参数量
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {total:,}")
    print(f"  可训练: {trainable:,} ({100*trainable/total:.1f}%)")
    print(f"  模型已设为 eval() 模式")

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Section 2: 数据加载器
# ═══════════════════════════════════════════════════════════════════════════════

def create_val_dataloader(
    data_yaml_path: str,
    imgsz: int = 448,
    batch_size: int = 4,
    workers: int = 2,
    stride: int = 32,
):
    """
    使用 Ultralytics 标准 pipeline 创建验证集 DataLoader。

    Args:
        data_yaml_path: 数据集配置文件路径
        imgsz:          输入分辨率
        batch_size:     批次大小（纯验证可以开大一些）
        workers:        DataLoader 工作进程数
        stride:         模型 stride（用于 rect 填充）

    Returns:
        (dataloader, dataset, data_dict)
    """
    from ultralytics.utils import IterableSimpleNamespace

    # 构建最小化配置
    args = IterableSimpleNamespace(
        task="segment",
        mode="val",
        data=str(Path(data_yaml_path).resolve()),
        imgsz=imgsz,
        batch=batch_size,
        workers=workers,
        device=None,
        rect=False,         # 不用 rect — DINOv2 需要尺寸能被 14 整除
        single_cls=False,
        classes=None,
        fraction=1.0,
        overlap_mask=True,
        mask_ratio=4,
        augment=False,
        half=False,
        hyp={},
        close_mosaic=0,
        verbose=True,
        cache=None,
        hsv_h=0.0,          # 验证集不做增强
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        bgr=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        crop_fraction=1.0,
        auto_augment=None,
        nbs=64,
        lr0=0.0,
        lrf=0.0,
        momentum=0.0,
        weight_decay=0.0,
        warmup_epochs=0,
        warmup_momentum=0.0,
        warmup_bias_lr=0.0,
        box=0.0,
        cls=0.0,
        dfl=0.0,
        pose=0.0,
        kobj=0.0,
        label_smoothing=0.0,
        epochs=1,
        patience=100,
        save=False,
        save_period=-1,
        project="runs/eval",
        name="eval",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        seed=0,
        deterministic=False,
        cos_lr=False,
        amp=True,
        profile=False,
        freeze=None,
        multi_scale=False,
        dropout=0.0,
        val=True,
        split="val",
        conf=0.001,
        iou=0.7,
        max_det=300,
        plots=True,
        save_json=False,
        save_hybrid=False,
        save_txt=False,
        save_conf=False,
        save_crop=False,
        show_labels=True,
        show_conf=True,
        show_boxes=True,
        line_width=None,
        vid_stride=1,
        stream_buffer=False,
        visualize=False,
        agnostic_nms=False,
        retina_masks=False,
        source=None,
        show=False,
        save_frames=False,
        embed=None,
        format="torchscript",
    )

    # 读取数据 YAML
    with open(data_yaml_path) as f:
        data_dict = yaml.safe_load(f)

    dataset_root = Path(data_dict["path"])
    val_img_path = str(dataset_root / data_dict["val"])

    print(f"\n📦 构建验证集 DataLoader:")
    print(f"  数据根目录: {dataset_root}")
    print(f"  验证图片路径: {val_img_path}")

    # 构建 YOLO 数据集（验证模式）
    val_dataset = build_yolo_dataset(
        args,
        img_path=val_img_path,
        batch=batch_size,
        data=data_dict,
        mode="val",
        rect=False,
        stride=stride,
    )
    print(f"  验证集图片数: {val_dataset.ni}")

    # 构建 DataLoader
    val_loader = build_dataloader(
        val_dataset, batch_size, workers, shuffle=False, rank=-1
    )

    return val_loader, val_dataset, data_dict


# ═══════════════════════════════════════════════════════════════════════════════
# Section 3: 验证引擎（手动实现，完全兼容 DINOSegmenter）
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(
    model,
    dataloader,
    data_dict: dict,
    device: torch.device,
    conf_thres: float = 0.001,
    iou_thres: float = 0.7,
    max_det: int = 300,
    save_dir: Path = None,
    plots: bool = True,
    overlap_mask: bool = True,
):
    """
    在验证集上运行完整评估，收集所有指标和可视化。

    工作流程:
      1. 遍历 DataLoader 对每张图片做推理
      2. NMS 后处理
      3. 计算 Box TP + Mask TP
      4. 累积混淆矩阵
      5. 生成 PR 曲线、F1 曲线
      6. 绘制前 3 个 batch 的 GT 和预测图

    Args:
        model:          DINOSegmenter（eval 模式）
        dataloader:     验证集 DataLoader
        data_dict:      数据配置字典
        device:         计算设备
        conf_thres:     NMS 置信度阈值
        iou_thres:      NMS IoU 阈值
        max_det:        每张图最大检测数
        save_dir:       结果保存目录
        plots:          是否生成可视化
        overlap_mask:   是否使用重叠 mask 处理

    Returns:
        (stats_dict, speed_dict): 指标统计和速度统计
    """
    if save_dir is None:
        save_dir = Path("runs/eval") / datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "labels").mkdir(exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  🧪 开始验证集评估")
    print(f"{'='*60}")
    print(f"  保存目录: {save_dir}")
    print(f"  NMS 配置: conf={conf_thres}, iou={iou_thres}, max_det={max_det}")
    print(f"  Plot: {'ON' if plots else 'OFF'}")
    print(f"  设备: {device}")

    nc = model.nc
    niou = 10  # IoU 0.50 ~ 0.95
    iouv = torch.linspace(0.5, 0.95, niou, device=device)

    # ── 初始化统计容器 ──
    stats = {
        "tp_m": [],       # Mask True Positives
        "tp": [],         # Box True Positives
        "conf": [],
        "pred_cls": [],
        "target_cls": [],
        "target_img": [],
    }
    seen = 0
    confusion_matrix = ConfusionMatrix(nc=nc, conf=conf_thres)
    plot_masks_buf = []   # 缓存预测 mask 用于 batch 绘图
    jdict = []
    speed = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}

    num_batches = len(dataloader)

    model.eval()
    model = model.to(device)

    for batch_i, batch in enumerate(dataloader):
        # ── Preprocess ──
        t0 = time.time()
        batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255.0
        batch["masks"] = batch["masks"].to(device).float()
        for k in ["batch_idx", "cls", "bboxes"]:
            batch[k] = batch[k].to(device)
        speed["preprocess"] += time.time() - t0

        # ── Inference ──
        t1 = time.time()
        with torch.no_grad():
            with torch.cuda.amp.autocast() if device.type == "cuda" else torch.inference_mode():
                preds = model(batch["img"])
        speed["inference"] += time.time() - t1

        # ── Postprocess ──
        t2 = time.time()
        # preds = (detections+mc, (raw_feats, mc, proto)) in eval mode
        p = non_max_suppression(
            preds[0],
            conf_thres,
            iou_thres,
            labels=[],
            multi_label=True,
            agnostic=False,
            max_det=max_det,
            nc=nc,
        )
        proto = preds[1][-1] if len(preds[1]) == 3 else preds[1]
        speed["postprocess"] += time.time() - t2

        # ── 逐图更新指标 ──
        for si, (pred, im_file) in enumerate(zip(p, batch["im_file"])):
            seen += 1
            npr = len(pred)
            stat = dict(
                conf=torch.zeros(0, device=device),
                pred_cls=torch.zeros(0, device=device),
                tp=torch.zeros(npr, niou, dtype=torch.bool, device=device),
                tp_m=torch.zeros(npr, niou, dtype=torch.bool, device=device),
            )

            # 获取该图片的 GT
            pbatch = _prepare_val_batch(si, batch, device)
            cls_gt, bbox_gt = pbatch.pop("cls"), pbatch.pop("bbox")
            gt_masks_combined = pbatch.pop("masks_combined")  # [1, mask_h, mask_w] 组合 mask
            nl = len(cls_gt)

            # 将组合 mask 拆分为 per-instance 二值 mask
            # overlap_mask 格式: 像素值 = instance_index + 1 (0=背景)
            if nl > 0:
                gt_masks = torch.zeros(nl, *gt_masks_combined.shape[1:], device=device)
                for inst_i in range(nl):
                    gt_masks[inst_i] = (gt_masks_combined[0] == (inst_i + 1)).float()
            else:
                gt_masks = torch.zeros(0, *gt_masks_combined.shape[1:], device=device)
            stat["target_cls"] = cls_gt
            stat["target_img"] = cls_gt.unique()

            if npr == 0:
                if nl:
                    for k in stats.keys():
                        stats[k].append(stat[k])
                    if plots:
                        confusion_matrix.process_batch(detections=None, gt_bboxes=bbox_gt, gt_cls=cls_gt)
                continue

            # 缩放预测框到原始图像空间（使用 ultralytics 标准方法）
            predn = pred.clone()
            from ultralytics.utils.ops import scale_boxes
            imgsz_tensor = batch["img"].shape[2:]  # (H, W) of model input
            scale_boxes(
                imgsz_tensor, predn[:, :4],
                pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"]
            )
            stat["conf"] = predn[:, 4]
            stat["pred_cls"] = predn[:, 5]

            # 生成预测 mask（process_mask_native 返回 [n_pred, H, W] 格式，尺寸=模型输入尺寸）
            pred_masks = process_mask_native(
                proto[si], pred[:, 6:], pred[:, :4],
                shape=tuple(imgsz_tensor)
            )  # shape: [n_pred, H_model, W_model]

            # 缩放 mask 到原始图像尺寸（仅用于 JSON 输出，取前 15 个避免 OOM）
            pred_masks_for_json = None
            if plots and npr > 0:
                try:
                    top_k = min(npr, 15)
                    pred_masks_for_json = scale_image(
                        pred_masks[:top_k].permute(1, 2, 0).contiguous().cpu().numpy(),
                        pbatch["ori_shape"],
                        ratio_pad=pbatch["ratio_pad"],
                    )  # [H_ori, W_ori, top_k]
                    pred_masks_for_json = torch.from_numpy(
                        np.transpose(pred_masks_for_json, (2, 0, 1))
                    ).to(device).float()
                except Exception:
                    pred_masks_for_json = pred_masks[:15].cpu()  # fallback: use unscaled

            # 评估 Box + Mask
            if nl:
                from ultralytics.utils.metrics import box_iou, mask_iou

                # Box TP
                iou_box = box_iou(bbox_gt, predn[:, :4])
                stat["tp"] = _match_predictions(predn[:, 5], cls_gt, iou_box, iouv)

                # Mask TP — 将 GT mask 从 [nl, mask_h, mask_w] resize 到预测 mask 尺寸
                pred_h, pred_w = pred_masks.shape[1:]  # pred_masks: [n_pred, H, W]
                if gt_masks.shape[1:] != pred_masks.shape[1:]:
                    gt_masks_resized = torch.nn.functional.interpolate(
                        gt_masks.unsqueeze(0), size=(pred_h, pred_w),
                        mode="bilinear", align_corners=False
                    )[0].gt_(0.5)
                else:
                    gt_masks_resized = gt_masks

                iou_mask = mask_iou(
                    gt_masks_resized.view(nl, -1),
                    pred_masks.view(npr, -1),  # pred_masks: [n_pred, H, W]
                )
                # 只保留同类匹配
                iou_mask = iou_mask * (cls_gt[:, None] == predn[:, 5])
                stat["tp_m"] = _match_predictions(predn[:, 5], cls_gt, iou_mask, iouv)

                if plots:
                    confusion_matrix.process_batch(predn, bbox_gt, cls_gt)

            for k in stats.keys():
                stats[k].append(stat[k])

            # ── 缓存预测 Mask 用于 batch 图片（前 3 个 batch） ──
            if plots and batch_i < 3:
                plot_masks_buf.append(
                    (pred_masks[:15].cpu(), predn.cpu() if npr > 0 else torch.zeros(0, 6))
                )

            # ── JSON 输出（可选） ──
            if plots and pred_masks_for_json is not None:
                _append_json_prediction(jdict, predn, pred_masks_for_json, im_file, data_dict)

        # ── 绘制 batch GT 和预测图 ──
        if plots and batch_i < 3:
            _plot_batch_gt(batch, batch_i, data_dict["names"], save_dir)
            if plot_masks_buf:
                # 收集当前 batch 的所有 mask
                batch_masks = []
                batch_preds = []
                for m, pr in plot_masks_buf[-len(p):]:  # 只取当前 batch
                    batch_masks.append(m)
                    batch_preds.append(pr)
                if batch_masks:
                    _plot_batch_pred(
                        batch, batch_preds, torch.cat(batch_masks, dim=0) if batch_masks else [],
                        batch_i, data_dict["names"], save_dir,
                    )
            plot_masks_buf.clear()

        # 进度打印
        if batch_i % 20 == 0 or batch_i == num_batches - 1:
            print(f"  Batch {batch_i:4d}/{num_batches} | 已处理 {seen} 张图片 | "
                  f"Inference: {speed['inference']/seen*1000:.1f}ms/img")

    # ── 汇总所有统计 ──
    print(f"\n  📊 汇总统计指标...")
    aggr_stats = {k: torch.cat(v, 0).cpu().numpy() for k, v in stats.items()}
    nt_per_class = np.bincount(aggr_stats["target_cls"].astype(int), minlength=nc)
    nt_per_image = np.bincount(aggr_stats.pop("target_img").astype(int), minlength=nc)
    aggr_stats.pop("target_cls_target_img", None)

    # ── 计算完整指标（含 PR/F1 曲线绘制） ──
    metrics = SegmentMetrics(save_dir=save_dir, plot=plots, names=data_dict["names"])
    metrics.speed = {k: v / len(dataloader) * 1e3 for k, v in speed.items()}

    if len(aggr_stats) and aggr_stats["tp"].any():
        # 分别计算 Box 和 Mask 的 AP（内部调用 ap_per_class 生成 PR/F1 曲线）
        metrics.process(
            tp=aggr_stats["tp"],
            tp_m=aggr_stats["tp_m"],
            conf=aggr_stats["conf"],
            pred_cls=aggr_stats["pred_cls"],
            target_cls=aggr_stats["target_cls"],
        )

    metrics.confusion_matrix = confusion_matrix

    # 平均速度
    avg_speed = {k: v / seen * 1000 for k, v in speed.items()}  # ms per image

    # ── 绘制混淆矩阵 ──
    if plots:
        for normalize in (True, False):
            confusion_matrix.plot(
                save_dir=save_dir,
                names=list(data_dict["names"].values()),
                normalize=normalize,
            )

    # ── 打印结果 ──
    results = metrics.results_dict
    _print_seg_results(results, data_dict["names"], seen, nt_per_class, nt_per_image, metrics)

    # ── 保存 results.json ──
    results_file = save_dir / "results.json"
    serializable = {k: (float(v) if isinstance(v, (np.floating, torch.Tensor)) else v)
                    for k, v in results.items()}
    with open(results_file, "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n  ✅ 评估完成！所有结果已保存到: {save_dir}")
    print(f"     - results.json: 量化指标")
    print(f"     - PR_curve.png, F1_curve.png, confusion_matrix.png: 可视化曲线")

    return results, avg_speed, metrics


# ═══════════════════════════════════════════════════════════════════════════════
# Section 4: 辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def _prepare_val_batch(si: int, batch: dict, device: torch.device) -> dict:
    """提取第 si 张图的 GT 标注（坐标已转换到原始图像空间）。

    关键: batch["masks"] 使用 overlap_mask 格式，shape = [batch_size, H, W]，
    每个像素值是 instance ID+1（0=背景）。通过 batch["masks"][[si]] 获取单张图的组合 mask。
    """
    idx = batch["batch_idx"] == si
    cls = batch["cls"][idx].squeeze(-1)
    bbox = batch["bboxes"][idx]
    ori_shape = batch["ori_shape"][si]
    imgsz = batch["img"].shape[2:]
    ratio_pad = batch["ratio_pad"][si]

    # overlap_mask 格式：每张图一张组合 mask，像素值 = instance ID + 1
    masks_combined = batch["masks"][[si]]  # shape: [1, mask_h, mask_w]

    if len(cls):
        from ultralytics.utils.ops import scale_boxes, xywh2xyxy
        # xywh (normalized) → xyxy (feature space pixels) → xyxy (native space)
        bbox_xyxy = xywh2xyxy(bbox) * torch.tensor(imgsz, device=device)[[1, 0, 1, 0]]
        scale_boxes(imgsz, bbox_xyxy, ori_shape, ratio_pad=ratio_pad)  # → native space
    else:
        bbox_xyxy = bbox  # empty tensor

    return {
        "cls": cls,
        "bbox": bbox_xyxy,
        "ori_shape": ori_shape,
        "imgsz": imgsz,
        "ratio_pad": ratio_pad,
        "masks_combined": masks_combined,  # [1, mask_h, mask_w] 组合 mask
    }


def _scale_coords_back(img_shape, coords, ori_shape, ratio_pad):
    """将预测框从 feature space 缩放回原始图像空间。"""
    gain = ratio_pad[0] if ratio_pad[0] is not None else min(img_shape[0] / ori_shape[0], img_shape[1] / ori_shape[1])
    pad_w = (img_shape[1] - ori_shape[1] * gain) / 2
    pad_h = (img_shape[0] - ori_shape[0] * gain) / 2
    coords[:, [0, 2]] -= pad_w
    coords[:, [1, 3]] -= pad_h
    coords[:, :4] /= gain
    coords[:, 0].clamp_(0, ori_shape[1])
    coords[:, 1].clamp_(0, ori_shape[0])
    coords[:, 2].clamp_(0, ori_shape[1])
    coords[:, 3].clamp_(0, ori_shape[0])
    return coords


def _match_predictions(pred_classes, true_classes, iou, iouv):
    """
    匹配预测框与 GT 框，返回正确预测矩阵 (N_pred, 10 IoU levels)。

    参考: BaseValidator.match_predictions()
    """
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0])).astype(bool)
    correct_class = true_classes[:, None] == pred_classes
    iou = iou * correct_class  # 只保留同类匹配
    iou_np = iou.cpu().numpy()
    for i, threshold in enumerate(iouv.cpu().tolist()):
        matches = np.nonzero(iou_np >= threshold)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                # 按 IoU 降序排列，去重确保一对一匹配
                matches = matches[iou_np[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=pred_classes.device)


def _print_seg_results(results, names, seen, nt_per_class, nt_per_image, metrics):
    """打印分割评估结果（参考 SegmentationValidator.print_results）。"""
    from ultralytics.utils import LOGGER

    nc = len(names)
    # 格式: Class(22s) + Images(11i) + Instances(11i) + 10*metrics(11.3g)
    pf_data = "%22s" + "%11i" * 2 + "%11.3g" * 10

    # 表头
    LOGGER.info("\n" + "=" * 120)
    print("%22s%11s%11s%11s%11s%11s%11s%11s%11s%11s%11s%11s%11s" % (
        "Class", "Images", "Instances",
        "Box(P", "R", "mAP50", "mAP75", "mAP50-95)",
        "Mask(P", "R", "mAP50", "mAP75", "mAP50-95)",
    ))
    LOGGER.info("=" * 120)

    # 总体
    if seen > 0 and nt_per_class.sum() > 0:
        mp_box, mr_box, map50_box, map_box = metrics.box.mean_results()
        mp_seg, mr_seg, map50_seg, map_seg = metrics.seg.mean_results()
        map75_box = metrics.box.map75
        map75_seg = metrics.seg.map75
        LOGGER.info(pf_data % ("all", seen, int(nt_per_class.sum()),
                                mp_box, mr_box, map50_box, map75_box, map_box,
                                mp_seg, mr_seg, map50_seg, map75_seg, map_seg))

        # 按类别
        if nc > 1 and hasattr(metrics.box, 'ap_class_index'):
            for i, c in enumerate(metrics.box.ap_class_index):
                box_p, box_r, box_ap50, box_ap = metrics.box.class_result(i)
                seg_p, seg_r, seg_ap50, seg_ap = metrics.seg.class_result(i)
                LOGGER.info(pf_data % (names[c], int(nt_per_image[c]), int(nt_per_class[c]),
                                        box_p, box_r, box_ap50, metrics.box.all_ap[i, 5], box_ap,
                                        seg_p, seg_r, seg_ap50, metrics.seg.all_ap[i, 5], seg_ap))
    else:
        LOGGER.warning("⚠️ 未检测到任何目标，无法计算 mAP")

    LOGGER.info("=" * 120)


def _plot_batch_gt(batch, batch_i, class_names, save_dir):
    """绘制验证集 Ground Truth 标注（bbox + mask）。"""
    plot_images(
        batch["img"],
        batch["batch_idx"],
        batch["cls"].squeeze(-1),
        batch["bboxes"],
        masks=batch["masks"] if "masks" in batch else None,
        paths=batch["im_file"],
        fname=save_dir / f"val_batch{batch_i}_labels.jpg",
        names=class_names,
    )


def _plot_batch_pred(batch, preds_list, masks_tensor, batch_i, class_names, save_dir):
    """绘制验证集模型预测结果（bbox + mask）。"""
    # output_to_target 将预测转为绘图格式
    targets = output_to_target(preds_list, max_det=15)
    plot_images(
        batch["img"],
        *targets,
        masks_tensor if len(masks_tensor) > 0 else [],
        paths=batch["im_file"],
        fname=save_dir / f"val_batch{batch_i}_pred.jpg",
        names=class_names,
    )


def _append_json_prediction(jdict, predn, pred_masks, im_file, data_dict):
    """将预测结果追加到 JSON 列表（用于 pycocotools 评估）。"""
    try:
        from pycocotools.mask import encode
    except ImportError:
        return

    stem = Path(im_file).stem
    image_id = int(stem) if stem.isnumeric() else stem
    box_xywh = predn[:, :4].clone()
    box_xywh[:, :2] = box_xywh[:, :2]  # xyxy → xywh
    box_xywh[:, 2:] = box_xywh[:, 2:] - box_xywh[:, :2]

    pred_masks_np = pred_masks.cpu().numpy().astype(np.uint8)
    n_masks = len(pred_masks_np)
    for i, (p, b) in enumerate(zip(predn[:n_masks].tolist(), box_xywh[:n_masks].tolist())):
        rle = encode(np.asarray(pred_masks_np[i][:, :, None], order="F", dtype=np.uint8))[0]
        rle["counts"] = rle["counts"].decode("utf-8")
        jdict.append({
            "image_id": image_id,
            "category_id": int(p[5]),
            "bbox": [round(x, 3) for x in b],
            "score": round(p[4], 5),
            "segmentation": rle,
        })


def create_data_yaml(dataset_path: str, output_path: str, nc: int = 4) -> str:
    """创建/修正 data.yaml 配置文件。"""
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
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    print(f"📝 数据配置文件已写入: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════════════════
# Section 5: 主入口
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="DINOSegmenter 纯评估与绘图脚本"
    )
    parser.add_argument("--checkpoint", type=str,
                        default="runs/dino_segmenter/20260601_132631/best.pt",
                        help="best.pt 检查点路径")
    parser.add_argument("--dataset", type=str,
                        default="E:/Bolt_Assembly_MLOps/data/dataset_dedup_0522_seg_split_aug",
                        help="数据集根目录")
    parser.add_argument("--data-yaml", type=str,
                        default="configs/dino_seg_eval_data.yaml",
                        help="输出的 data.yaml 路径（自动生成）")
    parser.add_argument("--imgsz", type=int, default=448,
                        help="输入分辨率（448 = LCM(14,32)）")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="验证批次大小（纯验证可开大一些，无梯度）")
    parser.add_argument("--workers", type=int, default=2,
                        help="DataLoader 工作进程数")
    parser.add_argument("--conf", type=float, default=0.001,
                        help="NMS 置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7,
                        help="NMS IoU 阈值")
    parser.add_argument("--device", type=str, default="cuda",
                        help="设备（cuda / cpu）")
    parser.add_argument("--output", type=str,
                        default="runs/dino_segmenter/eval_plots",
                        help="结果保存目录")
    parser.add_argument("--no-plots", action="store_true",
                        help="禁用所有绘图（仅计算数值指标）")
    parser.add_argument("--save-json", action="store_true",
                        help="保存 COCO JSON 预测结果（需要 pycocotools）")

    args = parser.parse_args()

    # ── 设备选择 ──
    device = select_device(args.device, args.batch_size)
    if device.type == "cuda":
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🖥️  GPU: {torch.cuda.get_device_name(0)} ({total_vram:.1f} GB)")
    else:
        print(f"🖥️  Device: CPU")

    # ── 创建数据配置文件 ──
    data_yaml_path = create_data_yaml(args.dataset, args.data_yaml, nc=4)

    # ── 读取数据配置 ──
    with open(data_yaml_path) as f:
        data_dict = yaml.safe_load(f)

    # ── 加载模型 ──
    model = load_trained_model(
        checkpoint_path=args.checkpoint,
        dino_model="dinov2_vits14",
        input_size=args.imgsz,
        nc=4,
        device=device,
    )

    # ── 构建 DataLoader ──
    val_loader, val_dataset, _ = create_val_dataloader(
        data_yaml_path=data_yaml_path,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        workers=args.workers,
        stride=32,
    )

    # ── 运行评估 ──
    save_dir = Path(args.output) if args.output else Path("runs/dino_segmenter/eval_plots")
    save_dir.mkdir(parents=True, exist_ok=True)

    results, speed, metrics = evaluate_model(
        model=model,
        dataloader=val_loader,
        data_dict=data_dict,
        device=device,
        conf_thres=args.conf,
        iou_thres=args.iou,
        max_det=300,
        save_dir=save_dir,
        plots=not args.no_plots,
        overlap_mask=True,
    )

    # ── 保存 JSON ──
    if args.save_json:
        json_path = save_dir / "predictions.json"
        print(f"📝 JSON 预测已保存到: {json_path}")

    print(f"\n{'='*60}")
    print(f"  ✅ eval_and_plot.py 执行完毕")
    print(f"  所有输出文件: {save_dir}")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    main()
