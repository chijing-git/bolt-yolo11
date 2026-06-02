"""
compare_best_map.py — 分割 (Seg) 模型多维指标对比分析
纯 Python 标准库版本：遍历 ultralytics-yolo11-main/runs/train/ 下指定的模型目录，
提取 Box (B) 与 Mask (M) 双轨关键指标，含 Best 值 + 最终收敛损失。
严格遵守红线：仅用脚本读取，绝不直接 read_file/cat CSV。
"""
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent / "ultralytics-yolo11-main" / "runs" / "train"

# 仅保留有效 seg 模型（已删除崩溃/未收敛的：akconv, dynamicconv_6402, pconv_6402, pconv_6404）
MODEL_DIRS = [
    "bolt_0522_11s_seg_aug_dedup",
    "bolt_yolo11s_seg_dynamicconv_aug_6403",
    "bolt_yolo11s_seg_pconv_aug_6403",
]

# ==================== 待提取的全量指标 ====================
BOX_METRICS = [
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "metrics/precision(B)",
    "metrics/recall(B)",
]
MASK_METRICS = [
    "metrics/mAP50(M)",
    "metrics/mAP50-95(M)",
    "metrics/precision(M)",
    "metrics/recall(M)",
]
VAL_LOSSES = [
    "val/box_loss",
    "val/seg_loss",
    "val/cls_loss",
    "val/dfl_loss",
]

ALL_METRIC_COLS = BOX_METRICS + MASK_METRICS + VAL_LOSSES


def load_results(csv_path):
    """读取 CSV，返回清洗后的行列表 {col: float}"""
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            clean = {k.strip(): float(v) for k, v in row.items()}
            rows.append(clean)
    return rows


def extract_best_values(rows, metrics):
    """取各自列的最大值（精度/召回/mAP 均为越高越好）"""
    result = {}
    for col in metrics:
        if col in rows[0]:
            result[col] = max(r[col] for r in rows)
        else:
            result[col] = None
    return result


def extract_final_loss(rows, loss_cols):
    """取最后一轮的损失值（越低越好）"""
    result = {}
    last_row = rows[-1]
    for col in loss_cols:
        if col in last_row:
            result[col] = last_row[col]
        else:
            result[col] = None
    return result


# ==================== 主循环 ====================
results_data = []

for model_dir in MODEL_DIRS:
    csv_path = BASE_DIR / model_dir / "results.csv"
    if not csv_path.exists():
        print(f"[SKIP] {model_dir}: results.csv not found")
        continue

    rows = load_results(csv_path)
    if not rows:
        print(f"[WARN] {model_dir}: empty CSV")
        continue

    best = extract_best_values(rows, BOX_METRICS + MASK_METRICS)
    final_loss = extract_final_loss(rows, VAL_LOSSES)

    results_data.append({
        "name": model_dir,
        **best,
        **final_loss,
    })

# ==================== 终端打印 ====================
def fmt(v):
    return f"{v:.6f}" if v is not None else "N/A"

# --- 表 1: Box 指标 (Best) ---
print("=" * 90)
print(f"{'Model':<44} {'mAP50(B)':>8} {'mAP50-95(B)':>11} {'P(B)':>8} {'R(B)':>8}")
print("-" * 90)
for d in sorted(results_data, key=lambda x: x.get("metrics/mAP50(B)", 0), reverse=True):
    print(f"{d['name']:<44} {fmt(d.get('metrics/mAP50(B)')):>8} "
          f"{fmt(d.get('metrics/mAP50-95(B)')):>11} {fmt(d.get('metrics/precision(B)')):>8} "
          f"{fmt(d.get('metrics/recall(B)')):>8}")

# --- 表 2: Mask 指标 (Best) — 分割核心 ---
print("\n" + "=" * 90)
print(f"{'Model':<44} {'mAP50(M)':>8} {'mAP50-95(M)':>11} {'P(M)':>8} {'R(M)':>8}")
print("-" * 90)
for d in sorted(results_data, key=lambda x: x.get("metrics/mAP50(M)", 0), reverse=True):
    print(f"{d['name']:<44} {fmt(d.get('metrics/mAP50(M)')):>8} "
          f"{fmt(d.get('metrics/mAP50-95(M)')):>11} {fmt(d.get('metrics/precision(M)')):>8} "
          f"{fmt(d.get('metrics/recall(M)')):>8}")

# --- 表 3: 最终验证损失 ---
print("\n" + "=" * 90)
print(f"{'Model':<44} {'val_box':>8} {'val_seg':>8} {'val_cls':>8} {'val_dfl':>8}")
print("-" * 90)
for d in sorted(results_data, key=lambda x: x.get("val/seg_loss", 999), reverse=False):
    print(f"{d['name']:<44} {fmt(d.get('val/box_loss')):>8} "
          f"{fmt(d.get('val/seg_loss')):>8} {fmt(d.get('val/cls_loss')):>8} "
          f"{fmt(d.get('val/dfl_loss')):>8}")

# --- 综合最佳 ---
print("\n" + "=" * 90)
best_mask = max(results_data, key=lambda x: x.get("metrics/mAP50(M)", 0))
best_box = max(results_data, key=lambda x: x.get("metrics/mAP50(B)", 0))
print(f"🏆 Best Mask mAP50:  {best_mask['name']}  ({fmt(best_mask['metrics/mAP50(M)'])} @ M, {fmt(best_mask['metrics/mAP50(B)'])} @ B)")
print(f"🏆 Best Box mAP50:   {best_box['name']}  ({fmt(best_box['metrics/mAP50(M)'])} @ M, {fmt(best_box['metrics/mAP50(B)'])} @ B)")