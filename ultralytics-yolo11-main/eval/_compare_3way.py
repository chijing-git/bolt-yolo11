"""Comprehensive 3-way comparison: CIoU vs WIoU v3 vs WIoU+Boundary λ=0.1"""
import csv, numpy as np

PATHS = {
    'CIoU (baseline)':     r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_baseline_aug_640\results.csv',
    'WIoU v3':             r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_aug_640\results.csv',
    'WIoU+Boundary λ=0.1': r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_boundary_lambda0.1_aug_640\results.csv',
}

# ── 1. Read all CSVs ──
def read_csv(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k == 'epoch': continue
                data.setdefault(k, []).append(float(v) if v and v not in ('nan', 'inf') else np.nan)
    return data

def read_best_epochs(path):
    """Find best epoch for each key metric from CSV."""
    best_box, best_mask = {}, {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ep = int(row['epoch'])
            b50 = float(row.get('metrics/mAP50(B)', 0) or 0)
            m50 = float(row.get('metrics/mAP50(M)', 0) or 0)
            if b50 > best_box.get('mAP50', 0):
                best_box = {
                    'epoch': ep, 'P': float(row['metrics/precision(B)']),
                    'R': float(row['metrics/recall(B)']), 'mAP50': b50,
                    'mAP50-95': float(row['metrics/mAP50-95(B)'])}
            if m50 > best_mask.get('mAP50', 0):
                best_mask = {
                    'epoch': ep, 'P': float(row['metrics/precision(M)']),
                    'R': float(row['metrics/recall(M)']), 'mAP50': m50,
                    'mAP50-95': float(row['metrics/mAP50-95(M)'])}
    return best_box, best_mask

all_data = {}
all_box_best, all_mask_best = {}, {}
for name, p in PATHS.items():
    all_data[name] = read_csv(p)
    all_box_best[name], all_mask_best[name] = read_best_epochs(p)

names = list(PATHS.keys())

# ── 2. Best Epoch Summary ──
print("=" * 95)
print("  Best Epoch Metrics Comparison (CSV-based, 3 experiments)")
print("=" * 95)
print()
print(f"{'Metric':<22}", end="")
for n in names:
    print(f" {n:>22}", end="")
print()
print("-" * 95)

for label, best_dict in [('=== BOX ===', all_box_best), ('=== MASK ===', all_mask_best)]:
    print(f"  {label}")
    for k in ['epoch', 'P', 'R', 'mAP50', 'mAP50-95']:
        print(f"  {k:<20}", end="")
        base_val = None
        for ni, n in enumerate(names):
            v = best_dict[n].get(k, float('nan'))
            if ni == 0:
                base_val = v
                print(f" {v:>22.4f}" if isinstance(v, float) else f" {v:>22}", end="")
            else:
                d = v - base_val if isinstance(v, float) and isinstance(base_val, float) else None
                ds = f" ({d:+.4f})" if d is not None else ""
                print(f" {v:>22.4f}{ds}" if isinstance(v, float) else f" {v:>22}{ds}", end="")
        print()
    print()

# ── 3. Loss Fluctuation (mean ± std, after warmup) ──
print("=" * 95)
print("  Training Loss Fluctuation (mean ± std, skip first 3 warmup epochs)")
print("=" * 95)
print()
for key in ['train/box_loss', 'train/seg_loss', 'train/cls_loss', 'train/dfl_loss']:
    sname = key.replace('train/', '')
    print(f"  {sname:<20}", end="")
    base_std = None
    for ni, n in enumerate(names):
        arr = np.array(all_data[n].get(key, []))
        valid = arr[3:][~np.isnan(arr[3:])]
        mu, sd = np.mean(valid), np.std(valid)
        if ni == 0:
            base_std = sd
            print(f"  {mu:>7.4f} ± {sd:.4f}", end="")
        else:
            delta = (sd - base_std) / base_std * 100
            print(f"  {mu:>7.4f} ± {sd:.4f} ({delta:+.1f}%)", end="")
    print()

print()
print("  Validation Loss:")
for key in ['val/box_loss', 'val/seg_loss']:
    sname = key.replace('val/', '')
    print(f"  {sname:<20}", end="")
    base_std = None
    for ni, n in enumerate(names):
        arr = np.array(all_data[n].get(key, []))
        valid = arr[3:][~np.isnan(arr[3:])]
        mu, sd = np.mean(valid), np.std(valid)
        if ni == 0:
            base_std = sd
            print(f"  {mu:>7.4f} ± {sd:.4f}", end="")
        else:
            delta = (sd - base_std) / base_std * 100
            print(f"  {mu:>7.4f} ± {sd:.4f} ({delta:+.1f}%)", end="")
    print()

# ── 4. Rolling std (smoothness) ──
print()
print("=" * 95)
print("  Loss Smoothness (avg rolling std, window=5)")
print("=" * 95)
print()
for key in ['train/box_loss', 'train/seg_loss', 'train/cls_loss', 'train/dfl_loss']:
    sname = key.replace('train/', '')
    print(f"  {sname:<20}", end="")
    base_roll = None
    for ni, n in enumerate(names):
        arr = np.array(all_data[n].get(key, []))
        roll = np.array([np.nanstd(arr[i:i+5]) for i in range(len(arr)-4)])
        avg_roll = np.nanmean(roll)
        if ni == 0:
            base_roll = avg_roll
            print(f"  {avg_roll:>10.6f}", end="")
        else:
            delta = (avg_roll - base_roll) / base_roll * 100
            print(f"  {avg_roll:>10.6f} ({delta:+.1f}%)", end="")
    print()

# ── 5. Final epoch mAP ──
print()
print("=" * 95)
print("  Final Epoch mAP & Epoch Count")
print("=" * 95)
print(f"  {'Model':<25} {'Epochs':>8} {'Box mAP50':>12} {'Mask mAP50':>12}")
print("  " + "-" * 60)
for n in names:
    d = all_data[n]
    eps = len(d.get('metrics/mAP50(B)', []))
    b50 = np.array(d['metrics/mAP50(B)'])
    m50 = np.array(d['metrics/mAP50(M)'])
    b_final = b50[~np.isnan(b50)][-1] if len(b50[~np.isnan(b50)]) > 0 else float('nan')
    m_final = m50[~np.isnan(m50)][-1] if len(m50[~np.isnan(m50)]) > 0 else float('nan')
    print(f"  {n:<25} {eps:>8} {b_final:>12.4f} {m_final:>12.4f}")
print()
