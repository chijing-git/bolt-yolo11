import csv
import numpy as np

def read_csv(path):
    data = {'train/box_loss': [], 'train/seg_loss': [], 'train/cls_loss': [],
            'train/dfl_loss': [], 'metrics/mAP50(B)': [], 'metrics/mAP50(M)': [],
            'val/box_loss': [], 'val/seg_loss': []}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in data:
                v = row.get(k, '')
                data[k].append(float(v) if v and v != 'nan' and v != 'inf' else np.nan)
    return data

base = read_csv(r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_baseline_aug_640\results.csv')
wiou = read_csv(r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_aug_640\results.csv')

print("=" * 75)
print("           Loss Fluctuation Comparison: CIoU vs WIoU v3")
print("=" * 75)
print()
print(f"{'Training Loss':<22} {'CIoU (mean±std)':>26} {'WIoU v3 (mean±std)':>26}")
print("-" * 75)

for key in ['train/box_loss', 'train/seg_loss', 'train/cls_loss', 'train/dfl_loss']:
    b_arr = np.array(base[key])
    w_arr = np.array(wiou[key])
    # skip first 3 epochs (warmup)
    b_valid = b_arr[3:][~np.isnan(b_arr[3:])]
    w_valid = w_arr[3:][~np.isnan(w_arr[3:])]
    b_std = np.std(b_valid)
    w_std = np.std(w_valid)
    delta = (w_std - b_std) / b_std * 100
    name = key.replace('train/', '')
    print(f"  {name:<20} {np.mean(b_valid):>8.4f} ± {b_std:.4f}   {np.mean(w_valid):>8.4f} ± {w_std:.4f}   {delta:+.1f}%")

print()
print(f"{'Validation Loss':<22} {'CIoU (mean±std)':>26} {'WIoU v3 (mean±std)':>26}")
print("-" * 75)
for key in ['val/box_loss', 'val/seg_loss']:
    b_arr = np.array(base[key])
    w_arr = np.array(wiou[key])
    b_valid = b_arr[3:][~np.isnan(b_arr[3:])]
    w_valid = w_arr[3:][~np.isnan(w_arr[3:])]
    b_std = np.std(b_valid)
    w_std = np.std(w_valid)
    delta = (w_std - b_std) / b_std * 100
    name = key.replace('val/', '')
    print(f"  {name:<20} {np.mean(b_valid):>8.4f} ± {b_std:.4f}   {np.mean(w_valid):>8.4f} ± {w_std:.4f}   {delta:+.1f}%")

print()
print(f"{'mAP Progress':<22} {'CIoU (final)':>26} {'WIoU v3 (final)':>26}")
print("-" * 75)
for key in ['metrics/mAP50(B)', 'metrics/mAP50(M)']:
    b_arr = np.array(base[key])
    w_arr = np.array(wiou[key])
    b_valid = b_arr[3:][~np.isnan(b_arr[3:])]
    w_valid = w_arr[3:][~np.isnan(w_arr[3:])]
    name = key.replace('metrics/', '')
    print(f"  {name:<20} {b_valid[-1]:>26.4f} {w_valid[-1]:>26.4f}")

# Rolling std (window=5) to measure oscillation smoothness
print()
print(f"{'Loss Smoothness (rolling std, window=5)':>55}")
print("-" * 75)
print(f"{'Metric':<22} {'CIoU (avg rolling std)':>26} {'WIoU v3 (avg rolling std)':>26} {'Change':>8}")
print("-" * 75)
for key in ['train/box_loss', 'train/seg_loss', 'train/cls_loss', 'train/dfl_loss']:
    b_arr = np.array(base[key])
    w_arr = np.array(wiou[key])
    b_roll = np.array([np.nanstd(b_arr[i:i+5]) for i in range(len(b_arr)-4)])
    w_roll = np.array([np.nanstd(w_arr[i:i+5]) for i in range(len(w_arr)-4)])
    b_avg = np.nanmean(b_roll)
    w_avg = np.nanmean(w_roll)
    delta = (w_avg - b_avg) / b_avg * 100
    name = key.replace('train/', '')
    print(f"  {name:<20} {b_avg:>26.6f} {w_avg:>26.6f} {delta:>+7.1f}%")
