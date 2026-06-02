import csv

def read_best(path):
    best_box, best_mask = {}, {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            b50 = float(row.get('metrics/mAP50(B)', 0) or 0)
            m50 = float(row.get('metrics/mAP50(M)', 0) or 0)
            if b50 > best_box.get('mAP50', 0):
                best_box = {'epoch': int(row['epoch']),
                           'P': float(row['metrics/precision(B)']),
                           'R': float(row['metrics/recall(B)']),
                           'mAP50': b50,
                           'mAP50-95': float(row['metrics/mAP50-95(B)'])}
            if m50 > best_mask.get('mAP50', 0):
                best_mask = {'epoch': int(row['epoch']),
                            'P': float(row['metrics/precision(M)']),
                            'R': float(row['metrics/recall(M)']),
                            'mAP50': m50,
                            'mAP50-95': float(row['metrics/mAP50-95(M)'])}
    return best_box, best_mask

base_box, base_mask = read_best(
    r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_baseline_aug_640\results.csv')
wiou_box, wiou_mask = read_best(
    r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_aug_640\results.csv')

print('=' * 80)
print('            Baseline CIoU (batch=24)  vs  WIoU v3 (batch=24)')
print('=' * 80)
print()
print(f"{'Metric':<22} {'Baseline CIoU':>16} {'WIoU v3':>16} {'Delta':>16}")
print('-' * 72)
print(f" Best Epoch              {base_box['epoch']:>16} {wiou_box['epoch']:>16}")
print()

for section, base, wiou in [('Box', base_box, wiou_box), ('Mask', base_mask, wiou_mask)]:
    print(f'[{section}]')
    for k in ['P', 'R', 'mAP50', 'mAP50-95']:
        b, w = base[k], wiou[k]
        d = w - b
        s = f'{d:+.4f}' if abs(d) < 0.001 else f'{d:+.4f}'
        print(f'  {k:<20} {b:>16.4f} {w:>16.4f} {s:>16}')
    print()

