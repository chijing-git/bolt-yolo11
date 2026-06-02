"""
 count_classes.py — 统计分割标签中四类螺栓的实例数（含不均衡比分析）

 ▸ 功能概述：
   遍历 dataset_clean/labels/ 目录下的所有 YOLO seg .txt 标签文件，
   按类别统计实例（instance）数量、占比，并计算最大/最小类比的不均衡比。

 ▸ 输入：E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean\labels
          （YOLO seg 格式 .txt 文件）
 ▸ 输出：控制台打印统计表格 + 不均衡分析

 ▸ 四类螺栓类别映射：
   0: hex_bolt      六角螺栓
   1: socket_bolt    内六角螺栓
   2: flange_bolt    法兰面螺栓
   3: crosshead_bolt 十字槽螺栓

 ▸ 执行方式：
   python count_classes.py

 ▸ 运行顺序（整体数据流水线）：
   ① convert_json_to_seg_txt.py  → JSON → YOLO seg txt
   ② count_classes.py            → 统计各类别实例数（本脚本）
   ③ split_seg.py                → 划分 train/val
   ④ images_albumentations_seg.py → 离线增强（仅 train）
   ⑤ train_yolo11n_seg.py        → 模型训练

 ▸ 当前统计结果 (2026-05-21)：
   标签文件数: 647    总实例数: 1,984
   hex_bolt:      605 (30.5%)
   socket_bolt:   861 (43.4%)
   flange_bolt:   341 (17.2%)
   crosshead_bolt: 177 ( 8.9%)
   不均衡比: 4.9:1 (socket_bolt : crosshead_bolt)

 ▸ 依赖：Python 3.8+，标准库 os/collections
"""
import os
from collections import Counter

LABELS_DIR = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\processed_output_0516\dataset_clean\labels"

CLASS_NAMES = {
    0: "hex_bolt",
    1: "socket_bolt",
    2: "flange_bolt",
    3: "crosshead_bolt",
}

def main():
    counter = Counter()
    file_count = 0

    for fname in sorted(os.listdir(LABELS_DIR)):
        if not fname.endswith(".txt"):
            continue
        fpath = os.path.join(LABELS_DIR, fname)
        with open(fpath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                cls_id = int(parts[0])
                counter[cls_id] += 1
        file_count += 1

    total_instances = sum(counter.values())
    print("=" * 60)
    print(f"  标签文件数: {file_count}")
    print(f"  总实例数:   {total_instances}")
    print("=" * 60)
    print(f"  {'类别ID':<8} {'类别名':<16} {'实例数':<8} {'占比':<10}")
    print("-" * 60)
    for cls_id in sorted(counter.keys()):
        name = CLASS_NAMES.get(cls_id, f"unknown_{cls_id}")
        count = counter[cls_id]
        pct = count / total_instances * 100 if total_instances > 0 else 0
        print(f"  {cls_id:<8} {name:<16} {count:<8} {pct:<10.2f}%")
    print("=" * 60)

    # 找出最大最小值
    if counter:
        min_cls = min(counter, key=counter.get)
        max_cls = max(counter, key=counter.get)
        imbalance_ratio = counter[max_cls] / counter[min_cls] if counter[min_cls] > 0 else float('inf')
        print(f"\n  最多: {CLASS_NAMES[max_cls]} ({counter[max_cls]} 个)")
        print(f"  最少: {CLASS_NAMES[min_cls]} ({counter[min_cls]} 个)")
        print(f"  不均衡比 (max/min): {imbalance_ratio:.1f}:1")
    print("=" * 60)

if __name__ == "__main__":
    main()