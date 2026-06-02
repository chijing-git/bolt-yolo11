"""
 convert_json_to_seg_txt.py — JSON标注转YOLO分割标签（Polygon格式）

 ▸ 功能概述：
   读取 LabelMe/LabelImg 等工具导出的 .json 标注文件，将其中的 polygon 分割
   标注转换为 YOLO seg 格式的 .txt 标签文件。

 ▸ 输入：images/ 目录下的 .json 文件（与图片在同一目录）
 ▸ 输出：seg_labels/ 目录下的同名 .txt 文件

 ▸ YOLO seg 标签格式（一行一个实例）：
   class_id x1 y1 x2 y2 x3 y3 ...  (所有坐标归一化到 [0, 1])

 ▸ 四类螺栓类别映射：
   0: hex_bolt      六角螺栓
   1: socket_bolt    内六角螺栓
   2: flange_bolt    法兰面螺栓
   3: crosshead_bolt 十字槽螺栓

 ▸ 执行方式：
   python convert_json_to_seg_txt.py

 ▸ 运行顺序（整体数据流水线）：
   ① convert_json_to_seg_txt.py  → JSON → YOLO seg txt
   ② count_classes.py            → 统计各类别实例数
   ③ split_seg.py                → 划分 train/val
   ④ images_albumentations_seg.py → 离线增强（仅 train）
   ⑤ train_yolo11n_seg.py        → 模型训练

 ▸ 依赖：Python 3.8+，标准库 json/os/glob
"""

import json
import os
import glob

# 输入包含 .json 文件的文件夹路径（和图片在同一目录）
json_dir = os.path.join(os.path.dirname(__file__), "images")

# 输出 seg_labels 文件夹（和 images 同级）
output_dir = os.path.join(os.path.dirname(__file__), "seg_labels")
os.makedirs(output_dir, exist_ok=True)

# 固定类别顺序（对应 YOLO class id）
classes = ["hex_bolt", "socket_bolt", "flange_bolt", "crosshead_bolt"]

json_files = glob.glob(os.path.join(json_dir, "*.json"))
print(f"检测到 {len(json_files)} 个 JSON 文件")
print(f"标签类别 ({len(classes)}): {classes}")

def convert_to_seg(img_size, points):
    """将像素坐标转换为 YOLO 归一化坐标 (0-1)"""
    dw = 1.0 / img_size[0]
    dh = 1.0 / img_size[1]
    yolo_points = []
    for point in points:
        x = point[0] * dw
        y = point[1] * dh
        x = max(0, min(1, x))
        y = max(0, min(1, y))
        yolo_points.append(f"{x:.6f} {y:.6f}")
    return " ".join(yolo_points)

converted_count = 0
empty_count = 0

for json_file in json_files:
    base_name = os.path.splitext(os.path.basename(json_file))[0]
    txt_name = os.path.join(output_dir, base_name + ".txt")

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    img_w = data['imageWidth']
    img_h = data['imageHeight']

    lines = []
    for shape in data['shapes']:
        label = shape['label']
        if label not in classes:
            continue
        cls_id = classes.index(label)
        points = shape['points']
        points_str = convert_to_seg((img_w, img_h), points)
        lines.append(f"{cls_id} {points_str}")

    with open(txt_name, 'w', encoding='utf-8') as f:
        if lines:
            f.write('\n'.join(lines))
            converted_count += 1
        else:
            # 生成空文件，防止训练报错
            empty_count += 1

print(f"\n转换完成！")
print(f"  有标签的 TXT 文件: {converted_count}")
print(f"  空 TXT 文件（无标签）: {empty_count}")
print(f"  输出目录: {output_dir}")
print(f"\n类别映射 (用于 data.yaml):")
for i, cls in enumerate(classes):
    print(f"  {i}: {cls}")