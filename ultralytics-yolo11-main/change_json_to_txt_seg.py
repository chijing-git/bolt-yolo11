import json
import os
import glob
from tqdm import tqdm

#将xanylabeling标注的json文件转换为yolov11-seg格式的txt文件

# ==================== 1. 修改这里 ====================
# 输入包含 .json 和 .jpg/.png 的文件夹路径
json_dir = "C:/Users/尺泾/Desktop/dataset/datasets_1217_demo/images" 

# 你的标签名称（顺序非常重要！对应训练时的 class id）
# 例如: classes = ["circle", "hexagon"]
classes = ["out_hex", "inner_hex"] 
# ====================================================

def convert_to_seg(img_size, points):
    """
    将像素坐标转换为 YOLO 所需的归一化坐标 (0-1)
    img_size: (width, height)
    points: [[x1, y1], [x2, y2], ...]
    """
    dw = 1. / img_size[0]
    dh = 1. / img_size[1]
    
    yolo_points = []
    for point in points:
        x = point[0] * dw
        y = point[1] * dh
        # 限制在 0-1 之间，防止越界
        x = max(0, min(1, x))
        y = max(0, min(1, y))
        yolo_points.append(f"{x:.6f} {y:.6f}")
        
    return " ".join(yolo_points)

def main():
    json_files = glob.glob(os.path.join(json_dir, "*.json"))
    print(f"检测到 {len(json_files)} 个 JSON 文件，准备转换为 YOLOv11-Seg 格式...")

    for json_file in tqdm(json_files):
        txt_name = json_file.replace(".json", ".txt")
        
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

            # YOLOv11 Seg 格式: <class-index> <x1> <y1> <x2> <y2> ... <xn> <yn>
            points_str = convert_to_seg((img_w, img_h), points)
            lines.append(f"{cls_id} {points_str}")

        # 写入 txt，如果没有标签则生成空文件（防止训练报错）
        with open(txt_name, 'w', encoding='utf-8') as f:
            if lines:
                f.write('\n'.join(lines))
            else:
                pass 

    print("转换完成！请检查文件夹下的 .txt 文件。")

if __name__ == "__main__":
    main()