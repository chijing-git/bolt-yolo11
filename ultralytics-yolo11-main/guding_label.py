# 这个脚本的作用是将 LabelMe 标注工具生成的 JSON 文件中的标注框绘制在对应的图片上，并保存带有标注框的新图片。
# 它会自动扫描指定的图片和 JSON 文件夹，找到匹配的图片和 JSON 文件，提取标注信息，并使用 OpenCV 在图片上绘制矩形框和标签文本。
# 使用前请务必修改 IMAGE_DIR、JSON_DIR 和 OUTPUT_DIR 以适配你的具体文件结构。输出的图片会保存在 OUTPUT_DIR 文件夹中，文件名会以 "labeled_" 开头以示区分。
import cv2
import json
import numpy as np
import os

# --- 配置区域 (请确保路径正确) ---
IMAGE_DIR = r"E:/xwechat_files/wxid_e16798i193qw22_032d/msg/file/2026-02/2222/2222/安息香" 
JSON_DIR = r"E:/xwechat_files/wxid_e16798i193qw22_032d/msg/file/2026-02/2222/2222/安息香"
OUTPUT_DIR = r"E:/xwechat_files/wxid_e16798i193qw22_032d/msg/file/2026-02/2222/2222/安息香/output_with_boxes"

COLORS = [
    (0, 255, 0),   # 亮绿
    (0, 255, 255), # 青色
    (0, 165, 255), # 橙色
    (255, 0, 255), # 紫色
    (0, 0, 255)    # 红色
]

def draw_boxes_on_image(image_path, json_path, output_path):
    # 1. 支持中文路径读取
    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取图片异常: {e}")
        return

    if img is None:
        print(f"错误：无法读取图片内容: {image_path}")
        return

    # 2. 读取 JSON 标注文件
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        # 如果找不到对应的 JSON，我们就跳过这张图，不打印错误以免干扰
        return

    label_color_map = {}
    color_index = 0

    # 3. 遍历标注信息
    for shape in data.get('shapes', []):
        label = shape.get('label', 'unknown')
        points = shape.get('points', [])

        # --- 核心改进：适配多点矩形 ---
        if not points or len(points) < 2:
            continue
            
        # 提取所有点的 X 和 Y 坐标
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        
        # 计算矩形的四个边界边界
        left = int(min(x_coords))
        top = int(min(y_coords))
        right = int(max(x_coords))
        bottom = int(max(y_coords))

        # 分配颜色
        if label not in label_color_map:
            label_color_map[label] = COLORS[color_index % len(COLORS)]
            color_index += 1
        color = label_color_map[label]

        # 4. 像 YOLO 标注一样“焊”在图片上
        cv2.rectangle(img, (left, top), (right, bottom), color, 2)

        # 绘制标签文本背景
        text = f"{label}"
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        tw, th = text_size
        cv2.rectangle(img, (left, top - th - 5), (left + tw, top), color, -1)
        cv2.putText(img, text, (left, top - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # 5. 支持中文路径保存
    try:
        ext = os.path.splitext(output_path)[1]
        res, img_encode = cv2.imencode(ext, img)
        if res:
            img_encode.tofile(output_path)
            print(f"标注成功并保存：{os.path.basename(output_path)}")
    except Exception as e:
        print(f"保存失败: {e}")

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    files = os.listdir(IMAGE_DIR)
    for img_file in files:
        if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
            image_path = os.path.join(IMAGE_DIR, img_file)
            json_file = os.path.splitext(img_file)[0] + ".json"
            json_path = os.path.join(JSON_DIR, json_file)
            output_path = os.path.join(OUTPUT_DIR, f"labeled_{img_file}")

            draw_boxes_on_image(image_path, json_path, output_path)

    print("\n所有图片处理完毕！请检查 output_with_boxes 文件夹。")