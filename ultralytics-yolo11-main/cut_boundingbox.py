# 这个脚本的作用是根据 YOLO 格式的标签文件，从对应的图片中裁剪出标注的目标，并将裁剪后的目标保存到指定目录中。
# 它支持中文路径，能够自动处理标签文件中的坐标信息，并保持裁剪后的目标图像的比例缩放。使用前请务必修改 img_path、label_path 和 output_path 以适配你的具体文件结构。
import cv2
import os
import numpy as np

def crop_objects_from_yolo(img_dir, label_dir, save_dir, target_size=640):
    """
    根据YOLO标签裁剪目标并保存，支持中文路径，保持比例缩放
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 获取所有图片文件
    img_list = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"找到 {len(img_list)} 张图片，开始处理...")

    for img_name in img_list:
        name_without_ext = os.path.splitext(img_name)[0]
        label_path = os.path.join(label_dir, name_without_ext + ".txt")
        img_path = os.path.join(img_dir, img_name)

        if not os.path.exists(label_path):
            continue

        # --- 改进点：使用 numpy 读取支持中文路径 ---
        try:
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"跳过：无法读取图片 (路径可能损坏): {img_path}")
                continue
        except Exception as e:
            print(f"读取出错 {img_name}: {e}")
            continue

        h, w, _ = img.shape

        # 读取YOLO标签
        with open(label_path, 'r') as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            data = line.strip().split()
            if len(data) < 5: continue
            
            cls_id = data[0]
            x_c, y_c, b_w, b_h = map(float, data[1:5])
            
            # 还原像素坐标
            x1 = int((x_c - b_w/2) * w)
            y1 = int((y_c - b_h/2) * h)
            x2 = int((x_c + b_w/2) * w)
            y2 = int((y_c + b_h/2) * h)

            # 防止越界
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            # 裁剪目标
            crop_img = img[y1:y2, x1:x2]
            if crop_img.size == 0: continue

            # --- 保持比例的填充缩放 (Letterbox) ---
            cw, ch = x2 - x1, y2 - y1
            max_side = max(cw, ch)
            top = (max_side - ch) // 2
            bottom = (max_side - ch + 1) // 2
            left = (max_side - cw) // 2
            right = (max_side - cw + 1) // 2
            
            square_img = cv2.copyMakeBorder(crop_img, top, bottom, left, right, 
                                            cv2.BORDER_CONSTANT, value=[0, 0, 0])
            
            final_img = cv2.resize(square_img, (target_size, target_size))

            # --- 改进点：使用 numpy 保存支持中文路径 ---
            save_name = f"{name_without_ext}_obj{i}.jpg"
            save_path = os.path.join(save_dir, save_name)
            try:
                is_success, im_buf = cv2.imencode(".jpg", final_img)
                if is_success:
                    im_buf.tofile(save_path)
                    print(f"成功保存: {save_name}")
            except Exception as e:
                print(f"保存失败 {save_name}: {e}")

# --- 请修改以下路径 ---
# 建议使用正斜杠 / 或者在字符串前加 r 防止转义
img_path = r"C:/Users/尺泾/Desktop/dataset/datasets_1207demo/images/val"
label_path = r"C:/Users/尺泾/Desktop/dataset/datasets_1207demo/labels/val"
output_path = r"C:/Users/尺泾/Desktop/dataset/cut_boundingbox"

crop_objects_from_yolo(img_path, label_path, output_path)