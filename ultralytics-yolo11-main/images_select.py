import cv2
import os
import shutil

# ================= 专家配置区 =================
input_folder = r"E:\yolo_picture\roboflow\bolt.yolov11 (2)\train\images"  # 你的原始图片和txt所在文件夹
output_folder = r"E:\yolo_picture\roboflow\images_select"      # 你想存放挑选结果的文件夹
# ===============================================

MAX_WIDTH = 1280   # 屏幕显示的最大限制宽度
MAX_HEIGHT = 720   # 屏幕显示的最大限制高度
# ===============================================

os.makedirs(output_folder, exist_ok=True)
images = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]

print("专家阅片模式 V2.1 (防拉伸修正版)启动：[D]选中并保存, [A]跳过, [Q]退出")

for img_name in images:
    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue
        
    img_h, img_w = img.shape[:2]
    display_img = img.copy()
    
    txt_name = os.path.splitext(img_name)[0] + '.txt'
    txt_path = os.path.join(input_folder, txt_name)
    
    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = parts[0]
                    cx, cy, w, h = map(float, parts[1:5])
                    
                    x1 = int((cx - w / 2) * img_w)
                    y1 = int((cy - h / 2) * img_h)
                    x2 = int((cx + w / 2) * img_w)
                    y2 = int((cy + h / 2) * img_h)
                    
                    cv2.rectangle(display_img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(display_img, f"cls:{class_id}", (x1, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # 【核心修正】：计算等比例缩放系数
    # 找到宽度和高度中缩放限制最严苛的那一个，作为统一缩放标准
    scale = min(MAX_WIDTH / img_w, MAX_HEIGHT / img_h)
    new_w = int(img_w * scale)
    new_h = int(img_h * scale)
    
    # 针对显示图像进行高精度的等比例缩放 (INTER_AREA 适合缩小图像)
    display_resized = cv2.resize(display_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 取消强制拉伸的窗口指令，直接展示完美缩放后的图像
    cv2.imshow('Expert Review with Boxes', display_resized)
    
    key = cv2.waitKey(0) & 0xFF
    
    if key == ord('q'):
        print("阅片终止。")
        break
    elif key == ord('d'):
        shutil.copy(img_path, os.path.join(output_folder, img_name))
        if os.path.exists(txt_path):
            shutil.copy(txt_path, os.path.join(output_folder, txt_name))
        print(f"已提取并保存原始数据: {img_name}")
    elif key == ord('a'):
        continue

cv2.destroyAllWindows()