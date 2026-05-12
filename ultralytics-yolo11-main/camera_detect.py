# 这个脚本的作用是使用 Ultralytics YOLO 模型结合 Intel RealSense 摄像头进行实时目标检测和深度测量。
# 它会从摄像头获取 RGB 和深度数据，使用 YOLO 模型对 RGB 图像进行目标检测，并在检测框上显示目标的深度信息（单位：米）。你需要修改模型路径和摄像头配置以适配你的具体需求。
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

# 加载训练好的 YOLOv11 模型
model = YOLO("E:\yolov11_code\ultralytics-8.3.39\runs\pose_0311\pose\bolt_7kpts_realsense_fusion_03112\weights\best.pt")

# 初始化 RealSense
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # RGB 流
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)    # 深度流
pipeline.start(config)

# 创建颜色映射器，用于深度显示（可选）
colorizer = rs.colorizer()

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        # 转成 numpy 数组
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(colorizer.colorize(depth_frame).get_data())

        # YOLO 推理
        results = model(color_image)
        annotated_image = results[0].plot()  # 带框的图像

        # 遍历每个检测框，计算目标中心的深度
        if results[0].boxes is not None:
            for box in results[0].boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                x_center = (x1 + x2) // 2
                y_center = (y1 + y2) // 2

                # 获取深度值（单位：米）
                distance = depth_frame.get_distance(x_center, y_center)
                cv2.putText(annotated_image, f"{distance:.2f}m", 
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                            0.6, (0, 0, 255), 2)

        # 显示结果
        cv2.imshow("YOLOv11 Detection", annotated_image)
        cv2.imshow("Depth Map", depth_image)  # 可选：显示深度图

        # 按 q 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
