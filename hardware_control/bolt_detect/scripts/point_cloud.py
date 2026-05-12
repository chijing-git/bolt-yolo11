#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2

def capture_and_visualize_roi():
    # 1. 配置 RealSense 管道
    pipeline = rs.pipeline()
    config = rs.config()
    
    # 启用彩色和深度流 (分辨率根据你的相机型号可微调)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    # 启动相机
    print("正在启动 RealSense 相机...")
    profile = pipeline.start(config)
    
    # 创建对齐对象：将深度图对齐到彩色图（非常关键，否则 BBox 坐标对不上）
    align_to = rs.stream.color
    align = rs.align(align_to)

    try:
        # 抛弃前几帧，让相机的自动曝光稳定下来
        for _ in range(10):
            pipeline.wait_for_frames()

        print("获取对齐后的图像帧...")
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            raise RuntimeError("无法获取深度或彩色帧")

        # 将图像转换为 numpy 数组
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # ---------------------------------------------------------
        # 2. 模拟 YOLO 介入：定义 Bounding Box
        # 假设 YOLO 检测到螺栓在图像的这个区域 [x_min, y_min, x_max, y_max]
        # 在实际代码中，这里替换为你的 YOLO 输出变量
        # ---------------------------------------------------------
        bbox = [300, 200, 340, 240] 
        xmin, ymin, xmax, ymax = bbox
        
        # 为了严谨，在彩色图上画个框展示一下
        cv2.rectangle(color_image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.imshow("YOLO 2D Bounding Box", color_image)
        cv2.waitKey(1)

        # 3. 核心步骤：只提取 BBox 内部的深度和颜色数据
        roi_depth = depth_image[ymin:ymax, xmin:xmax]
        roi_color = color_image[ymin:ymax, xmin:xmax]
        
        # 获取相机内参 (用于将 2.5D 像素转换为 3D 坐标)
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        # 4. 手动将 ROI 转换为 3D 点云 (去除深度为 0 的无效噪点)
        points = []
        colors = []
        
        for v in range(roi_depth.shape[0]):
            for u in range(roi_depth.shape[1]):
                z = roi_depth[v, u] * depth_frame.get_units() # 转换为真实物理米数
                if z == 0 or z > 1.0: # 过滤无效点或太远的点 (比如超过1米)
                    continue
                
                # 像素坐标还原为真实世界坐标系中的 x, y
                x = (u + xmin - intrinsics.ppx) * z / intrinsics.fx
                y = (v + ymin - intrinsics.ppy) * z / intrinsics.fy
                
                points.append([x, y, z])
                # Open3D 的颜色需要归一化到 [0, 1]，且注意 OpenCV 是 BGR，Open3D 需要 RGB
                b, g, r = roi_color[v, u]
                colors.append([r/255.0, g/255.0, b/255.0])

        if not points:
            print("警告：Bounding Box 区域内没有有效的深度数据！请检查反光或距离。")
            return

        # 5. 使用 Open3D 构建并可视化点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(points))
        pcd.colors = o3d.utility.Vector3dVector(np.array(colors))

        # 估算法向量 (为后续的姿态估计做准备)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
        
        print(f"成功提取了 {len(points)} 个局部 3D 点。")
        print("正在打开 Open3D 可视化窗口 (鼠标左键旋转，右键平移，滚轮缩放)...")
        
        
        
        # 渲染显示，点云和坐标系
        o3d.visualization.draw_geometries([pcd, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)])

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_and_visualize_roi()
