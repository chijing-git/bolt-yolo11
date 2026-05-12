#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import open3d as o3d
import numpy as np
import os
import glob

PAPER_PCD_DIR = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/paper_figures/'

search_pattern = os.path.join(PAPER_PCD_DIR, "bolt_customcalib_*.ply")
ply_files = glob.glob(search_pattern)

if not ply_files:
    print(f"[专家级报错] 在 {PAPER_PCD_DIR} 目录下没有找到任何点云！")
    exit(1)

latest_ply = max(ply_files, key=os.path.getctime)
meta_path = latest_ply.replace(".ply", ".txt")

print(f"正在读取【最新】的全彩点云快照: {latest_ply}")
pcd = o3d.io.read_point_cloud(latest_ply)

if pcd.is_empty():
    print("读取失败，点云为空。")
    exit(1)

elements_to_draw = [pcd]

if os.path.exists(meta_path):
    print(f"读取到配套元数据: {meta_path}，正在利用四元数构建绝对姿态...")
    with open(meta_path, "r") as f:
        lines = f.readlines()
        center = np.array([float(x) for x in lines[0].strip().split(",")])
        q_cam = [float(x) for x in lines[1].strip().split(",")] # 读入四元数
    
    # Open3D 期待的四元数格式是 [w, x, y, z]，而 ROS 存的是 [x, y, z, w]
    rot_mat = pcd.get_rotation_matrix_from_quaternion(np.array([q_cam[3], q_cam[0], q_cam[1], q_cam[2]]))
    
    # 创建红绿蓝坐标轴
    local_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.04)
    local_frame.rotate(rot_mat, center=(0, 0, 0))
    local_frame.translate(center)
    elements_to_draw.append(local_frame)
    
    print("\n[绝对姿态验证指南]:")
    print("  - 红色轴 (X): 偏航角检测轴 (已与底座坐标系彻底脱钩，只忠于螺栓特征)")
    print("  - 蓝色轴 (Z): 螺栓法向 (Normal)")
else:
    print("\n[警告] 未找到配套的 .txt 文件。")

o3d.visualization.draw_geometries(elements_to_draw, 
                                  window_name="科研级：物理四元数姿态验证",
                                  width=1280, height=720,
                                  point_show_normal=False)
