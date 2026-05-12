#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import csv
import glob

# ==========================================
# 专家硬核配置区：绝对物理基准继承
# ==========================================
SQUARES_X = 12
SQUARES_Y = 9
SQUARE_LENGTH = 0.015    # 15 mm
MARKER_LENGTH = 0.01125  # 11.25 mm

# 数据集与内参路径
DATA_DIR = "/root/bolt_work/ruierman_ws/handeye_data"
CSV_PATH = os.path.join(DATA_DIR, "robot_poses.csv")
INTRI_PATH = "/root/bolt_work/ruierman_ws/d435i_1280x720_intri.npz"

def quat2mat(qx, qy, qz, qw):
    """专家级底层轮子：将四元数严密转化为 3x3 旋转矩阵，不依赖任何外部 ROS 库"""
    R = np.zeros((3, 3))
    R[0, 0] = 1.0 - 2.0*(qy**2 + qz**2)
    R[0, 1] = 2.0*(qx*qy - qz*qw)
    R[0, 2] = 2.0*(qx*qz + qy*qw)
    R[1, 0] = 2.0*(qx*qy + qz*qw)
    R[1, 1] = 1.0 - 2.0*(qx**2 + qz**2)
    R[1, 2] = 2.0*(qy*qz - qx*qw)
    R[2, 0] = 2.0*(qx*qz - qy*qw)
    R[2, 1] = 2.0*(qy*qz + qx*qw)
    R[2, 2] = 1.0 - 2.0*(qx**2 + qy**2)
    return R

def solve_handeye():
    print("[专家系统] 正在唤醒手眼标定解算引擎，导入绝对基准...")
    
    if not os.path.exists(INTRI_PATH):
        raise FileNotFoundError(f"[致命错误] 找不到内参文件 {INTRI_PATH}！那是相机的灵魂，必须先完成内参标定！")
        
    intri_data = np.load(INTRI_PATH)
    K = intri_data['cameraMatrix']
    D = intri_data['distCoeffs']
    print(f"[专家系统] 成功继承神级内参矩阵 (重投影误差: {intri_data['error']:.5f} 像素)")

    # 初始化 OpenCV 4.12.0 现代 ChArUco 探测器
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
    detectorParams = cv2.aruco.DetectorParameters()
    detectorParams.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    charucoParams = cv2.aruco.CharucoParameters()
    charuco_detector = cv2.aruco.CharucoDetector(board, charucoParams, detectorParams)

    # 准备承载 AX=XB 数据的四大核心张量
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []

    # 严密读取位姿账本
    pose_dict = {}
    with open(CSV_PATH, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pose_dict[row['image_name']] = row

    print(f"[专家系统] 账本读取完毕，共核对 {len(pose_dict)} 条机械臂位姿记录。")
    print("[专家系统] 开始执行 2D 像素到 3D 空间的 solvePnP 绝对位姿估计...")

    valid_count = 0
    for img_name, pose in pose_dict.items():
        img_path = os.path.join(DATA_DIR, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[警告] 图像 {img_name} 物理文件丢失或损坏，已剔除。")
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 提取亚像素角点
        charuco_corners, charuco_ids, _, _ = charuco_detector.detectBoard(gray)
        
        if charuco_ids is not None and len(charuco_ids) >= 6:
            # 专家级 3D-2D 匹配解算
            obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
            # 使用高精度的 PnP 算法求解相机看到标定板的位姿
            success, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D)
            
            if success:
                # 记录 B 矩阵成分 (相机到标定板)
                R_cam, _ = cv2.Rodrigues(rvec)
                R_target2cam.append(R_cam)
                t_target2cam.append(tvec)
                
                # 记录 A 矩阵成分 (法兰末端到基座)
                tx, ty, tz = float(pose['tx']), float(pose['ty']), float(pose['tz'])
                qx, qy, qz, qw = float(pose['qx']), float(pose['qy']), float(pose['qz']), float(pose['qw'])
                
                R_base = quat2mat(qx, qy, qz, qw)
                t_base = np.array([[tx], [ty], [tz]])
                
                R_gripper2base.append(R_base)
                t_gripper2base.append(t_base)
                
                valid_count += 1
            else:
                print(f"[警告] {img_name} solvePnP 奇异矩阵无解，已剔除。")
        else:
            print(f"[警告] {img_name} 角点提取数量不足 ({0 if charuco_ids is None else len(charuco_ids)} 个)，已作为劣质数据剔除。")

    if valid_count < 10:
        raise RuntimeError(f"[致命错误] 最终成功通过 3D 匹配的有效数据对仅剩 {valid_count} 组！系统拒绝在数据贫乏的情况下输出劣质转换矩阵。")

    print(f"\n[专家系统] 数据对齐完毕，有效矩阵对：{valid_count} 组。")
    print("[专家系统] 启动极高精度的 Tsai-Lenz $AX=XB$ 非线性求解器...")

    # 执行 OpenCV 工业级眼在手上手眼标定算法
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base, t_gripper2base, 
        R_target2cam, t_target2cam, 
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    print("\n" + "="*60)
    print("【手眼标定最终审计报告 (Eye-in-Hand)】")
    print("="*60)
    
    # 提取物理平移向量 (单位：米) -> 转化为毫米以便人类直观理解
    tx_mm = t_cam2gripper[0][0] * 1000
    ty_mm = t_cam2gripper[1][0] * 1000
    tz_mm = t_cam2gripper[2][0] * 1000
    
    print(f"-> 相机光学中心相对机械臂第六轴 (link6) 的物理偏移量 (X, Y, Z):")
    print(f"   X 轴偏移: {tx_mm:8.3f} mm")
    print(f"   Y 轴偏移: {ty_mm:8.3f} mm")
    print(f"   Z 轴偏移: {tz_mm:8.3f} mm  <-- [专家注] 这通常非常接近你的连接件高度！")
    
    print("\n-> 相机相对第六轴的 3x3 旋转矩阵 R:")
    print(R_cam2gripper)

    # 拼装为 4x4 齐次变换矩阵
    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.reshape(3)
    
    save_path = "/root/bolt_work/ruierman_ws/handeye_T_cam2gripper.npy"
    np.save(save_path, T_cam2gripper)
    print(f"\n[神功大成] 4x4 最终变换矩阵已序列化保存至: {save_path}")
    print("机械臂终于知道了相机的精确位置！")
    print("="*60)

if __name__ == '__main__':
    solve_handeye()
