#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import cv2
import numpy as np
import glob
import os

# ==========================================
# 专家配置区：已根据提供的物理标定板照片绝对对齐
# ==========================================
# 1. 棋盘格的物理方块数量 (X方向列数, Y方向行数)
SQUARES_X = 12 
SQUARES_Y = 9  

# 2. 物理尺寸（单位：米）。绝对忠实于照片底部的出厂参数
SQUARE_LENGTH = 0.015    # 15 mm 黑色方块边长
MARKER_LENGTH = 0.01125  # 11.25 mm ArUco 二维码边长 

# 3. 图像绝对路径 
IMAGE_DIR = '/root/bolt_work/ruierman_ws/calibration_images/*.png'

# 4. ArUco 字典类型 
ARUCO_DICT = cv2.aruco.DICT_5X5_250

def calibrate_charuco():
    print("[专家系统] 正在基于物理实体参数初始化 ChArUco 标定板...")
    
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
    
    # 针对亚像素角点优化的参数调整
    detectorParams = cv2.aruco.DetectorParameters()
    detectorParams.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    # 【专家终极重构】：完全摒弃旧版 API，启用一体化的现代 CharucoDetector
    # 注意：必须将 detectorParams 传进去，否则亚像素精度优化会失效！
    charucoParams = cv2.aruco.CharucoParameters()
    charuco_detector = cv2.aruco.CharucoDetector(board, charucoParams, detectorParams)

    all_charuco_corners = []
    all_charuco_ids = []
    
    images = glob.glob(IMAGE_DIR)
    if not images:
        raise ValueError(f"[致命错误] 未在指定路径 {IMAGE_DIR} 找到任何图像！")
    
    print(f"[专家系统] 共找到 {len(images)} 张图像，开始严苛的特征提取过程...")
    image_size = None

    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1] 

        # 1. & 2. 【核心进化】：一步到位同时完成 Marker 检测与角点插值提取
        charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)
        
        if charuco_ids is not None and len(charuco_ids) > 6:
            all_charuco_corners.append(charuco_corners)
            all_charuco_ids.append(charuco_ids)
        else:
            print(f"[警告] 图像 {os.path.basename(fname)} 角点不足或未检测到，已作为劣质数据被系统无情剔除。")

    cv2.destroyAllWindows()

    if len(all_charuco_corners) < 10:
        raise RuntimeError(f"[致命错误] 有效标定图像仅剩 {len(all_charuco_corners)} 张，远低于 10 张的及格线，请重新采集！")

    print("[专家系统] 特征提取完成，启动非线性优化求解内参矩阵...")

    # 3. 【防断代双保险】：应对高版本 OpenCV Python 绑定缺失标定函数的玄学 Bug
    try:
        # 首选专属标定函数
        retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
            charucoCorners=all_charuco_corners,
            charucoIds=all_charuco_ids,
            board=board,
            imageSize=image_size,
            cameraMatrix=None,
            distCoeffs=None
        )
    except AttributeError:
        print("[专家系统] 拦截到 calibrateCameraCharuco 在当前 Python 绑定中缺失，立刻降级至原生 3D-2D 匹配解算引擎...")
        all_obj_points = []
        all_img_points = []
        for corners, ids in zip(all_charuco_corners, all_charuco_ids):
            # 将 2D 角点反向匹配到标定板的 3D 物理坐标
            obj_pts, img_pts = board.matchImagePoints(corners, ids)
            if obj_pts is not None and len(obj_pts) > 6:
                all_obj_points.append(obj_pts)
                all_img_points.append(img_pts)
                
        # 使用传统的高精度相机标定核心算法
        retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.calibrateCamera(
            all_obj_points, all_img_points, image_size, None, None
        )

    # ==========================================
    # 专家审计：严苛审查重投影误差
    # ==========================================
    print("\n" + "="*50)
    print("【相机标定审计报告】")
    print("="*50)
    print(f"-> 综合重投影误差 (Reprojection Error): {retval:.5f} 像素")
    
    if retval > 0.5:
         print("[!!! 红色警报 !!!] 误差超过 0.5 像素！这意味着你的像素在三维空间中发生了不可接受的漂移。强烈建议：")
         print("  1. 检查标定板是否贴在绝对刚性的平面上。")
         print("  2. 检查是否有失焦或运动模糊的废片混入。")
    elif retval <= 0.2:
         print("[专家赞许] 误差控制在优秀范围内，可以用于高精度机械臂视觉伺服。")
    else:
         print("[提示] 误差处于勉强可用区间，但在进行微小螺栓识别时需保持警惕。")

    print("\n-> 内参矩阵 K:\n", cameraMatrix)
    print("\n-> 畸变系数 D:\n", distCoeffs)

    # 4. 固化成果：保存到文件，供后续使用
    save_path = "d435i_1280x720_intri.npz"
    np.savez(save_path, cameraMatrix=cameraMatrix, distCoeffs=distCoeffs, error=retval)
    print(f"\n[执行完毕] 标定参数已序列化保存至: {os.path.abspath(save_path)}")
    print("="*50)

if __name__ == '__main__':
    calibrate_charuco()
