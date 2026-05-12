#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped 
from std_msgs.msg import Bool 
import collections
import os
import csv
from datetime import datetime
import open3d as o3d 
import tf.transformations as tft 


# 2026-03-26

class BoltFinalPreciseNode:
    """
    终极高精螺栓 6D 姿态估计算法节点 (2D 实例特征引导 + 3D RANSAC 提纯)
    设计哲学：绝不信任原始深度传感器的边缘数据，通过形态学剥离视差陷阱，在绝对安全的纯净表面区域拟合物理法向。
    """
    def __init__(self):
        """
        初始化节点、模型与核心参数。
        注意：此处硬编码了内参路径和置信度，实际部署时应考虑移入 ROS 参数服务器。
        """
        rospy.init_node('bolt_final_precise_node', anonymous=False)
        self.bridge = CvBridge()
        
        # 模型与系统参数
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best.pt'
        self.CONF_THRES = 0.75          
        self.DEPTH_MIN = 0.10            # 物理截断：最近工作距离 10cm
        self.DEPTH_MAX = 0.85            # 物理截断：最远工作距离 85cm
        self.EXCLUSION_RADIUS = 30.0     # 像素排斥半径：防止同一螺栓被重复抓取
        self.CONSENSUS_RADIUS = 20.0     # 像素共识半径：用于多帧滤波的同一性判断
        self.MIN_CONSENSUS_COUNT = 3     # 时间序列共识：至少连续 3 帧稳定才输出
        
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "2D_Mask_Erosion_RANSAC_Quaternion" 
        
        # 状态机与缓存
        self.history_buffer = collections.deque(maxlen=15)
        self.processed_bolts = []
        self.is_ready_to_detect = True
        self.latest_color_frame = None
        self.latest_depth_image = None
        self.intrinsics = None
        self.latest_timestamp = None
        self.latest_frame_id = ""
        
        self.init_csv_logger()
        self.model = YOLO(self.MODEL_PATH).to("cuda")
        
        # ROS 通信管道
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo, self.info_callback)
        rospy.Subscriber('/arm/task_done', Bool, self.done_callback)
        self.pose_pub = rospy.Publisher("/bolt_detect/precise_pose", PoseStamped, queue_size=10)
        
        # 科研数据落盘目录
        self.PAPER_PCD_DIR = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/paper_figures/'
        if not os.path.exists(self.PAPER_PCD_DIR): os.makedirs(self.PAPER_PCD_DIR)
            
        rospy.loginfo(">>> [终极迭代版] 2D掩码腐蚀 + RANSAC绝对平法向 + 视差热力图监控 已启动...")

    def init_csv_logger(self):
        """
        初始化实验日志文件。
        目的：记录每一帧成功解析的物理位姿及方差，用于后续论文的数据支撑和精度评估。
        """
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Algorithm', 'Final_X_m', 'Final_Y_m', 'Final_Z_m', 'Normal_X', 'Normal_Y', 'Normal_Z', 'Std_X_m', 'Std_Y_m', 'Std_Z_m'])

    def log_experiment_data(self, consensus_pts, final_res):
        """
        写入多帧共识滤波后的最终物理数据。
        包含了 X, Y, Z 的标准差评估，用于衡量当前环境的深度传感器噪声水平。
        """
        try:
            pts_array = np.array(consensus_pts)
            std_dev = np.std(pts_array[:, :3], axis=0) 
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, self.CURRENT_ALGO, round(final_res[2], 4), round(final_res[3], 4), round(final_res[4], 4), round(final_res[5], 4), round(final_res[6], 4), round(final_res[7], 4), round(std_dev[0], 4), round(std_dev[1], 4), round(std_dev[2], 4)])
        except Exception as e: rospy.logerr(f"数据记录失败: {e}")

    def done_callback(self, msg):
        """
        机械臂任务完成回调。
        接收到 True 时，清空历史锁定记录，重新开放视觉检测，形成自动化闭环。
        """
        if msg.data:
            self.history_buffer.clear()
            self.processed_bolts = []
            self.is_ready_to_detect = True

    def depth_callback(self, msg): 
        """
        获取对齐后的深度图 (16-bit 毫米级)。
        警告：切勿盲目信任边缘像素，存在物理基线导致的视差错位。
        """
        self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        
    def image_callback(self, msg): 
        """获取 RGB 彩色图，并同步当前帧的时间戳与坐标系 ID。"""
        self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.latest_timestamp = msg.header.stamp
        self.latest_frame_id = msg.header.frame_id

    def info_callback(self, msg):
        """
        挂载相机内参。
        通过读取外部标定文件 (.npz) 而非 ROS 默认数据，以确保重投影到 3D 空间时的毫米级绝对精度。
        """
        if self.intrinsics is None:
            self.intrinsics = rs.intrinsics()
            self.intrinsics.width, self.intrinsics.height = msg.width, msg.height
            intri_path = '/root/bolt_work/ruierman_ws/d435i_1280x720_intri.npz'
            try:
                calib_data = np.load(intri_path)
                K, D = calib_data['cameraMatrix'], calib_data['distCoeffs'][0] 
                self.intrinsics.fx, self.intrinsics.fy = float(K[0, 0]), float(K[1, 1])
                self.intrinsics.ppx, self.intrinsics.ppy = float(K[0, 2]), float(K[1, 2])
                self.intrinsics.model = rs.distortion.brown_conrady 
                self.intrinsics.coeffs = [float(D[0]), float(D[1]), float(D[2]), float(D[3]), float(D[4])]
            except Exception as e:
                rospy.logerr(f"[致命错误] 内参挂载失败: {e}")
                exit(1)

    def refine_center_and_angle(self, img, x1, y1, x2, y2):
        """
        2D 视觉亚像素级修正 (提取中心点与偏航角)。
        原理：利用 CLAHE 压制金属高光，大津法+Canny提取六边形轮廓。
        亮点：使用 angle % 60 解决六角螺栓的旋转对称性盲区；利用图像矩 (Moments) 计算真实物理质心，避免 YOLO 框不居中的误差。
        """
        s = 2 
        if x2 - x1 <= 2*s or y2 - y1 <= 2*s: return None, None
        roi = img[y1+s:y2-s, x1+s:x2-s]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2,2))
        gray = clahe.apply(gray)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3)
        
        edges = cv2.Canny(thresh, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=10, minLineLength=5, maxLineGap=2)
        
        yaw_angle = None
        if lines is not None:
            angles = []
            for line in lines:
                lx1, ly1, lx2, ly2 = line[0]
                angle = np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1))
                angle = angle % 60
                angles.append(angle)
            if angles: yaw_angle = np.median(angles)
            
        M = cv2.moments(thresh)
        if M["m00"] != 0:
            cx_sub = x1 + s + M["m10"] / M["m00"]
            cy_sub = y1 + s + M["m01"] / M["m00"]
        else:
            cx_sub, cy_sub = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            
        return (int(cx_sub), int(cy_sub)), np.radians(yaw_angle) if yaw_angle is not None else None

    def run(self):
        """
        主控循环。
        执行流程：YOLO初筛 -> 2D掩码特征分离 -> 形态学剥离视差边缘 -> 3D RANSAC 平面拟合 -> 四元数升维通信。
        """
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None and self.intrinsics is not None and self.latest_depth_image is not None and self.latest_timestamp is not None:
                draw_img = self.latest_color_frame.copy()
                results = self.model(draw_img, verbose=False, conf=self.CONF_THRES)
                current_frame_stamp = self.latest_timestamp
                current_frame_id = self.latest_frame_id
                
                h, w = self.latest_depth_image.shape
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = box.conf[0].cpu().item() 
                    
                    cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(draw_img, f"Conf: {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    refined_center, yaw_rad = self.refine_center_and_angle(self.latest_color_frame, x1, y1, x2, y2)
                    
                    if refined_center is None or yaw_rad is None: 
                        cv2.putText(draw_img, "ANGLE LOSS!", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        continue 
                        
                    cx_b, cy_b = refined_center
                    
                    if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts): 
                        cv2.putText(draw_img, "IGNORED", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                        continue

                    # ==========================================
                    # 专家级手术区：2D掩码提取 -> 形态学剥离 -> 深度对齐
                    # ==========================================
                    roi_color_bbox = self.latest_color_frame[y1:y2, x1:x2]
                    roi_depth_bbox = self.latest_depth_image[y1:y2, x1:x2]
                    if roi_depth_bbox.size == 0 or roi_color_bbox.size == 0: continue
                    
                    # 1. 提取 2D 螺栓头表面 Mask (利用 CLAHE 和大津法)
                    gray_bbox = cv2.cvtColor(roi_color_bbox, cv2.COLOR_BGR2GRAY)
                    clahe_bbox = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2,2))
                    gray_bbox = clahe_bbox.apply(gray_bbox)
                    _, mask_2d = cv2.threshold(gray_bbox, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    
                    # 2. 核心防御升级版：先愈合，再适度收缩
                    kernel = np.ones((3, 3), np.uint8)
                    
                    # 第一步：闭运算 (先膨胀后腐蚀)。
                    # 作用：填补 Otsu 掩码白环中的细小黑色裂缝，让“肉”连成一个坚固的整体
                    mask_closed = cv2.morphologyEx(mask_2d, cv2.MORPH_CLOSE, kernel, iterations=1)
                    
                    # 第二步：轻度腐蚀剥离视差边缘。
                    # 因为白环本身很细，我们退回到 iterations=1（或最多2），见好就收
                    mask_eroded = cv2.erode(mask_closed, kernel, iterations=1)

                    
                    # 3. 深度有效性过滤 (截断背景噪声)
                    z_bbox = roi_depth_bbox / 1000.0
                    mask_depth_valid = (z_bbox > self.DEPTH_MIN) & (z_bbox < self.DEPTH_MAX) & (z_bbox > 0.001)
                    final_mask = (mask_eroded > 0) & mask_depth_valid

                    # ==========================================
                    # 专家级可视化1：直接观察大津法(Otsu)的原始输出
                    # ==========================================
                    zoom_factor = 4
                    h_c, w_c = roi_depth_bbox.shape[:2]
                    zoomed_mask_2d = cv2.resize(mask_2d, (w_c * zoom_factor, h_c * zoom_factor), interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("Expert_Raw_Otsu_Mask (Blind Thresholding)", zoomed_mask_2d)

                    # ==========================================
                    # 专家级可视化2：深度的边缘谎言 (视差热力图对比)
                    # ==========================================
                    depth_normalized = cv2.normalize(roi_depth_bbox, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
                    
                    contours_orig, _ = cv2.findContours(mask_2d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contours_safe, _ = cv2.findContours(mask_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    # 红线代表 2D 提取的物理轮廓，绿线代表收缩后的安全采样区
                    cv2.drawContours(depth_colormap, contours_orig, -1, (0, 0, 255), 1) 
                    cv2.drawContours(depth_colormap, contours_safe, -1, (0, 255, 0), 1) 
                    
                    zoomed_colormap = cv2.resize(depth_colormap, (w_c * zoom_factor, h_c * zoom_factor), interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("Expert_Parallax_Trap (Red: Danger, Green: Safe)", zoomed_colormap)
                    # ==========================================
                    
                    if not np.any(final_mask): continue
                    
                    # 4. 只提取安全区内的 3D 点云，准备送入物理拟合
                    v_idx, u_idx = np.indices(roi_depth_bbox.shape)
                    v_global = v_idx + y1
                    u_global = u_idx + x1
                    
                    z_v = z_bbox[final_mask]
                    x_v = (u_global[final_mask] - self.intrinsics.ppx) * z_v / self.intrinsics.fx
                    y_v = (v_global[final_mask] - self.intrinsics.ppy) * z_v / self.intrinsics.fy
                    points_inner = np.column_stack((x_v, y_v, z_v))

                    if len(points_inner) < 15: continue 
                    
                    # ==========================================
                    # 专家级 RANSAC 绝对平法向提取
                    # 抛弃算术平均，强行在3D空间中寻找支撑点数最多的刚性平面
                    # ==========================================
                    pcd_inner = o3d.geometry.PointCloud()
                    pcd_inner.points = o3d.utility.Vector3dVector(points_inner)
                    
                    try:
                        # 距离阈值 2mm，容忍表面刻字和微小反光变形
                        plane_model, inliers = pcd_inner.segment_plane(distance_threshold=0.002, ransac_n=3, num_iterations=1000)
                    except Exception as e:
                        continue 
                        
                    if len(inliers) < 10: continue

                    [a, b, c, d] = plane_model
                    mean_normal = np.array([a, b, c])
                    
                    # 确保法向朝向相机，避免指向背面的奇异反转
                    if mean_normal[2] > 0:
                        mean_normal = -mean_normal
                    mean_normal /= np.linalg.norm(mean_normal)
                    
                    inlier_points = np.asarray(pcd_inner.points)[inliers]
                    center_3d = np.mean(inlier_points, axis=0)

                    cv2.circle(draw_img, (cx_b, cy_b), 4, (0, 0, 255), -1)
                    self.history_buffer.append((cx_b, cy_b, center_3d[0], center_3d[1], center_3d[2], mean_normal[0], mean_normal[1], mean_normal[2], yaw_rad))
                    
                    if self.is_ready_to_detect:
                        consensus = [pt for pt in self.history_buffer if np.hypot(cx_b-pt[0], cy_b-pt[1]) < self.CONSENSUS_RADIUS]
                        if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                            res = list(np.mean(consensus, axis=0)) 
                            
                            # 角度的多帧共识需要先放大再映射，防止 59度与1度平均成30度的严重数学错误
                            yaw_rads = np.array([pt[8] for pt in consensus])
                            mapped_angles = yaw_rads * 6.0 
                            mean_yaw_mapped = np.arctan2(np.mean(np.sin(mapped_angles)), np.mean(np.cos(mapped_angles)))
                            correct_yaw_rad = (mean_yaw_mapped / 6.0) % (np.pi / 3.0)
                            res[8] = correct_yaw_rad 
                            
                            # 在相机空间内构造绝对正交的三轴矩阵，并转化为四元数
                            Z_c = np.array([res[5], res[6], res[7]])
                            Z_c /= np.linalg.norm(Z_c)
                            
                            v_img = np.array([np.cos(res[8]), np.sin(res[8]), 0.0])
                            X_c = v_img - np.dot(v_img, Z_c) * Z_c
                            if np.linalg.norm(X_c) < 1e-6: X_c = np.array([1.0, 0.0, 0.0])
                            X_c /= np.linalg.norm(X_c)
                            Y_c = np.cross(Z_c, X_c)
                            
                            T_cam = np.eye(4)
                            T_cam[:3, :3] = np.column_stack((X_c, Y_c, Z_c))
                            q_cam = tft.quaternion_from_matrix(T_cam)
                            
                            self.log_experiment_data(consensus, res)
                            
                            pose_msg = PoseStamped()
                            pose_msg.header.stamp = current_frame_stamp
                            pose_msg.header.frame_id = current_frame_id
                            pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z = res[2], res[3], res[4]
                            pose_msg.pose.orientation.x = q_cam[0]
                            pose_msg.pose.orientation.y = q_cam[1]
                            pose_msg.pose.orientation.z = q_cam[2]
                            pose_msg.pose.orientation.w = q_cam[3]
                            
                            self.pose_pub.publish(pose_msg)
                            self.is_ready_to_detect = False
                            self.processed_bolts.append((cx_b, cy_b))
                            
                            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                            file_path = os.path.join(self.PAPER_PCD_DIR, f"bolt_customcalib_{timestamp}.ply")
                            
                            meta_path = file_path.replace(".ply", ".txt")
                            with open(meta_path, "w") as f:
                                f.write(f"{res[2]},{res[3]},{res[4]}\n") 
                                f.write(f"{q_cam[0]},{q_cam[1]},{q_cam[2]},{q_cam[3]}\n") 

                            # ==========================================
                            # 专家级旁路监控：生成带真实环境色彩的宽视野全貌点云
                            # (此段代码在算法计算完毕后执行，绝不影响姿态精度和识别功能)
                            # ==========================================
                            EXPAND = 60
                            x1_w = max(0, x1 - EXPAND)
                            y1_w = max(0, y1 - EXPAND)
                            x2_w = min(w, x2 + EXPAND)
                            y2_w = min(h, y2 + EXPAND)
                            
                            roi_depth_wide = self.latest_depth_image[y1_w:y2_w, x1_w:x2_w]
                            roi_color_wide = self.latest_color_frame[y1_w:y2_w, x1_w:x2_w]
                            
                            # 提取全貌的有效深度点 (仅做基本的物理距离截断)
                            z_wide = roi_depth_wide / 1000.0
                            mask_wide_valid = (z_wide > self.DEPTH_MIN) & (z_wide < self.DEPTH_MAX) & (z_wide > 0.001)
                            
                            if np.any(mask_wide_valid):
                                v_idx_w, u_idx_w = np.indices(roi_depth_wide.shape)
                                v_global_w = v_idx_w + y1_w
                                u_global_w = u_idx_w + x1_w
                                
                                # 针孔相机反投影到 3D
                                z_w_valid = z_wide[mask_wide_valid]
                                x_w_valid = (u_global_w[mask_wide_valid] - self.intrinsics.ppx) * z_w_valid / self.intrinsics.fx
                                y_w_valid = (v_global_w[mask_wide_valid] - self.intrinsics.ppy) * z_w_valid / self.intrinsics.fy
                                points_wide = np.column_stack((x_w_valid, y_w_valid, z_w_valid))
                                
                                # 提取真实的 RGB 色彩
                                colors_bgr = roi_color_wide[mask_wide_valid]
                                colors_rgb = colors_bgr[:, [2, 1, 0]] / 255.0  # BGR 转 RGB 并归一化给 Open3D
                                
                                pcd_wide = o3d.geometry.PointCloud()
                                pcd_wide.points = o3d.utility.Vector3dVector(points_wide)
                                pcd_wide.colors = o3d.utility.Vector3dVector(colors_rgb)
                                
                                # 覆写保存逻辑：保存这个真实的、带有背景的宽视野点云
                                o3d.io.write_point_cloud(file_path, pcd_wide)
                                rospy.loginfo(f">>> 高精锁定! 已发布姿态，并旁路保存【带真实色彩】的全貌点云供核验...")
                            # ==========================================

                cv2.imshow("Bolt_Precise_Detect", draw_img)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('c'):
                    self.processed_bolts.clear()
                    self.history_buffer.clear()
                    self.is_ready_to_detect = True
                    rospy.logwarn("[专家介入] 已手动清空已处理螺栓名单！")
                elif key == ord('q'):
                    break
                    
            rate.sleep()

if __name__ == '__main__':
    try:
        node = BoltFinalPreciseNode()
        node.run()
    except rospy.ROSInterruptException: pass
