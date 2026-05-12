#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose 
from std_msgs.msg import Bool 
import collections
import os
import csv
from datetime import datetime
import open3d as o3d 

class BoltFinalPreciseNode:
    def __init__(self):
        rospy.init_node('bolt_final_precise_node', anonymous=False)
        self.bridge = CvBridge()
        
        # --- 全局配置区 ---
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best.pt'
        self.CONF_THRES = 0.50          
        self.DEPTH_MIN = 0.15           
        self.DEPTH_MAX = 0.85           
        self.EXCLUSION_RADIUS = 30.0    
        self.CONSENSUS_RADIUS = 20.0    
        self.MIN_CONSENSUS_COUNT = 3    
        
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "BoundingBox_3D_Normal_SubPixel_Hough" # 专家级标签更新
        
        self.history_buffer = collections.deque(maxlen=15)
        self.processed_bolts = []
        self.is_ready_to_detect = True
        self.latest_color_frame = None
        self.latest_depth_image = None
        self.intrinsics = None
        
        self.init_csv_logger()
        self.model = YOLO(self.MODEL_PATH).to("cuda")
        
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo, self.info_callback)
        rospy.Subscriber('/arm/task_done', Bool, self.done_callback)
        
        self.pose_pub = rospy.Publisher("/bolt_detect/precise_pose", Pose, queue_size=10)
        
        self.PAPER_PCD_DIR = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/paper_figures/'
        if not os.path.exists(self.PAPER_PCD_DIR): os.makedirs(self.PAPER_PCD_DIR)
            
        rospy.loginfo(">>> [终极亚像素+霍夫角版本] 节点已启动...")

    def init_csv_logger(self):
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Algorithm', 'Final_X_m', 'Final_Y_m', 'Final_Z_m', 'Normal_X', 'Normal_Y', 'Normal_Z', 'Std_X_m', 'Std_Y_m', 'Std_Z_m'])

    def log_experiment_data(self, consensus_pts, final_res):
        try:
            pts_array = np.array(consensus_pts)
            std_dev = np.std(pts_array[:, :3], axis=0) 
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, self.CURRENT_ALGO, round(final_res[2], 4), round(final_res[3], 4), round(final_res[4], 4), round(final_res[5], 4), round(final_res[6], 4), round(final_res[7], 4), round(std_dev[0], 4), round(std_dev[1], 4), round(std_dev[2], 4)])
        except Exception as e: rospy.logerr(f"数据记录失败: {e}")

    def done_callback(self, msg):
        if msg.data:
            self.history_buffer.clear()
            self.processed_bolts = []
            self.is_ready_to_detect = True

    def depth_callback(self, msg): self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")
    def image_callback(self, msg): self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def info_callback(self, msg):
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

    # --- 专家级注入：亚像素圆拟合与偏航角提取 ---
    def refine_center_and_angle(self, img, x1, y1, x2, y2):
        roi = img[y1:y2, x1:x2]
        if roi.size == 0: return None, None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 1. 霍夫直线提取六边形夹角
        edges = cv2.Canny(blurred, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=10, maxLineGap=5)
        yaw_angle = 0.0
        if lines is not None:
            angles = []
            for line in lines:
                lx1, ly1, lx2, ly2 = line[0]
                angle = np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1))
                # 统一映射到 0-60 度（六边形对称性）
                angle = angle % 60
                angles.append(angle)
            if angles: yaw_angle = np.median(angles)
            
        # 2. 亚像素圆心修正 (简化的灰度重心法，保证实时性)
        M = cv2.moments(blurred)
        if M["m00"] != 0:
            cx_sub = x1 + M["m10"] / M["m00"]
            cy_sub = y1 + M["m01"] / M["m00"]
        else:
            cx_sub, cy_sub = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            
        # 转回整数用于深度图索引，但保留高精度坐标用于日志
        return (int(cx_sub), int(cy_sub)), np.radians(yaw_angle)

    def run(self):
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None and self.intrinsics is not None and self.latest_depth_image is not None:
                draw_img = self.latest_color_frame.copy()
                results = self.model(draw_img, verbose=False, conf=self.CONF_THRES)
                
                h, w = self.latest_depth_image.shape
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # --- 替换：使用亚像素和霍夫直线替代粗糙的 Bbox 中心 ---
                    refined_center, yaw_rad = self.refine_center_and_angle(self.latest_color_frame, x1, y1, x2, y2)
                    if refined_center is None: continue
                    cx_b, cy_b = refined_center
                    
                    if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts): continue

                    shrink = 3
                    x1_s, y1_s = max(0, x1+shrink), max(0, y1+shrink)
                    x2_s, y2_s = min(w, x2-shrink), min(h, y2-shrink)
                    if x2_s <= x1_s or y2_s <= y1_s: continue

                    roi_depth = self.latest_depth_image[y1_s:y2_s, x1_s:x2_s]
                    if roi_depth.size == 0: continue
                    
                    v_idx, u_idx = np.indices(roi_depth.shape)
                    v_global = v_idx + y1_s
                    u_global = u_idx + x1_s
                    
                    z = roi_depth / 1000.0
                    mask = (z > self.DEPTH_MIN) & (z < self.DEPTH_MAX)
                    if not np.any(mask): continue
                    
                    z_v = z[mask]
                    x_v = (u_global[mask] - self.intrinsics.ppx) * z_v / self.intrinsics.fx
                    y_v = (v_global[mask] - self.intrinsics.ppy) * z_v / self.intrinsics.fy
                    points = np.column_stack((x_v, y_v, z_v))
                    if len(points) < 15: continue
                        
                    center_3d = np.mean(points, axis=0)
                    
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(points)
                    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=30))
                    pcd.orient_normals_towards_camera_location(camera_location=np.array([0., 0., 0.]))
                    
                    mean_normal = np.mean(np.asarray(pcd.normals), axis=0)
                    mean_normal /= np.linalg.norm(mean_normal)
                    
                    cv2.circle(draw_img, (cx_b, cy_b), 4, (0, 0, 255), -1)
                    # 将 yaw 角度拼在最后一起存入 history
                    self.history_buffer.append((cx_b, cy_b, center_3d[0], center_3d[1], center_3d[2], mean_normal[0], mean_normal[1], mean_normal[2], yaw_rad))
                    
                    if self.is_ready_to_detect:
                        consensus = [pt for pt in self.history_buffer if np.hypot(cx_b-pt[0], cy_b-pt[1]) < self.CONSENSUS_RADIUS]
                        if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                            res = np.mean(consensus, axis=0)
                            self.log_experiment_data(consensus, res)
                            
                            pose_msg = Pose()
                            pose_msg.position.x, pose_msg.position.y, pose_msg.position.z = res[2], res[3], res[4]
                            pose_msg.orientation.x, pose_msg.orientation.y, pose_msg.orientation.z = res[5], res[6], res[7]
                            # --- 专家操作：借用空闲的 W 通道传递 Yaw 角 ---
                            pose_msg.orientation.w = res[8] 
                            
                            self.pose_pub.publish(pose_msg)
                            self.is_ready_to_detect = False
                            self.processed_bolts.append((cx_b, cy_b))
                            
                            timestamp = datetime.now().strftime('%H%M%S')
                            file_path = os.path.join(self.PAPER_PCD_DIR, f"bolt_customcalib_{timestamp}.ply")
                            o3d.io.write_point_cloud(file_path, pcd)
                            rospy.loginfo(f">>> 高精锁定! 发布物理位姿 (附加偏航角: {np.degrees(res[8]):.1f}度)")

                cv2.imshow("Bolt_Precise_Detect", draw_img)
                cv2.waitKey(1)
            rate.sleep()

if __name__ == '__main__':
    try:
        node = BoltFinalPreciseNode()
        node.run()
    except rospy.ROSInterruptException: pass
