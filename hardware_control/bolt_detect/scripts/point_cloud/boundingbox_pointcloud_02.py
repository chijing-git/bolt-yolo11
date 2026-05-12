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
import tf.transformations as tft # 【专家引入】用于生成四元数

class BoltFinalPreciseNode:
    def __init__(self):
        rospy.init_node('bolt_final_precise_node', anonymous=False)
        self.bridge = CvBridge()
        
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best.pt'
        self.CONF_THRES = 0.75          
        self.DEPTH_MIN = 0.15           
        self.DEPTH_MAX = 0.85           
        self.EXCLUSION_RADIUS = 30.0    
        self.CONSENSUS_RADIUS = 20.0    
        self.MIN_CONSENSUS_COUNT = 3    
        
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "BoundingBox_3D_Color_Quaternion_Unified" 
        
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
        
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo, self.info_callback)
        rospy.Subscriber('/arm/task_done', Bool, self.done_callback)
        self.pose_pub = rospy.Publisher("/bolt_detect/precise_pose", PoseStamped, queue_size=10)
        
        self.PAPER_PCD_DIR = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/paper_figures/'
        if not os.path.exists(self.PAPER_PCD_DIR): os.makedirs(self.PAPER_PCD_DIR)
            
        rospy.loginfo(">>> [终极坐标统一版] 自适应阈值提取 + 四元数升维通信 已启动...")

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

    def depth_callback(self, msg): 
        self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        
    def image_callback(self, msg): 
        self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.latest_timestamp = msg.header.stamp
        self.latest_frame_id = msg.header.frame_id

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

    # ==========================================
    # 专家级手术：废弃模糊的灰度提取，启用自适应夜视分割六角暗孔
    # ==========================================
    def refine_center_and_angle(self, img, x1, y1, x2, y2):
        s = 2 
        if x2 - x1 <= 2*s or y2 - y1 <= 2*s: return None, None
        roi = img[y1+s:y2-s, x1+s:x2-s]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 自适应直方图 + 自适应二值化 (针对高反光和暗孔的神器)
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

                    EXPAND = 60 
                    x1_env, y1_env = max(0, x1 - EXPAND), max(0, y1 - EXPAND)
                    x2_env, y2_env = min(w, x2 + EXPAND), min(h, y2 + EXPAND)

                    if x2_env <= x1_env or y2_env <= y1_env: continue

                    roi_depth = self.latest_depth_image[y1_env:y2_env, x1_env:x2_env]
                    roi_color = self.latest_color_frame[y1_env:y2_env, x1_env:x2_env] 
                    if roi_depth.size == 0 or roi_color.size == 0: continue
                    
                    v_idx, u_idx = np.indices(roi_depth.shape)
                    v_global = v_idx + y1_env
                    u_global = u_idx + x1_env
                    
                    z = roi_depth / 1000.0
                    mask_env = (z > self.DEPTH_MIN) & (z < self.DEPTH_MAX) & (z > 0.001)
                    if not np.any(mask_env): continue
                    
                    z_v = z[mask_env]
                    x_v = (u_global[mask_env] - self.intrinsics.ppx) * z_v / self.intrinsics.fx
                    y_v = (v_global[mask_env] - self.intrinsics.ppy) * z_v / self.intrinsics.fy
                    points_env = np.column_stack((x_v, y_v, z_v))
                    
                    colors_bgr = roi_color[mask_env]
                    colors_rgb = colors_bgr[:, [2, 1, 0]] / 255.0

                    if len(points_env) < 100: continue 
                        
                    mask_inner = (u_global[mask_env] >= x1+2) & (u_global[mask_env] <= x2-2) & (v_global[mask_env] >= y1+2) & (v_global[mask_env] <= y2-2)
                    points_inner = points_env[mask_inner]
                    
                    if len(points_inner) < 15: continue
                    center_3d = np.mean(points_inner, axis=0)
                    
                    pcd_inner = o3d.geometry.PointCloud()
                    pcd_inner.points = o3d.utility.Vector3dVector(points_inner)
                    pcd_inner.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=30))
                    pcd_inner.orient_normals_towards_camera_location(camera_location=np.array([0., 0., 0.]))
                    mean_normal = np.mean(np.asarray(pcd_inner.normals), axis=0)
                    mean_normal /= np.linalg.norm(mean_normal)
                    
                    pcd_save = o3d.geometry.PointCloud()
                    pcd_save.points = o3d.utility.Vector3dVector(points_env)
                    pcd_save.colors = o3d.utility.Vector3dVector(colors_rgb)

                    cv2.circle(draw_img, (cx_b, cy_b), 4, (0, 0, 255), -1)
                    self.history_buffer.append((cx_b, cy_b, center_3d[0], center_3d[1], center_3d[2], mean_normal[0], mean_normal[1], mean_normal[2], yaw_rad))
                    
                    if self.is_ready_to_detect:
                        consensus = [pt for pt in self.history_buffer if np.hypot(cx_b-pt[0], cy_b-pt[1]) < self.CONSENSUS_RADIUS]
                        if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                            res = list(np.mean(consensus, axis=0)) 
                            
                            yaw_rads = np.array([pt[8] for pt in consensus])
                            mapped_angles = yaw_rads * 6.0 
                            mean_yaw_mapped = np.arctan2(np.mean(np.sin(mapped_angles)), np.mean(np.cos(mapped_angles)))
                            correct_yaw_rad = (mean_yaw_mapped / 6.0) % (np.pi / 3.0)
                            res[8] = correct_yaw_rad 
                            
                            # ==========================================
                            # 专家级降维打击：在相机坐标系内直接构造完美的物理四元数
                            # ==========================================
                            Z_c = np.array([res[5], res[6], res[7]])
                            Z_c /= np.linalg.norm(Z_c)
                            
                            # 提取偏航方向向量并投影到垂直于法向的平面上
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
                            # 不再传乱七八糟的单轴数据，直接传递标准四元数！
                            pose_msg.pose.orientation.x = q_cam[0]
                            pose_msg.pose.orientation.y = q_cam[1]
                            pose_msg.pose.orientation.z = q_cam[2]
                            pose_msg.pose.orientation.w = q_cam[3]
                            
                            self.pose_pub.publish(pose_msg)
                            self.is_ready_to_detect = False
                            self.processed_bolts.append((cx_b, cy_b))
                            
                            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                            file_path = os.path.join(self.PAPER_PCD_DIR, f"bolt_customcalib_{timestamp}.ply")
                            
                            # 将四元数写入配套文件供可视化提取
                            meta_path = file_path.replace(".ply", ".txt")
                            with open(meta_path, "w") as f:
                                f.write(f"{res[2]},{res[3]},{res[4]}\n") 
                                f.write(f"{q_cam[0]},{q_cam[1]},{q_cam[2]},{q_cam[3]}\n") 

                            o3d.io.write_point_cloud(file_path, pcd_save)
                            rospy.loginfo(f">>> 高精锁定! 发布纯净物理姿态四元数...")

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
