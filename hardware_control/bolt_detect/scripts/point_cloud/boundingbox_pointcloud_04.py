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
import time
from datetime import datetime, timedelta
import open3d as o3d 
import tf.transformations as tft 

# 2026-04-26 终极迭代版本：包含自动化毫秒级性能打点监控 + 强制北京时间锁定

class BoltFinalPreciseNode:
    """
    终极高精螺栓 6D 姿态估计算法节点 (2D 实例特征引导 + 3D RANSAC 提纯)
    设计哲学：绝不信任原始深度传感器的边缘数据，通过形态学剥离视差陷阱，在绝对安全的纯净表面区域拟合物理法向。
    """
    def __init__(self):
        rospy.init_node('bolt_final_precise_node', anonymous=False)
        self.bridge = CvBridge()
        
        # 模型与系统参数 (注意：后续换上加了 P2和EMA 的模型时，修改此处的 pt 路径)
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best.pt'
        self.CONF_THRES = 0.75          
        self.DEPTH_MIN = 0.10            
        self.DEPTH_MAX = 0.85            
        self.EXCLUSION_RADIUS = 30.0     
        self.CONSENSUS_RADIUS = 20.0     
        self.MIN_CONSENSUS_COUNT = 3     
        
        # 日志文件路径
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.PERF_LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_performance_log.csv'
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
        self.init_perf_logger() 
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
            
        rospy.loginfo(">>> [终极迭代版] 包含自动化毫秒级性能打点监控与北京时间锁定的节点 已启动...")

    def init_csv_logger(self):
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Algorithm', 'Final_X_m', 'Final_Y_m', 'Final_Z_m', 'Normal_X', 'Normal_Y', 'Normal_Z', 'Std_X_m', 'Std_Y_m', 'Std_Z_m'])

    def init_perf_logger(self):
        file_exists = os.path.isfile(self.PERF_LOG_FILE)
        with open(self.PERF_LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Process_Type', 'YOLO_Prep_ms', 'YOLO_Inference_ms', 'YOLO_NMS_ms', 'YOLO_Total_ms', '3D_PostProcess_ms', 'Sys_Total_ms', 'Sys_FPS'])

    def log_experiment_data(self, consensus_pts, final_res):
        try:
            pts_array = np.array(consensus_pts)
            std_dev = np.std(pts_array[:, :3], axis=0) 
            
            # 强制使用北京时间，防服务器时区偏移
            beijing_time = datetime.utcnow() + timedelta(hours=8)
            timestamp = beijing_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                # 加入 \t 制表符，防止 Excel 自动篡改时间格式
                writer.writerow([f"\t{timestamp}", self.CURRENT_ALGO, round(final_res[2], 4), round(final_res[3], 4), round(final_res[4], 4), round(final_res[5], 4), round(final_res[6], 4), round(final_res[7], 4), round(std_dev[0], 4), round(std_dev[1], 4), round(std_dev[2], 4)])
        except Exception as e: rospy.logerr(f"位姿数据记录失败: {e}")

    def log_performance_data(self, y_prep, y_inf, y_nms, y_total, post_ms, sys_total, sys_fps):
        try:
            # 强制使用北京时间，防服务器时区偏移
            beijing_time = datetime.utcnow() + timedelta(hours=8)
            timestamp = beijing_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            process_type = "YOLO_to_3D_RANSAC"
            with open(self.PERF_LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                # 加入 \t 制表符，防止 Excel 自动篡改时间格式
                writer.writerow([f"\t{timestamp}", process_type, round(y_prep, 2), round(y_inf, 2), round(y_nms, 2), round(y_total, 2), round(post_ms, 2), round(sys_total, 2), round(sys_fps, 2)])
        except Exception as e: rospy.logerr(f"性能数据记录失败: {e}")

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

    def refine_center_and_angle(self, img, x1, y1, x2, y2):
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
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None and self.intrinsics is not None and self.latest_depth_image is not None and self.latest_timestamp is not None:
                
                # [记录起点] 系统端到端起始时间
                sys_start_time = time.time()
                
                draw_img = self.latest_color_frame.copy()
                
                # 强制输入分辨率为 640 以触发 YOLO 高效自适应缩放机制
                results = self.model(draw_img, verbose=False, conf=self.CONF_THRES, imgsz=640)
                
                speed_dict = results[0].speed
                yolo_prep = speed_dict['preprocess']
                yolo_inf = speed_dict['inference']
                yolo_nms = speed_dict['postprocess']
                yolo_total_ms = yolo_prep + yolo_inf + yolo_nms
                
                current_frame_stamp = self.latest_timestamp
                current_frame_id = self.latest_frame_id
                
                h, w = self.latest_depth_image.shape
                
                # [记录] 后处理起始时间
                post_start_time = time.time()
                
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = box.conf[0].cpu().item() 
                    
                    cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    refined_center, yaw_rad = self.refine_center_and_angle(self.latest_color_frame, x1, y1, x2, y2)
                    
                    if refined_center is None or yaw_rad is None: 
                        continue 
                        
                    cx_b, cy_b = refined_center
                    
                    if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts): 
                        continue

                    roi_color_bbox = self.latest_color_frame[y1:y2, x1:x2]
                    roi_depth_bbox = self.latest_depth_image[y1:y2, x1:x2]
                    if roi_depth_bbox.size == 0 or roi_color_bbox.size == 0: continue
                    
                    gray_bbox = cv2.cvtColor(roi_color_bbox, cv2.COLOR_BGR2GRAY)
                    clahe_bbox = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2,2))
                    gray_bbox = clahe_bbox.apply(gray_bbox)
                    _, mask_2d = cv2.threshold(gray_bbox, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    
                    kernel = np.ones((3, 3), np.uint8)
                    mask_closed = cv2.morphologyEx(mask_2d, cv2.MORPH_CLOSE, kernel, iterations=1)
                    mask_eroded = cv2.erode(mask_closed, kernel, iterations=1)

                    z_bbox = roi_depth_bbox / 1000.0
                    mask_depth_valid = (z_bbox > self.DEPTH_MIN) & (z_bbox < self.DEPTH_MAX) & (z_bbox > 0.001)
                    final_mask = (mask_eroded > 0) & mask_depth_valid

                    if not np.any(final_mask): continue
                    
                    v_idx, u_idx = np.indices(roi_depth_bbox.shape)
                    v_global = v_idx + y1
                    u_global = u_idx + x1
                    
                    z_v = z_bbox[final_mask]
                    x_v = (u_global[final_mask] - self.intrinsics.ppx) * z_v / self.intrinsics.fx
                    y_v = (v_global[final_mask] - self.intrinsics.ppy) * z_v / self.intrinsics.fy
                    points_inner = np.column_stack((x_v, y_v, z_v))

                    if len(points_inner) < 15: continue 
                    
                    pcd_inner = o3d.geometry.PointCloud()
                    pcd_inner.points = o3d.utility.Vector3dVector(points_inner)
                    
                    try:
                        plane_model, inliers = pcd_inner.segment_plane(distance_threshold=0.002, ransac_n=3, num_iterations=1000)
                    except Exception as e:
                        continue 
                        
                    if len(inliers) < 10: continue

                    [a, b, c, d] = plane_model
                    mean_normal = np.array([a, b, c])
                    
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
                            
                            yaw_rads = np.array([pt[8] for pt in consensus])
                            mapped_angles = yaw_rads * 6.0 
                            mean_yaw_mapped = np.arctan2(np.mean(np.sin(mapped_angles)), np.mean(np.cos(mapped_angles)))
                            correct_yaw_rad = (mean_yaw_mapped / 6.0) % (np.pi / 3.0)
                            res[8] = correct_yaw_rad 
                            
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

                # [记录] 后处理结束时间与 3D 耗时结算
                post_end_time = time.time()
                postprocess_ms = (post_end_time - post_start_time) * 1000.0

                # [记录终点] 系统端到端总时间与 FPS 结算
                sys_end_time = time.time()
                sys_total_ms = (sys_end_time - sys_start_time) * 1000.0
                sys_fps = 1000.0 / sys_total_ms if sys_total_ms > 0 else 0.0

                # 触发性能自动化落盘
                self.log_performance_data(yolo_prep, yolo_inf, yolo_nms, yolo_total_ms, postprocess_ms, sys_total_ms, sys_fps)

                # 将关键性能数据实时渲染在监控画面左上角
                cv2.putText(draw_img, f"YOLO Total: {yolo_total_ms:.1f}ms", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(draw_img, f"3D Process: {postprocess_ms:.1f}ms", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                cv2.putText(draw_img, f"Sys FPS: {sys_fps:.1f} ({sys_total_ms:.1f}ms)", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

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
