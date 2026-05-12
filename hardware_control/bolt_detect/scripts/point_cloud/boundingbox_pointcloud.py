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
        
        # 实验数据记录
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "BoundingBox_3D_Normal_CustomCalib" # 更新标签为自定义标定版
        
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
        
        # 发布带法向量的 Pose
        self.pose_pub = rospy.Publisher("/bolt_detect/precise_pose", Pose, queue_size=10)
        
        # 离线点云保存目录 (写论文用，防止卡死)
        self.PAPER_PCD_DIR = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/paper_figures/'
        if not os.path.exists(self.PAPER_PCD_DIR):
            os.makedirs(self.PAPER_PCD_DIR)
            
        rospy.loginfo(">>> [终极物理对齐版] 节点已启动，准备动态注入高精度内参文件...")

    def init_csv_logger(self):
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    'Timestamp', 'Algorithm', 
                    'Final_X_m', 'Final_Y_m', 'Final_Z_m', 
                    'Normal_X', 'Normal_Y', 'Normal_Z',
                    'Std_X_m', 'Std_Y_m', 'Std_Z_m'
                ])

    def log_experiment_data(self, consensus_pts, final_res):
        try:
            pts_array = np.array(consensus_pts)
            std_dev = np.std(pts_array[:, :3], axis=0) 
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, self.CURRENT_ALGO, 
                    round(final_res[2], 4), round(final_res[3], 4), round(final_res[4], 4),
                    round(final_res[5], 4), round(final_res[6], 4), round(final_res[7], 4),
                    round(std_dev[0], 4), round(std_dev[1], 4), round(std_dev[2], 4)
                ])
        except Exception as e:
            rospy.logerr(f"数据记录失败: {e}")

    def done_callback(self, msg):
        if msg.data:
            self.history_buffer.clear()
            self.processed_bolts = []
            self.is_ready_to_detect = True

    def depth_callback(self, msg):
        self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")

    def image_callback(self, msg):
        self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    # ==========================================================
    # ！！！ 专家级修改：动态读取神级内参文件，拒绝硬编码 ！！！
    # ==========================================================
    def info_callback(self, msg):
        if self.intrinsics is None:
            self.intrinsics = rs.intrinsics()
            self.intrinsics.width = msg.width
            self.intrinsics.height = msg.height
            
            intri_path = '/root/bolt_work/ruierman_ws/d435i_1280x720_intri.npz'
            try:
                # 动态反序列化物理标定文件
                calib_data = np.load(intri_path)
                K = calib_data['cameraMatrix']
                D = calib_data['distCoeffs'][0] # 提取畸变系数一维数组
                
                # 精准注入 K 矩阵
                self.intrinsics.fx = float(K[0, 0])
                self.intrinsics.fy = float(K[1, 1])
                self.intrinsics.ppx = float(K[0, 2])
                self.intrinsics.ppy = float(K[1, 2])
                
                # 精准注入 D 矩阵
                self.intrinsics.model = rs.distortion.brown_conrady 
                self.intrinsics.coeffs = [float(D[0]), float(D[1]), float(D[2]), float(D[3]), float(D[4])]
                
                rospy.logwarn(f">>> 拦截成功：已抛弃出厂内参，动态挂载神级标定数据 (重投影误差: {calib_data['error']:.5f} px)！")
            except Exception as e:
                rospy.logerr(f"[致命错误] 内参文件 {intri_path} 读取崩塌！请确认文件存在。报错: {e}")
                # 触发异常中断，绝不允许使用错乱数据运行
                exit(1)

    def run(self):
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None and self.intrinsics is not None and self.latest_depth_image is not None:
                draw_img = self.latest_color_frame.copy()
                results = self.model(draw_img, verbose=False, conf=self.CONF_THRES)
                
                h, w = self.latest_depth_image.shape
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cx_b, cy_b = (x1 + x2) // 2, (y1 + y2) // 2
                    
                    if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts):
                        continue

                    # --- 3D 物理转换 ---
                    shrink = 3
                    x1_s, y1_s = max(0, x1+shrink), max(0, y1+shrink)
                    x2_s, y2_s = min(w, x2-shrink), min(h, y2-shrink)
                    
                    if x2_s <= x1_s or y2_s <= y1_s: continue

                    roi_depth = self.latest_depth_image[y1_s:y2_s, x1_s:x2_s]
                    if roi_depth.size == 0: continue
                    
                    # 向量化提点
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
                    
                    if len(points) < 15:
                        cv2.circle(draw_img, (cx_b, cy_b), 4, (0, 255, 255), -1) 
                        continue
                        
                    center_3d = np.mean(points, axis=0)
                    
                    # --- 法向量估算 ---
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(points)
                    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=30))
                    pcd.orient_normals_towards_camera_location(camera_location=np.array([0., 0., 0.]))
                    
                    mean_normal = np.mean(np.asarray(pcd.normals), axis=0)
                    mean_normal /= np.linalg.norm(mean_normal)
                    
                    cv2.circle(draw_img, (cx_b, cy_b), 4, (0, 0, 255), -1)
                    self.history_buffer.append((cx_b, cy_b, center_3d[0], center_3d[1], center_3d[2], mean_normal[0], mean_normal[1], mean_normal[2]))
                    
                    if self.is_ready_to_detect:
                        consensus = [pt for pt in self.history_buffer if np.hypot(cx_b-pt[0], cy_b-pt[1]) < self.CONSENSUS_RADIUS]
                        if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                            res = np.mean(consensus, axis=0)
                            
                            self.log_experiment_data(consensus, res)
                            
                            # 发送完整的 Pose
                            pose_msg = Pose()
                            pose_msg.position.x, pose_msg.position.y, pose_msg.position.z = res[2], res[3], res[4]
                            pose_msg.orientation.x, pose_msg.orientation.y, pose_msg.orientation.z = res[5], res[6], res[7]
                            pose_msg.orientation.w = 0.0
                            
                            self.pose_pub.publish(pose_msg)
                            self.is_ready_to_detect = False
                            self.processed_bolts.append((cx_b, cy_b))
                            
                            # 静默保存点云以供论文高清截图使用
                            timestamp = datetime.now().strftime('%H%M%S')
                            file_path = os.path.join(self.PAPER_PCD_DIR, f"bolt_customcalib_{timestamp}.ply")
                            o3d.io.write_point_cloud(file_path, pcd)
                            
                            rospy.loginfo(f">>> 目标锁定! 发布物理位姿并静默保存至 {file_path}")
                            cv2.drawMarker(draw_img, (cx_b, cy_b), (0, 255, 0), cv2.MARKER_CROSS, 30, 2)

                cv2.imshow("Bolt_Precise_Detect", draw_img)
                cv2.waitKey(1)
            rate.sleep()

if __name__ == '__main__':
    try:
        node = BoltFinalPreciseNode()
        node.run()
    except rospy.ROSInterruptException: pass
