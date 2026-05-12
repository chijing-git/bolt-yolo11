#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
import math
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point, Pose
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from ultralytics import YOLO
import collections
import os
import csv
from datetime import datetime
import tf.transformations

class BoltIntegratedNode:
    def __init__(self):
        rospy.init_node('bolt_integrated_detect_node', anonymous=False)
        self.bridge = CvBridge()
        
        # ==========================================================
        # 【全局参数配置区】 (保持稳定跑通参数)
        # ==========================================================
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best_pose0312.pt' 
        self.CONF_THRES = 0.50          
        self.DEPTH_MIN = 0.15           
        self.DEPTH_MAX = 0.85           
        self.EXCLUSION_RADIUS = 30.0    
        self.CONSENSUS_RADIUS = 20.0    
        self.MIN_CONSENSUS_COUNT = 3    
        self.SUBPIX_WIN_SIZE = (5, 5)   

        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "Pose_Topology_6Points_PnP_Decoupled" # 算法标签更新为解耦版
        
        # ==========================================================
        # 【PnP 姿态解算核心物理参数区】
        # ==========================================================
        self.RADIUS_INTERNAL_M = 0.004595 # 实测内孔对角 9.19mm -> R
        self.RADIUS_EXTERNAL_M = 0.009746 # 实测外缘对边 16.88mm -> R
        
        # ！！！【当前实验目标切换开关】！！！
        self.BOLT_RADIUS_M = self.RADIUS_INTERNAL_M  
        
        self.obj_pts_3d = self.generate_hexagon_3d_points(self.BOLT_RADIUS_M)
        # ==========================================================
        
        self.history_buffer = collections.deque(maxlen=15)
        # 专家修改：彻底废弃欧拉角，改用法向量缓冲池，从根本上杜绝万向节死锁和 180 度跳变
        self.normal_history_buffer = collections.deque(maxlen=15) 
        
        self.processed_bolts = []
        self.is_ready_to_detect = True
        self.latest_color_frame = None
        self.latest_depth_image = None
        self.intrinsics = None
        
        self.init_csv_logger()
        self.model = YOLO(self.MODEL_PATH).to("cuda")
        
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback, queue_size=1)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback, queue_size=1)
        rospy.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo, self.info_callback)
        rospy.Subscriber("/arm/task_done", Bool, self.task_done_callback)
        
        self.coord_pub = rospy.Publisher("/bolt_detect/precise_point", Point, queue_size=10)
        self.pose_pub = rospy.Publisher("/bolt_detect/precise_6d_pose", Pose, queue_size=10)
        
        cv2.namedWindow("Bolt_Pose_Detect", cv2.WINDOW_NORMAL)
        cv2.startWindowThread()
        rospy.loginfo(">>> [法向量解耦 6D 稳定版] 节点已就绪！当前物理模型半径: {:.6f}m".format(self.BOLT_RADIUS_M))

    def generate_hexagon_3d_points(self, radius):
        pts = np.zeros((6, 3), dtype=np.float32)
        for i in range(6):
            angle = i * (math.pi / 3.0)
            pts[i] = [radius * math.cos(angle), radius * math.sin(angle), 0.0]
        return pts

    def sort_keypoints_polar(self, pts):
        center = np.mean(pts, axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        # 【专家级修复 1】：将 [-pi, pi] 完美映射到 [0, 2pi]，解开由于正负角导致的 2D/3D 拓扑错位麻花结！
        angles = (angles + 2 * np.pi) % (2 * np.pi)
        sorted_indices = np.argsort(angles)
        return pts[sorted_indices]

    def init_csv_logger(self):
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Algorithm', 'Final_X_px', 'Final_Y_px', 'Final_Z_m', 'Std_X_px', 'Std_Y_px', 'Std_Z_m', 'Roll_deg', 'Pitch_deg', 'Yaw_deg'])
        rospy.loginfo(f">>> 数据追踪器挂载完毕: {self.LOG_FILE}")

    def log_experiment_data(self, consensus_pts, final_res, final_euler):
        try:
            pts_array = np.array(consensus_pts)
            std_dev = np.std(pts_array, axis=0) 
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            roll_d, pitch_d, yaw_d = 0.0, 0.0, 0.0
            if final_euler is not None:
                roll_d, pitch_d, yaw_d = final_euler
                
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, self.CURRENT_ALGO, 
                    round(final_res[0], 2), round(final_res[1], 2), round(final_res[2], 4),
                    round(std_dev[0], 2), round(std_dev[1], 2), round(std_dev[2], 4),
                    round(roll_d, 2), round(pitch_d, 2), round(yaw_d, 2)
                ])
        except Exception as e:
            rospy.logerr(f"数据记录失败: {e}")

    def task_done_callback(self, msg):
        if msg.data:
            self.history_buffer.clear()
            self.normal_history_buffer.clear()
            self.processed_bolts = []
            self.is_ready_to_detect = True
            rospy.loginfo(">>> 机械臂任务完成，开启下一轮法向量识别")

    def info_callback(self, msg):
        if self.intrinsics is None:
            self.intrinsics = rs.intrinsics()
            self.intrinsics.width, self.intrinsics.height = msg.width, msg.height
            self.intrinsics.ppx, self.intrinsics.ppy = msg.K[2], msg.K[5]
            self.intrinsics.fx, self.intrinsics.fy = msg.K[0], msg.K[4]
            self.intrinsics.model = rs.distortion.none
            self.intrinsics.coeffs = [i for i in msg.D]

    def depth_callback(self, msg):
        self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "16UC1") 

    def refine_and_get_hexagon_center(self, gray_img, keypoints_list):
        pts = np.array(keypoints_list, dtype=np.float32).reshape(-1, 1, 2)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        try:
            cv2.cornerSubPix(gray_img, pts, self.SUBPIX_WIN_SIZE, (-1, -1), criteria)
            refined_pts = pts.reshape(-1, 2)
            center_x = np.mean(refined_pts[:, 0])
            center_y = np.mean(refined_pts[:, 1])
            return (center_x, center_y), refined_pts
        except Exception:
            return None, None

    def solve_pnp_pose_decoupled(self, image_points_2d):
        """【专家级重构】：解耦姿态，只提取并稳定 Z 轴法向量，彻底消除自转跳变"""
        if self.intrinsics is None: return None, None
        
        camera_matrix = np.array([[self.intrinsics.fx, 0, self.intrinsics.ppx],
                                  [0, self.intrinsics.fy, self.intrinsics.ppy],
                                  [0, 0, 1]], dtype=np.float64)
        dist_coeffs = np.array(self.intrinsics.coeffs, dtype=np.float64)
        
        sorted_2d_pts = self.sort_keypoints_polar(image_points_2d).astype(np.float64)
        
        success, rvec, tvec = cv2.solvePnP(
            self.obj_pts_3d, 
            sorted_2d_pts, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_IPPE
        )
        
        if success:
            rmat, _ = cv2.Rodrigues(rvec)
            # 提取螺栓在相机系下的 Z 轴法向量
            z_vec = rmat[:, 2]
            
            # 【专家级修复 2】：消除 Z 轴正反面歧义的绝对死锁！
            # 机械臂必须从上往下压，目标 Z 向量必须射入桌面（即 Z 必须为正数）。
            # 如果解算出的 Z 小于 0 (错误地指向天花板)，我们强制把它翻转回来！
            if z_vec[2] < 0:
                z_vec = -z_vec
                
            return z_vec, tvec
        return None, None

    def run(self):
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None and self.intrinsics is not None and self.latest_depth_image is not None:
                draw_img = self.latest_color_frame.copy()
                gray_img = cv2.cvtColor(draw_img, cv2.COLOR_BGR2GRAY)
                
                results = self.model(draw_img, verbose=False, conf=self.CONF_THRES)
                h, w = self.latest_depth_image.shape
                
                for result in results:
                    if result.keypoints is not None and len(result.keypoints.data) > 0:
                        for kpts_tensor in result.keypoints.data:
                            kpts = kpts_tensor.cpu().numpy()
                            valid_pts = kpts[:, :2]
                            if len(valid_pts) == 0: continue
                            
                            cx_b = int(np.mean(valid_pts[:, 0]))
                            cy_b = int(np.mean(valid_pts[:, 1]))
                            
                            roi_depth = self.latest_depth_image[max(0,cy_b-2):min(h,cy_b+3), max(0,cx_b-2):min(w,cx_b+3)]
                            valid_depths = roi_depth[roi_depth > 0]
                            d_m = np.median(valid_depths) / 1000.0 if len(valid_depths) > 0 else 0
                            
                            if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts):
                                continue
                            if not (self.DEPTH_MIN < d_m < self.DEPTH_MAX): 
                                continue

                            px, py = cx_b, cy_b 
                            color = (0, 255, 255) 
                            
                            if len(valid_pts) >= 6:
                                top6_pts = valid_pts[:6]
                                center_sub, refined_pts = self.refine_and_get_hexagon_center(gray_img, top6_pts)
                                
                                target_pts_for_pnp = None
                                
                                if center_sub is not None:
                                    px, py = center_sub
                                    color = (0, 0, 255) 
                                    target_pts_for_pnp = refined_pts
                                    for pt in refined_pts:
                                        cv2.circle(draw_img, (int(pt[0]), int(pt[1])), 2, (0, 255, 255), -1)
                                else:
                                    px = np.mean(top6_pts[:, 0])
                                    py = np.mean(top6_pts[:, 1])
                                    color = (0, 165, 255) 
                                    target_pts_for_pnp = top6_pts
                                    for pt in top6_pts:
                                        cv2.circle(draw_img, (int(pt[0]), int(pt[1])), 2, (255, 255, 0), -1)
                                
                                # 【触发稳定版姿态解算】
                                pnp_result, _ = self.solve_pnp_pose_decoupled(target_pts_for_pnp)
                                if pnp_result is not None:
                                    self.normal_history_buffer.append(pnp_result)
                            
                            cv2.circle(draw_img, (int(px), int(py)), 5, color, -1)
                            self.history_buffer.append((px, py, d_m))
                            
                            if self.is_ready_to_detect:
                                consensus = [pt for pt in self.history_buffer if np.hypot(px-pt[0], py-pt[1]) < self.CONSENSUS_RADIUS]
                                if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                                    res = np.mean(consensus, axis=0)
                                    
                                    # ---------------------------------------------------------
                                    # 专家级数学重建：利用平滑法向量重构绝对稳定的四元数
                                    # ---------------------------------------------------------
                                    q_stable = None
                                    if len(self.normal_history_buffer) > 0:
                                        # 1. 向量求均值极其平滑，绝对不会有 180 度跳变
                                        mean_z_vec = np.mean(self.normal_history_buffer, axis=0)
                                        mean_z_vec = mean_z_vec / np.linalg.norm(mean_z_vec)
                                        
                                        # 2. 强行锁定自转 (Yaw)：让螺栓的 X 轴尽量贴合相机的 X 轴
                                        cam_x = np.array([1.0, 0.0, 0.0])
                                        new_x = cam_x - np.dot(cam_x, mean_z_vec) * mean_z_vec # 施密特正交化
                                        new_x = new_x / np.linalg.norm(new_x)
                                        new_y = np.cross(mean_z_vec, new_x) # 叉乘求 Y 轴
                                        
                                        # 3. 拼装成毫无跳变的 4x4 旋转矩阵，并转为四元数
                                        stable_rmat_4x4 = np.eye(4)
                                        stable_rmat_4x4[:3, :3] = np.column_stack((new_x, new_y, mean_z_vec))
                                        q_stable = tf.transformations.quaternion_from_matrix(stable_rmat_4x4)
                                    
                                    # 记录数据 (暂传入 None，因为欧拉角已解耦)
                                    self.log_experiment_data(consensus, res, None) 
                                    
                                    self.coord_pub.publish(Point(x=res[0], y=res[1], z=res[2]))
                                    
                                    if q_stable is not None:
                                        pose_msg = Pose()
                                        pose_msg.position.x = res[0]
                                        pose_msg.position.y = res[1]
                                        pose_msg.position.z = res[2]
                                        
                                        pose_msg.orientation.x = q_stable[0]
                                        pose_msg.orientation.y = q_stable[1]
                                        pose_msg.orientation.z = q_stable[2]
                                        pose_msg.orientation.w = q_stable[3]
                                        self.pose_pub.publish(pose_msg)
                                        
                                        # 打印法向量观察其稳定性
                                        rospy.loginfo(f"⭐ [法向稳定版] Z向量: [{mean_z_vec[0]:.3f}, {mean_z_vec[1]:.3f}, {mean_z_vec[2]:.3f}]")

                                    self.is_ready_to_detect = False
                                    self.processed_bolts.append((int(res[0]), int(res[1])))
                                    
                                    cv2.drawMarker(draw_img, (int(res[0]), int(res[1])), (0, 255, 0), cv2.MARKER_CROSS, 30, 3)

                cv2.imshow("Bolt_Pose_Detect", draw_img)
                cv2.waitKey(1)
            rate.sleep()

    def image_callback(self, msg):
        self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

if __name__ == '__main__':
    try:
        node = BoltIntegratedNode()
        node.run()
    except rospy.ROSInterruptException: pass
