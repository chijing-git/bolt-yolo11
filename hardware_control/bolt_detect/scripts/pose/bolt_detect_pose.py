#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from ultralytics import YOLO
import collections
import os
import csv
from datetime import datetime

class BoltIntegratedNode:
    def __init__(self):
        rospy.init_node('bolt_integrated_detect_node', anonymous=False)
        self.bridge = CvBridge()
        
        # ==========================================================
        # 【全局参数配置区】 (保持稳定跑通参数)
        # ==========================================================
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bestpose02_0309.pt'
        self.CONF_THRES = 0.50          
        self.DEPTH_MIN = 0.15           
        self.DEPTH_MAX = 0.85           
        self.EXCLUSION_RADIUS = 30.0    
        self.CONSENSUS_RADIUS = 20.0    
        self.MIN_CONSENSUS_COUNT = 3    
        self.SUBPIX_WIN_SIZE = (5, 5)   

        # ！！！【同源实验数据记录配置】！！！
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "Pose_Topology_6Points" # 算法标签：明确标识数据来源
        # ==========================================================
        
        self.history_buffer = collections.deque(maxlen=15)
        self.processed_bolts = []
        self.is_ready_to_detect = True
        self.latest_color_frame = None
        self.latest_depth_image = None
        self.intrinsics = None
        
        # 初始化 CSV 表头
        self.init_csv_logger()
        
        self.model = YOLO(self.MODEL_PATH).to("cuda")
        
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback, queue_size=1)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback, queue_size=1)
        rospy.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo, self.info_callback)
        rospy.Subscriber("/arm/task_done", Bool, self.task_done_callback)
        
        self.coord_pub = rospy.Publisher("/bolt_detect/precise_point", Point, queue_size=10)
        
        cv2.namedWindow("Bolt_Pose_Detect", cv2.WINDOW_NORMAL)
        cv2.startWindowThread()
        rospy.loginfo(">>> [Pose 拓扑数据记录版] 节点已就绪，实验数据将写入 CSV")

    def init_csv_logger(self):
        """确保多个脚本写入同一个表格时不冲突"""
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Algorithm', 'Final_X_px', 'Final_Y_px', 'Final_Z_m', 'Std_X_px', 'Std_Y_px', 'Std_Z_m'])
        rospy.loginfo(f">>> 数据追踪器挂载完毕: {self.LOG_FILE}")

    def log_experiment_data(self, consensus_pts, final_res):
        """记录时间、算法标识及算法抖动误差"""
        try:
            pts_array = np.array(consensus_pts)
            # 计算这一批稳定点在各个轴上的标准差 (反映反光环境下的抖动剧烈程度)
            std_dev = np.std(pts_array, axis=0) 
            
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, 
                    self.CURRENT_ALGO, 
                    round(final_res[0], 2), round(final_res[1], 2), round(final_res[2], 4),
                    round(std_dev[0], 2), round(std_dev[1], 2), round(std_dev[2], 4)
                ])
        except Exception as e:
            rospy.logerr(f"数据记录失败: {e}")

    def task_done_callback(self, msg):
        if msg.data:
            self.history_buffer.clear()
            self.processed_bolts = []
            self.is_ready_to_detect = True
            rospy.loginfo(">>> 机械臂任务完成，开启下一轮 Pose 识别")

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
        """尝试高精度亚像素拟合"""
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

    def run(self):
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None and self.intrinsics is not None and self.latest_depth_image is not None:
                draw_img = self.latest_color_frame.copy()
                gray_img = cv2.cvtColor(draw_img, cv2.COLOR_BGR2GRAY)
                
                results = self.model(draw_img, verbose=False, conf=self.CONF_THRES, imgsz=960)
                h, w = self.latest_depth_image.shape
                
                for result in results:
                    if result.keypoints is not None and len(result.keypoints.data) > 0:
                        for kpts_tensor in result.keypoints.data:
                            kpts = kpts_tensor.cpu().numpy()
                            valid_pts = kpts[:, :2]
                            if len(valid_pts) == 0: continue
                            
                            cx_b = int(np.mean(valid_pts[:, 0]))
                            cy_b = int(np.mean(valid_pts[:, 1]))
                            
                            # 深度采样容错
                            roi_depth = self.latest_depth_image[max(0,cy_b-2):min(h,cy_b+3), max(0,cx_b-2):min(w,cx_b+3)]
                            valid_depths = roi_depth[roi_depth > 0]
                            d_m = np.median(valid_depths) / 1000.0 if len(valid_depths) > 0 else 0
                            
                            if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts):
                                continue
                            if not (self.DEPTH_MIN < d_m < self.DEPTH_MAX): 
                                continue

                            # 核心改进：几何拓扑计算逻辑
                            px, py = cx_b, cy_b 
                            color = (0, 255, 255) # 默认黄点：检测框中心(保底)
                            
                            if len(valid_pts) >= 6:
                                top6_pts = valid_pts[:6]
                                center_sub, refined_pts = self.refine_and_get_hexagon_center(gray_img, top6_pts)
                                
                                if center_sub is not None:
                                    px, py = center_sub
                                    color = (0, 0, 255) # 极高精度：亚像素中心(红点)
                                    for pt in refined_pts:
                                        cv2.circle(draw_img, (int(pt[0]), int(pt[1])), 2, (0, 255, 255), -1)
                                else:
                                    # 亚像素失败，直接算 YOLO 预测出的 6 个角的几何中心
                                    px = np.mean(top6_pts[:, 0])
                                    py = np.mean(top6_pts[:, 1])
                                    color = (0, 165, 255) # 高精度：6角拓扑计算中心(橙点)
                                    for pt in top6_pts:
                                        cv2.circle(draw_img, (int(pt[0]), int(pt[1])), 2, (255, 255, 0), -1)
                            
                            cv2.circle(draw_img, (int(px), int(py)), 5, color, -1)
                            self.history_buffer.append((px, py, d_m))
                            
                            if self.is_ready_to_detect:
                                consensus = [pt for pt in self.history_buffer if np.hypot(px-pt[0], py-pt[1]) < self.CONSENSUS_RADIUS]
                                if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                                    res = np.mean(consensus, axis=0)
                                    
                                    # --- 记录实验数据 ---
                                    self.log_experiment_data(consensus, res)
                                    
                                    self.coord_pub.publish(Point(x=res[0], y=res[1], z=res[2]))
                                    self.is_ready_to_detect = False
                                    self.processed_bolts.append((int(res[0]), int(res[1])))
                                    
                                    rospy.loginfo(f"⭐ Pose 锁定发送坐标: {res} | 已写入 CSV")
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
