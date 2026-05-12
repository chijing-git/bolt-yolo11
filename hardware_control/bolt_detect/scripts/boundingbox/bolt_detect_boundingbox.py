#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from std_msgs.msg import Bool 
import collections
import os
import csv
from datetime import datetime

class BoltFinalPreciseNode:
    def __init__(self):
        rospy.init_node('bolt_final_precise_node', anonymous=False)
        self.bridge = CvBridge()
        
        # --- 全局配置区 ---
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best.pt'
        self.CONF_THRES = 0.50          # 降低门槛
        self.DEPTH_MIN = 0.15           
        self.DEPTH_MAX = 0.85           
        self.EXCLUSION_RADIUS = 30.0    
        self.CONSENSUS_RADIUS = 20.0    # 适当放大共识范围
        self.MIN_CONSENSUS_COUNT = 3    # 调试阶段降低稳定帧数要求
        
        # ！！！【同源实验数据记录配置】！！！
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.CURRENT_ALGO = "BoundingBox_Edge" # 算法标签：明确标识数据来源
        
        self.history_buffer = collections.deque(maxlen=15)
        self.processed_bolts = []
        self.is_ready_to_detect = True
        self.latest_color_frame = None
        self.latest_depth_image = None
        self.intrinsics = None
        
        # 初始化 CSV 表头
        self.init_csv_logger()
        
        self.model = YOLO(self.MODEL_PATH).to("cuda")
        
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)
        rospy.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo, self.info_callback)
        rospy.Subscriber('/arm/task_done', Bool, self.done_callback)
        self.coord_pub = rospy.Publisher("/bolt_detect/precise_point", Point, queue_size=10)
        
        rospy.loginfo(">>> [BoundingBox 数据记录版] 节点已启动，实验数据将自动写入 CSV")

    def init_csv_logger(self):
        """确保多个脚本写入同一个表格时不冲突"""
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Algorithm', 'Final_X_px', 'Final_Y_px', 'Final_Z_m', 'Std_X_px', 'Std_Y_px', 'Std_Z_m'])
        rospy.loginfo(f">>> 数据追踪器挂载完毕: {self.LOG_FILE}")

    def log_experiment_data(self, consensus_pts, final_res):
        """计算算法抖动误差并写入对比表"""
        try:
            pts_array = np.array(consensus_pts)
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

    def done_callback(self, msg):
        if msg.data:
            self.history_buffer.clear()
            self.processed_bolts = []
            self.is_ready_to_detect = True

    def info_callback(self, msg):
        if self.intrinsics is None:
            self.intrinsics = rs.intrinsics()
            self.intrinsics.width, self.intrinsics.height = msg.width, msg.height
            self.intrinsics.ppx, self.intrinsics.ppy = msg.K[2], msg.K[5]
            self.intrinsics.fx, self.intrinsics.fy = msg.K[0], msg.K[4]
            self.intrinsics.model = rs.distortion.none
            self.intrinsics.coeffs = [i for i in msg.D]

    def depth_callback(self, msg):
        self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")

    def image_callback(self, msg):
        self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def get_subpixel_center(self, roi_gray):
        h_roi, w_roi = roi_gray.shape[:2]
        gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=7)
        gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=7)
        mag = cv2.magnitude(gx, gy)
        _, th = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts: return None
        main_cnt = max(cnts, key=cv2.contourArea)
        pts = main_cnt.reshape(-1, 2).astype(np.float32)
        sub_pts = []
        for (x, y) in pts:
            xi, yi = int(x), int(y)
            if xi < 3 or yi < 3 or xi >= w_roi-4 or yi >= h_roi-4: continue
            gnorm = mag[yi, xi]
            if gnorm < 2.0: continue
            nx, ny = gx[yi, xi]/gnorm, gy[yi, xi]/gnorm
            s_vals = [mag[int(yi+s*ny), int(xi+s*nx)] for s in range(-3, 4)]
            denom = (2 * s_vals[3] - s_vals[2] - s_vals[4])
            if abs(denom) < 1e-6: continue
            delta = (s_vals[4] - s_vals[2]) / (2 * denom)
            sub_pts.append([x + delta*nx, y + delta*ny])
        if len(sub_pts) < 15: return None
        sub_pts = np.array(sub_pts)
        A = np.column_stack([sub_pts[:,0], sub_pts[:,1], np.ones(len(sub_pts))])
        b = sub_pts[:,0]**2 + sub_pts[:,1]**2
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return sol[0]/2, sol[1]/2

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
                    
                    # 深度采样
                    roi_depth = self.latest_depth_image[max(0,cy_b-2):min(h,cy_b+3), max(0,cx_b-2):min(w,cx_b+3)]
                    valid_depths = roi_depth[roi_depth > 0]
                    d_m = np.median(valid_depths) / 1000.0 if len(valid_depths) > 0 else 0
                    
                    if any(np.hypot(cx_b-ox, cy_b-oy) < self.EXCLUSION_RADIUS for ox, oy in self.processed_bolts):
                        continue
                    if not (self.DEPTH_MIN < d_m < self.DEPTH_MAX): continue

                    # --- 核心改进逻辑 ---
                    roi = cv2.cvtColor(self.latest_color_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                    refined = self.get_subpixel_center(roi)
                    
                    if refined:
                        px, py = x1 + refined[0], y1 + refined[1]
                        color = (0, 0, 255) # 拟合成功画红点
                    else:
                        px, py = cx_b, cy_b # 降级使用框中心
                        color = (0, 255, 255) # 拟合失败画黄点提示
                    
                    cv2.circle(draw_img, (int(px), int(py)), 4, color, -1)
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
                            rospy.loginfo(f">>> 目标锁定并发送坐标: {res} | 已写入 CSV")
                            cv2.drawMarker(draw_img, (int(res[0]), int(res[1])), (0, 255, 0), cv2.MARKER_CROSS, 30, 2)

                cv2.imshow("Bolt_Precise_Detect", draw_img)
                cv2.waitKey(1)
            rate.sleep()

if __name__ == '__main__':
    try:
        node = BoltFinalPreciseNode()
        node.run()
    except rospy.ROSInterruptException: pass