#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO-Seg 实例分割版：螺栓检测 + 3D 姿态估计
基于 boundingbox_pointcloud_04.py 改造
改用 YOLO 分割掩码替代 detection bbox + Otsu 二值化，直接获取螺栓头表面区域
"""

import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
import message_filters
import os
import csv
import time
from datetime import datetime, timedelta
import open3d as o3d
import tf.transformations as tft

# 2026-05-18: YOLO-Seg 版, 用实例分割掩码替代检测框 + Otsu 二值化


class BoltSegNode:
    """YOLO-Seg 实例分割驱动, 掩码直接提取螺栓表面 3D 几何与法向"""

    def __init__(self):
        rospy.init_node('bolt_seg_node', anonymous=False)
        self.bridge = CvBridge()

        # ---- 模型与路径 ----
        # 这里换成你训练好的 YOLO-Seg 权重 (yolo11n-seg.pt / best_seg.pt)
        self.MODEL_PATH = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/best_seg.pt'
        self.CONF_THRES = 0.75
        self.DEPTH_MIN = 0.10
        self.DEPTH_MAX = 0.85
        self.EXCLUSION_RADIUS = 30.0
        self.CONSENSUS_RADIUS = 20.0
        self.MIN_CONSENSUS_COUNT = 3

        # ---- 日志 ----
        self.LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'
        self.PERF_LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_performance_log.csv'
        self.CURRENT_ALGO = "YOLO_Seg_Mask_RANSAC_Quaternion"

        # ---- 状态机 ----
        # 用预分配的 numpy ring buffer 替代 deque, 减少中途 alloc
        self.BUFFER_SIZE = 15
        self.history_buffer = np.full((self.BUFFER_SIZE, 9), np.nan, dtype=np.float32)
        self.buffer_idx = 0
        self.buffer_count = 0

        self.processed_bolts = []
        self.is_ready_to_detect = True

        # ---- 相机数据 ----
        self.intrinsics = None
        self.latest_timestamp = None
        self.latest_frame_id = ""

        # ---- 预分配网格 (深度图分辨率 720x1280), 投影时直接用索引切片 ----
        self._u_grid = None
        self._v_grid = None

        self.init_csv_logger()
        self.init_perf_logger()
        self.model = YOLO(self.MODEL_PATH).to("cuda")

        # ---- ROS 通信: 用 message_filters 严格同步彩色和深度帧 ----
        self.done_sub = rospy.Subscriber('/arm/task_done', Bool, self.done_callback)
        self.pose_pub = rospy.Publisher("/bolt_detect/precise_pose", PoseStamped, queue_size=10)

        # 同步订阅: 只有颜色和深度的时间戳匹配时才触发回调
        color_sub = message_filters.Subscriber("/camera/color/image_raw", Image)
        depth_sub = message_filters.Subscriber("/camera/aligned_depth_to_color/image_raw", Image)
        info_sub = message_filters.Subscriber("/camera/aligned_depth_to_color/camera_info", CameraInfo)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub, info_sub],
            queue_size=5,
            slop=0.05  # 容忍 50ms 的时间差
        )
        self.sync.registerCallback(self.synced_callback)

        # ---- 科研数据落盘目录 ----
        self.PAPER_PCD_DIR = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/paper_figures/'
        if not os.path.exists(self.PAPER_PCD_DIR):
            os.makedirs(self.PAPER_PCD_DIR)

        # ---- 发布序号 ----
        self.pose_seq = 0

        rospy.loginfo(">>> [YOLO-Seg 分割版] 实例掩码 + RANSAC + 时序同步单回调 已启步...")

    # ================================================================
    # CSV 日志初始化
    # ================================================================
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

    def init_perf_logger(self):
        file_exists = os.path.isfile(self.PERF_LOG_FILE)
        with open(self.PERF_LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    'Timestamp', 'Process_Type',
                    'YOLO_Prep_ms', 'YOLO_Inference_ms', 'YOLO_NMS_ms',
                    'Mask_Extract_ms', 'RANSAC_ms',
                    '3D_PostProcess_ms', 'Sys_Total_ms', 'Sys_FPS'
                ])

    # ================================================================
    # 数据落盘
    # ================================================================
    def log_experiment_data(self, consensus_pts, final_res):
        try:
            pts_array = np.array(consensus_pts)
            std_dev = np.std(pts_array[:, :3], axis=0)
            beijing_time = datetime.utcnow() + timedelta(hours=8)
            timestamp = beijing_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            with open(self.LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    f"\t{timestamp}", self.CURRENT_ALGO,
                    round(final_res[2], 4), round(final_res[3], 4), round(final_res[4], 4),
                    round(final_res[5], 4), round(final_res[6], 4), round(final_res[7], 4),
                    round(std_dev[0], 4), round(std_dev[1], 4), round(std_dev[2], 4)
                ])
        except Exception as e:
            rospy.logerr(f"位姿数据记录失败: {e}")

    def log_performance_data(self, y_prep, y_inf, y_nms, mask_ms, ransac_ms,
                             post_ms, sys_total, sys_fps):
        try:
            beijing_time = datetime.utcnow() + timedelta(hours=8)
            timestamp = beijing_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            with open(self.PERF_LOG_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    f"\t{timestamp}", "YOLO_Seg_to_3D_RANSAC",
                    round(y_prep, 2), round(y_inf, 2), round(y_nms, 2),
                    round(mask_ms, 2), round(ransac_ms, 2),
                    round(post_ms, 2), round(sys_total, 2), round(sys_fps, 2)
                ])
        except Exception as e:
            rospy.logerr(f"性能数据记录失败: {e}")

    # ================================================================
    # 机械臂完成回调
    # ================================================================
    def done_callback(self, msg):
        if msg.data:
            self.history_buffer.fill(np.nan)
            self.buffer_idx = 0
            self.buffer_count = 0
            self.processed_bolts = []
            self.is_ready_to_detect = True

    # ================================================================
    # 内参一次性加载
    # ================================================================
    def load_intrinsics(self, msg):
        if self.intrinsics is not None:
            return
        self.intrinsics = rs.intrinsics()
        self.intrinsics.width, self.intrinsics.height = msg.width, msg.height
        intri_path = '/root/bolt_work/ruierman_ws/d435i_1280x720_intri.npz'
        try:
            calib_data = np.load(intri_path)
            K = calib_data['cameraMatrix']
            D = calib_data['distCoeffs'][0]
            self.intrinsics.fx = float(K[0, 0])
            self.intrinsics.fy = float(K[1, 1])
            self.intrinsics.ppx = float(K[0, 2])
            self.intrinsics.ppy = float(K[1, 2])
            self.intrinsics.model = rs.distortion.brown_conrady
            self.intrinsics.coeffs = [
                float(D[0]), float(D[1]), float(D[2]), float(D[3]), float(D[4])
            ]

            # 初始化全局像素网格, 后续深度投影直接取索引
            self._u_grid, self._v_grid = np.meshgrid(
                np.arange(msg.width),
                np.arange(msg.height)
            )

        except Exception as e:
            rospy.logerr(f"[致命错误] 内参挂载失败: {e}")
            exit(1)

    # ================================================================
    # 核心: 逐掩码角度提取 (替代原版 refine_center_and_angle)
    # 直接用分割 mask 求质心和轮廓旋转角, 删掉原版 30 行 CLAHE/Hough/Canny
    # ================================================================
    def extract_center_and_angle_from_mask(self, mask, x1, y1):
        """从分割掩码提取亚像素质心 + 基于轮廓的偏航角"""
        # mask 是 bbox 区域的 cropped mask, shape=(h_roi, w_roi)
        if mask is None or not np.any(mask):
            return None, None

        M = cv2.moments(mask.astype(np.uint8))
        if M["m00"] < 1.0:
            return None, None

        # 质心: bbox 左上角 + 掩码内部偏移
        cx = x1 + M["m10"] / M["m00"]
        cy = y1 + M["m01"] / M["m00"]

        # 找 mask 的外轮廓, 用 minAreaRect 取角度
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        yaw_rad = None
        if contours:
            # 取面积最大的轮廓
            cnt = max(contours, key=cv2.contourArea)
            if len(cnt) >= 5:
                rect = cv2.minAreaRect(cnt)
                angle_deg = rect[2]
                # minAreaRect 返回的角度: 水平轴与矩形第一条边的夹角 [-90,0)
                # 映射到 60° 对称 (六角螺栓)
                yaw_deg = angle_deg % 60
                yaw_rad = np.radians(yaw_deg)

        return (int(round(cx)), int(round(cy))), yaw_rad

    # ================================================================
    # 同步回调: 颜色 + 深度 + 内参一次性到达时全流程处理
    # ================================================================
    def synced_callback(self, color_msg, depth_msg, info_msg):
        sys_start_time = time.time()

        # 加载内参 (只执行一次)
        self.load_intrinsics(info_msg)

        color_img = self.bridge.imgmsg_to_cv2(color_msg, "bgr8")
        depth_img = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
        self.latest_timestamp = color_msg.header.stamp
        self.latest_frame_id = color_msg.header.frame_id

        draw_img = color_img.copy()
        h, w = depth_img.shape

        # ---- YOLO 推理 ----
        results = self.model(draw_img, verbose=False, conf=self.CONF_THRES, imgsz=640)

        speed_dict = results[0].speed
        yolo_prep = speed_dict.get('preprocess', 0)
        yolo_inf = speed_dict.get('inference', 0)
        yolo_nms = speed_dict.get('postprocess', 0)
        yolo_total_ms = yolo_prep + yolo_inf + yolo_nms

        post_start_time = time.time()

        # ---- 检查是否有分割结果 ----
        if results[0].masks is None:
            self._render_perf(draw_img, yolo_total_ms, 0, 0, sys_start_time)
            cv2.imshow("Bolt_Seg_Detect", draw_img)
            cv2.waitKey(1)
            return

        masks_data = results[0].masks.data  # shape: (N, H, W), 值范围 [0,1]
        boxes_data = results[0].boxes

        for i, box in enumerate(boxes_data):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].cpu().item()

            cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(draw_img, f"Conf: {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # ---- 取 bbox 区域的掩码 ----
            mask_full = masks_data[i].cpu().numpy()  # (H_img, W_img)
            mask_roi = mask_full[y1:y2, x1:x2]
            mask_roi_bin = (mask_roi > 0.5).astype(np.uint8)

            if not np.any(mask_roi_bin):
                continue

            # ---- 从 mask 直接提取质心和偏航角 ----
            t_mask_start = time.time()
            center_2d, yaw_rad = self.extract_center_and_angle_from_mask(mask_roi_bin, x1, y1)
            mask_extract_ms = (time.time() - t_mask_start) * 1000.0

            if center_2d is None or yaw_rad is None:
                cv2.putText(draw_img, "ANGLE LOSS!", (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                continue

            cx_b, cy_b = center_2d

            # ---- 排重: 已抓过的螺栓不再处理 ----
            if any(np.hypot(cx_b - ox, cy_b - oy) < self.EXCLUSION_RADIUS
                   for ox, oy in self.processed_bolts):
                cv2.putText(draw_img, "IGNORED", (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                continue

            # ---- 掩码有效区域深度投影 ----
            roi_depth = depth_img[y1:y2, x1:x2]
            if roi_depth.size == 0:
                continue

            # 掩码内缩 1px 替代原版形态学腐蚀, 去除分割边界可能的深度误匹配
            mask_eroded = mask_roi_bin.copy()
            kernel = np.ones((3, 3), np.uint8)
            mask_eroded = cv2.erode(mask_eroded, kernel, iterations=1)

            z_raw = roi_depth / 1000.0
            depth_valid = (z_raw > self.DEPTH_MIN) & (z_raw < self.DEPTH_MAX) & (z_raw > 0.001)
            valid_mask = (mask_eroded > 0) & depth_valid

            if not np.any(valid_mask):
                continue

            # ---- 利用预分配网格直接索引, 减少 alloc ----
            # 全局坐标切片
            u_roi = self._u_grid[y1:y2, x1:x2][valid_mask]
            v_roi = self._v_grid[y1:y2, x1:x2][valid_mask]
            z_vals = z_raw[valid_mask]

            x_vals = (u_roi - self.intrinsics.ppx) * z_vals / self.intrinsics.fx
            y_vals = (v_roi - self.intrinsics.ppy) * z_vals / self.intrinsics.fy
            points_3d = np.column_stack((x_vals, y_vals, z_vals))

            if len(points_3d) < 15:
                continue

            # ---- RANSAC 平面拟合 ----
            t_ransac_start = time.time()
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_3d)

            try:
                plane_model, inliers = pcd.segment_plane(
                    distance_threshold=0.002, ransac_n=3, num_iterations=1000
                )
            except Exception:
                continue

            if len(inliers) < 10:
                continue

            ransac_ms = (time.time() - t_ransac_start) * 1000.0

            a, b, c, d = plane_model
            normal = np.array([a, b, c])
            if normal[2] > 0:
                normal = -normal
            normal /= np.linalg.norm(normal)

            inlier_pts = np.asarray(pcd.points)[inliers]
            center_3d = np.mean(inlier_pts, axis=0)

            cv2.circle(draw_img, (cx_b, cy_b), 4, (0, 0, 255), -1)

            # ---- 写入 ring buffer ----
            self.history_buffer[self.buffer_idx] = [
                cx_b, cy_b,
                center_3d[0], center_3d[1], center_3d[2],
                normal[0], normal[1], normal[2],
                yaw_rad
            ]
            self.buffer_idx = (self.buffer_idx + 1) % self.BUFFER_SIZE
            self.buffer_count = min(self.buffer_count + 1, self.BUFFER_SIZE)

            # ---- 共识滤波 ----
            if self.is_ready_to_detect and self.buffer_count >= self.MIN_CONSENSUS_COUNT:
                # 取 buffer 中最近 buffer_count 条记录
                valid_mask_buf = ~np.isnan(self.history_buffer[:, 0])
                buf = self.history_buffer[valid_mask_buf]

                # 筛选与当前中心距离在共识半径内的历史帧
                consensus = buf[
                    np.hypot(buf[:, 0] - cx_b, buf[:, 1] - cy_b) < self.CONSENSUS_RADIUS
                ]
                if len(consensus) >= self.MIN_CONSENSUS_COUNT:
                    res = np.mean(consensus, axis=0)

                    # 角度共识: 乘 6 映射到全圆再平均, 解决 0° ↔ 60° 跳变
                    yaw_rads = consensus[:, 8]
                    mapped = yaw_rads * 6.0
                    mean_mapped = np.arctan2(np.mean(np.sin(mapped)),
                                             np.mean(np.cos(mapped)))
                    res[8] = (mean_mapped / 6.0) % (np.pi / 3.0)

                    # 构造四元数
                    Z_c = np.array([res[5], res[6], res[7]])
                    Z_c /= np.linalg.norm(Z_c)
                    v_img = np.array([np.cos(res[8]), np.sin(res[8]), 0.0])
                    X_c = v_img - np.dot(v_img, Z_c) * Z_c
                    if np.linalg.norm(X_c) < 1e-6:
                        X_c = np.array([1.0, 0.0, 0.0])
                    X_c /= np.linalg.norm(X_c)
                    Y_c = np.cross(Z_c, X_c)

                    T_cam = np.eye(4)
                    T_cam[:3, :3] = np.column_stack((X_c, Y_c, Z_c))
                    q_cam = tft.quaternion_from_matrix(T_cam)

                    # 发布
                    pose_msg = PoseStamped()
                    pose_msg.header.stamp = self.latest_timestamp
                    pose_msg.header.frame_id = self.latest_frame_id
                    pose_msg.header.seq = self.pose_seq
                    self.pose_seq += 1
                    pose_msg.pose.position.x = res[2]
                    pose_msg.pose.position.y = res[3]
                    pose_msg.pose.position.z = res[4]
                    pose_msg.pose.orientation.x = q_cam[0]
                    pose_msg.pose.orientation.y = q_cam[1]
                    pose_msg.pose.orientation.z = q_cam[2]
                    pose_msg.pose.orientation.w = q_cam[3]

                    self.pose_pub.publish(pose_msg)
                    self.is_ready_to_detect = False
                    self.processed_bolts.append((cx_b, cy_b))

                    self.log_experiment_data(consensus, res)
                    rospy.loginfo(f"锁定螺栓: Z={res[4]:.4f}m, "
                                  f"法向=({normal[0]:.3f},{normal[1]:.3f},{normal[2]:.3f})")

            else:
                mask_extract_ms = 0
                ransac_ms = 0

        # ---- 性能结算 ----
        post_end_time = time.time()
        postprocess_ms = (post_end_time - post_start_time) * 1000.0
        sys_end_time = time.time()
        sys_total_ms = (sys_end_time - sys_start_time) * 1000.0
        sys_fps = 1000.0 / sys_total_ms if sys_total_ms > 0 else 0.0

        self.log_performance_data(yolo_prep, yolo_inf, yolo_nms,
                                  mask_extract_ms, ransac_ms,
                                  postprocess_ms, sys_total_ms, sys_fps)

        # ---- 渲染监控面板 ----
        self._render_perf(draw_img, yolo_total_ms, postprocess_ms, sys_fps, sys_start_time)

        cv2.imshow("Bolt_Seg_Detect", draw_img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            self.processed_bolts.clear()
            self.history_buffer.fill(np.nan)
            self.buffer_idx = 0
            self.buffer_count = 0
            self.is_ready_to_detect = True
            rospy.logwarn("[手动] 已清空已处理螺栓名单")
        elif key == ord('q'):
            rospy.signal_shutdown("用户请求退出")

    def _render_perf(self, img, yolo_ms, post_ms, fps, sys_start_time):
        """在画面左上角叠加性能信息"""
        cv2.putText(img, f"YOLO Total: {yolo_ms:.1f}ms", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(img, f"3D Process: {post_ms:.1f}ms", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
        cv2.putText(img, f"Sys FPS: {fps:.1f} ({1000.0/fps:.1f}ms)" if fps > 0 else "FPS: --",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


if __name__ == '__main__':
    try:
        node = BoltSegNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass