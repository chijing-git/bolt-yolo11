#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机坐标系 → 机械臂基座坐标系 变换节点
基于 cam_to_pose_pointcloud_02.py 改造
增加 TF 查询缓存、超时降级重试、发布节流、四元数范数校验
"""

import rospy
import numpy as np
import tf
import tf.transformations as tft
from geometry_msgs.msg import PoseStamped


class CamToBaseTransformer:
    def __init__(self):
        rospy.init_node("cam_to_base_seg", anonymous=True)
        self.tf_listener = tf.TransformListener()

        # 手眼标定矩阵: 相机 → 末端 (cam_to_end)
        self.NPY_PATH = "/root/bolt_work/ruierman_ws/handeye_T_cam2gripper.npy"
        self.T_cam_to_end = self.load_handeye_matrix()

        self.base_frame = "base_link"
        self.tool_frame = "Link6"

        # TF 查询缓存: 同一时间戳的 TF 复用, 避免高频重复 lookup
        self._cached_tf_time = rospy.Time(0)
        self._cached_T_end_to_base = None
        self.TF_CACHE_TOLERANCE = rospy.Duration(0.01)  # 10ms 内复用缓存

        # 发布节流: 两次发布间隔不小于此值
        self.MIN_PUB_INTERVAL = rospy.Duration(0.1)
        self._last_pub_time = rospy.Time(0)

        # 四元数校验阈值
        self.QUAT_NORM_TOL = 1e-3

        self.sub_pose = rospy.Subscriber(
            "/bolt_detect/precise_pose", PoseStamped, self.pose_callback
        )
        self.pub_base = rospy.Publisher(
            "/bolt_locate_base_pose", PoseStamped, queue_size=10
        )
        rospy.loginfo("[INIT] 相机→基座 坐标变换节点 已就绪 (Seg 版)...")

    def load_handeye_matrix(self):
        """加载手眼标定矩阵 T_cam_to_end (4x4)"""
        try:
            T = np.load(self.NPY_PATH)
            if T.shape != (4, 4):
                rospy.logerr(f"[致命错误] 手眼矩阵维度异常: {T.shape}, 需要 (4,4)")
                exit(1)
            return T
        except Exception as e:
            rospy.logerr(f"[致命错误] 无法加载手眼矩阵: {e}")
            exit(1)

    def get_T_end_to_base(self, stamp):
        """
        获取末端坐标系 → 基座坐标系的变换矩阵。
        带缓存: 同一时间戳或时间差在容忍范围内直接复用上次结果。
        带降级: 获取失败时尝试用 tf_listener.getLatestCommonTime 降低精度要求重试。
        """
        # 先检查缓存是否命中
        if self._cached_T_end_to_base is not None:
            dt = abs((stamp - self._cached_tf_time).to_sec())
            if dt < self.TF_CACHE_TOLERANCE.to_sec():
                return self._cached_T_end_to_base

        try:
            # 正常查询 (超时 2s, 比旧版的 0.5s 更宽容)
            self.tf_listener.waitForTransform(
                self.base_frame, self.tool_frame, stamp, rospy.Duration(2.0)
            )
            (trans, rot) = self.tf_listener.lookupTransform(
                self.base_frame, self.tool_frame, stamp
            )
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException) as e:
            rospy.logwarn(f"TF 精确时间查找失败: {e}, 尝试降级查询")
            # 降级: 用最近一次公共时间重试
            try:
                latest_time = self.tf_listener.getLatestCommonTime(
                    self.base_frame, self.tool_frame
                )
                self.tf_listener.waitForTransform(
                    self.base_frame, self.tool_frame, latest_time, rospy.Duration(1.0)
                )
                (trans, rot) = self.tf_listener.lookupTransform(
                    self.base_frame, self.tool_frame, latest_time
                )
                rospy.loginfo("TF 降级查询成功")
            except Exception as e2:
                rospy.logwarn(f"TF 降级查询也失败: {e2}")
                return None

        T_end_to_base = tft.quaternion_matrix(rot)
        T_end_to_base[:3, 3] = trans

        # 更新缓存
        self._cached_T_end_to_base = T_end_to_base
        self._cached_tf_time = stamp

        return T_end_to_base

    def check_quaternion_integrity(self, q):
        """
        校验四元数范数是否接近 1.0。
        如果偏差过大说明上游数据有问题，应记录警告但不丢弃数据。
        """
        norm = np.linalg.norm(q)
        if abs(norm - 1.0) > self.QUAT_NORM_TOL:
            rospy.logwarn(f"四元数范数异常: {norm:.6f} (期望 1.0±{self.QUAT_NORM_TOL})")
            # 归一化修正
            q = q / norm
        return q

    def pose_callback(self, msg):
        sensor_time = msg.header.stamp

        # 提取相机坐标系下的位置和姿态
        P_cam = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z, 1.0
        ])
        q_cam_orig = np.array([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w
        ])
        q_cam = self.check_quaternion_integrity(q_cam_orig)

        # 获取末端 → 基座的变换矩阵
        T_end_to_base = self.get_T_end_to_base(sensor_time)
        if T_end_to_base is None:
            return

        # 链式变换: T_cam_to_base = T_end_to_base @ T_cam_to_end
        T_cam_to_base = T_end_to_base @ self.T_cam_to_end

        # 相机坐标系下的螺栓位姿矩阵
        T_bolt_cam = tft.quaternion_matrix(q_cam)
        T_bolt_cam[:3, 3] = P_cam[:3]

        # 变换到基座坐标系: T_bolt_base = T_cam_to_base @ T_bolt_cam
        T_bolt_base = T_cam_to_base @ T_bolt_cam

        q_base = tft.quaternion_from_matrix(T_bolt_base)
        q_base = self.check_quaternion_integrity(q_base)

        # 构建发布消息
        pub_msg = PoseStamped()
        pub_msg.header.stamp = sensor_time
        pub_msg.header.frame_id = self.base_frame
        pub_msg.pose.position.x = T_bolt_base[0, 3]
        pub_msg.pose.position.y = T_bolt_base[1, 3]
        pub_msg.pose.position.z = T_bolt_base[2, 3]
        pub_msg.pose.orientation.x = q_base[0]
        pub_msg.pose.orientation.y = q_base[1]
        pub_msg.pose.orientation.z = q_base[2]
        pub_msg.pose.orientation.w = q_base[3]

        # 发布节流检查
        now = rospy.Time.now()
        if (now - self._last_pub_time) < self.MIN_PUB_INTERVAL:
            return
        self._last_pub_time = now

        self.pub_base.publish(pub_msg)
        rospy.loginfo(
            f"跃迁成功! Base 坐标: "
            f"X={pub_msg.pose.position.x:.4f}, "
            f"Y={pub_msg.pose.position.y:.4f}, "
            f"Z={pub_msg.pose.position.z:.4f}"
        )


if __name__ == '__main__':
    try:
        CamToBaseTransformer()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass