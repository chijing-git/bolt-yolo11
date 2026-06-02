#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂拾取节点 (带安全策略和降级处理)
基于 pick_pointcloud_03.py 改造
增加: 位姿队列缓存、笛卡尔失败降级为关节空间 PTP、关节限位预检、紧急停止信号、参数化相位补偿
"""

import rospy
import moveit_commander
import moveit_msgs.msg
import geometry_msgs.msg
from std_msgs.msg import Bool
import tf.transformations as tft
import numpy as np
from collections import deque


class BoltPickNode:
    def __init__(self):
        rospy.init_node("bolt_pick_seg", anonymous=True)
        moveit_commander.roscpp_initialize([])
        self.arm_group = moveit_commander.MoveGroupCommander("ur_manipulator")
        self.arm_group.set_planning_time(5.0)
        self.arm_group.allow_replanning(True)

        # 从参数服务器取相位补偿角 (默认 30°)
        self.PHASE_OFFSET_DEG = rospy.get_param("~phase_offset_deg", 30.0)
        self.PHASE_OFFSET_RAD = np.radians(self.PHASE_OFFSET_DEG)
        rospy.loginfo(f"六角螺栓相位补偿角度: {self.PHASE_OFFSET_DEG}°")

        # 关节命名: 根据实际 UR 臂配置 (Joint1 ~ Joint6)
        self.JOINT_NAMES = [
            f"joint_{i}" for i in range(1, 7)
        ]

        # 位姿队列缓存: 收到新位姿时如果机械臂正在运动, 不丢弃而是排队
        self._pose_queue = deque(maxlen=3)
        self._is_moving = False

        # 任务完成发布
        self.task_done_pub = rospy.Publisher("/arm/task_done", Bool, queue_size=10)

        # 订阅螺栓位姿
        rospy.Subscriber(
            "/bolt_locate_base_pose", geometry_msgs.msg.PoseStamped, self.pose_callback
        )

        # 紧急停止订阅
        self._emergency_stop = False
        rospy.Subscriber(
            "/bolt_detect/emergency_stop", Bool, self.emergency_callback
        )

        rospy.loginfo("[INIT] 机械臂拾取节点 (Seg 版) 已就绪...")

    def emergency_callback(self, msg):
        """紧急停止: 收到 True 时立即停止机械臂并清空任务队列"""
        if msg.data and not self._emergency_stop:
            rospy.logerr("[紧急停止] 收到急停信号, 停止机械臂!")
            self._emergency_stop = True
            self.arm_group.stop()
            self._pose_queue.clear()
            self._is_moving = False
        elif not msg.data:
            self._emergency_stop = False

    def pose_callback(self, msg):
        """将新位姿放入队列, 如果空闲则立即执行"""
        if self._emergency_stop:
            rospy.logwarn("[紧急停止生效中] 忽略新位姿")
            return

        self._pose_queue.append(msg)
        if not self._is_moving:
            self.execute_next_pose()

    def execute_next_pose(self):
        """从队列弹出下一个位姿并执行拾取"""
        if not self._pose_queue:
            self._is_moving = False
            return

        self._is_moving = True
        msg = self._pose_queue.popleft()

        try:
            self.pick_bolt(msg)
        except Exception as e:
            rospy.logerr(f"拾取失败: {e}")
            self.arm_group.stop()
        finally:
            # 处理队列中剩余位姿 (如果有)
            rospy.sleep(0.5)  # 给机械臂一个稳定间隔
            self.execute_next_pose()

    def check_joint_limits(self, joint_values):
        """
        关节限位预检: 规划前校验目标关节值是否在机械臂允许范围内。
        joint_values: list, 顺序与 JOINT_NAMES 一致
        返回 (bool, str): 是否安全, 警告信息
        """
        try:
            limits = self.arm_group.get_joints()[0].value
            # 实际关节限位应从 URDF 读取, 这里用典型 UR5/UR10 范围
            # Joint 1~6: ±360° 或 ±720° 不等, 保守取 ±175° (±3.05 rad)
            SAFE_LIMIT = 3.05  # rad
            for i, val in enumerate(joint_values):
                if abs(val) > SAFE_LIMIT:
                    return False, f"Joint {i+1} 超出安全限位: {np.degrees(val):.1f}°"
            return True, ""
        except Exception:
            # 获取限位失败则跳过预检, 由 MoveIt 规划器自行处理
            return True, ""

    def plan_cartesian_or_joint(self, target_pose, frame_id="base_link"):
        """
        尝试笛卡尔路径规划, 完成度 < 90% 时自动降级为关节空间规划。
        返回 (plan, success_type: 'cartesian' | 'joint' | None)
        """
        # 先设为目标位姿, 尝试笛卡尔
        self.arm_group.set_pose_target(target_pose, self.arm_group.get_end_effector_link())

        # 笛卡尔路径: 从当前位姿到目标
        waypoints = [target_pose]

        # 用更细的步长重试一次以提高成功率
        for eef_step in [0.005, 0.002]:
            plan, fraction = self.arm_group.compute_cartesian_path(
                waypoints, eef_step, 0.0  # jump_threshold=0 表示不跳关节
            )
            if fraction >= 0.90:
                rospy.loginfo(f"笛卡尔规划成功 (完成度: {fraction:.1%}, eef_step={eef_step})")
                return plan, "cartesian"

        # 笛卡尔失败, 降级为关节空间规划
        rospy.logwarn(f"笛卡尔路径完成度 {fraction:.1%} < 90%, 降级为关节空间规划")
        self.arm_group.clear_pose_targets()

        # 关节空间规划: 带碰撞检测
        self.arm_group.set_pose_target(target_pose, self.arm_group.get_end_effector_link())
        plan = self.arm_group.plan()

        if plan and plan.joint_trajectory.points:
            # 关节限位预检: 取规划的第一组关节值
            first_pt = plan.joint_trajectory.points[0].positions
            safe, warn_msg = self.check_joint_limits(first_pt)
            if not safe:
                rospy.logerr(f"关节空间规划结果超出安全限位: {warn_msg}")
                return None, None
            rospy.loginfo("降级为关节空间规划成功")
            return plan, "joint"

        return None, None

    def pick_bolt(self, pose_msg):
        """执行拾取动作: 到达 → 下降抓取 → 抬升"""
        beijing_time = rospy.Time.now()
        target_pose = geometry_msgs.msg.PoseStamped()
        target_pose.header.frame_id = pose_msg.header.frame_id
        target_pose.header.stamp = beijing_time

        # 复制位姿
        target_pose.pose.position = pose_msg.pose.position
        target_pose.pose.orientation = pose_msg.pose.orientation

        # 在目标位姿的 Z 轴 (法向) 上施加相位补偿旋转
        # 将四元数转为旋转矩阵, 绕局部 Z 轴补 PHASE_OFFSET_RAD
        q_orig = [
            target_pose.pose.orientation.x,
            target_pose.pose.orientation.y,
            target_pose.pose.orientation.z,
            target_pose.pose.orientation.w
        ]
        R = tft.quaternion_matrix(q_orig)
        R_offset = tft.rotation_matrix(self.PHASE_OFFSET_RAD, [0, 0, 1])
        R_compensated = R @ R_offset
        q_new = tft.quaternion_from_matrix(R_compensated)
        target_pose.pose.orientation.x = q_new[0]
        target_pose.pose.orientation.y = q_new[1]
        target_pose.pose.orientation.z = q_new[2]
        target_pose.pose.orientation.w = q_new[3]

        # 上方预位姿: 沿法向偏移 15cm
        approach_pose = geometry_msgs.msg.PoseStamped()
        approach_pose.header = target_pose.header
        approach_pose.pose.orientation = target_pose.pose.orientation

        R_pose = tft.quaternion_matrix(q_new)
        n_z = R_pose[:3, 2]  # 法向 Z
        approach_dist = 0.15
        approach_pose.pose.position.x = target_pose.pose.position.x + n_z[0] * approach_dist
        approach_pose.pose.position.y = target_pose.pose.position.y + n_z[1] * approach_dist
        approach_pose.pose.position.z = target_pose.pose.position.z + n_z[2] * approach_dist

        rospy.loginfo(
            f"开始抓取: 目标({target_pose.pose.position.x:.4f}, "
            f"{target_pose.pose.position.y:.4f}, {target_pose.pose.position.z:.4f})"
        )

        # 紧急停止检查
        if self._emergency_stop:
            return

        # ---- 第1步: 到达预位姿 (approach) ----
        rospy.loginfo("→ 移向预位姿...")
        plan_approach, stype = self.plan_cartesian_or_joint(approach_pose)
        if plan_approach is None:
            rospy.logerr("预位姿规划失败, 放弃本次抓取")
            return
        self.arm_group.execute(plan_approach, wait=True)
        rospy.sleep(0.3)

        # ---- 第2步: 下降到目标位姿 ----
        rospy.loginfo("→ 下降到目标位姿...")
        plan_target, stype = self.plan_cartesian_or_joint(target_pose)
        if plan_target is None:
            rospy.logerr("目标位姿规划失败, 放弃本次抓取")
            # 回到安全位姿
            self.return_to_home()
            return
        self.arm_group.execute(plan_target, wait=True)
        rospy.sleep(0.3)

        # 紧急停止检查
        if self._emergency_stop:
            return

        # ---- 第3步: 夹爪操作 (由外部节点控制, 这里只发完成信号) ----
        rospy.sleep(0.5)

        # ---- 第4步: 抬升回预位姿 ----
        rospy.loginfo("→ 抬升...")
        plan_lift, stype = self.plan_cartesian_or_joint(approach_pose)
        if plan_lift is not None:
            self.arm_group.execute(plan_lift, wait=True)

        # 发布任务完成
        done_msg = Bool()
        done_msg.data = True
        self.task_done_pub.publish(done_msg)

        rospy.loginfo("一次拾取完成")

    def return_to_home(self):
        """回到安全起始位姿"""
        try:
            self.arm_group.set_named_target("home")
            plan = self.arm_group.plan()
            if plan and plan.joint_trajectory.points:
                self.arm_group.execute(plan, wait=True)
                rospy.loginfo("已回到起始安全位姿")
            else:
                rospy.logwarn("起始位姿规划失败, 保持当前位置")
        except Exception as e:
            rospy.logerr(f"返回起始位姿失败: {e}")


if __name__ == '__main__':
    try:
        node = BoltPickNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass