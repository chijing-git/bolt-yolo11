#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import copy
import math  # [专家新增] 用于角度转弧度计算
import rospy
import numpy as np
import moveit_commander
from geometry_msgs.msg import PoseStamped, Pose
from std_msgs.msg import Bool
import tf.transformations as tft

class BoltAlignMoveIt:
    def __init__(self):
        # 必须先初始化 moveit_commander
        moveit_commander.roscpp_initialize(sys.argv)
        rospy.init_node('bolt_align_moveit', anonymous=True)
        
        # 初始化 MoveIt 规划组 (请将 "arm" 替换为你 MoveIt 配置中的实际规划组名称，如 "manipulator")
        self.arm_group = moveit_commander.MoveGroupCommander("arm")
        self.arm_group.set_max_velocity_scaling_factor(0.3)
        self.arm_group.set_max_acceleration_scaling_factor(0.3)
        
        self.pub_done = rospy.Publisher('/arm/task_done', Bool, queue_size=10)
        self.sub = rospy.Subscriber("/bolt_locate_base_pose", PoseStamped, self.callback)
        self.is_moving = False
        
        # 初始点坐标保持不变
        self.INIT_X, self.INIT_Y, self.INIT_Z = -0.011925, -0.147105, 0.454817
        self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW = -2.63, 0.056, 3.098  

        self.TCP_OFFSET = 0.125
        rospy.loginfo("[INIT] 物理同轴补偿已启动 (已升级为 MoveIt! 闭环直线插补引擎 + 物理相位补偿)...")
        rospy.sleep(1.0) 

    def get_init_orientation(self):
        return tft.quaternion_from_euler(self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW)

    # ==========================================
    # 专家级手术：在原四元数解析基础上，打入 30° 物理相位补偿补丁
    # ==========================================
    def calculate_safe_quaternion(self, orientation):
        q_in = [orientation.x, orientation.y, orientation.z, orientation.w]
        R_bolt = tft.quaternion_matrix(q_in)[:3, :3]
        X_b, Y_b, Z_b = R_bolt[:, 0], R_bolt[:, 1], R_bolt[:, 2]
        
        if np.dot(Z_b, np.array([0.0, 0.0, 1.0])) < 0.819: 
            rospy.logwarn("[安全警报] 螺栓表面过斜，已强制修正为垂直下压！")
            Z_b = np.array([0.0, 0.0, 1.0])
            Y_b = np.cross(Z_b, X_b)
            if np.linalg.norm(Y_b) < 1e-6: Y_b = np.array([0.0, 1.0, 0.0])
            Y_b /= np.linalg.norm(Y_b)
            X_b = np.cross(Y_b, Z_b)
            
        Z_tool = -Z_b 
        X_tool = X_b
        Y_tool = np.cross(Z_tool, X_tool)
        
        rot_mat = np.eye(4)
        rot_mat[:3, 0], rot_mat[:3, 1], rot_mat[:3, 2] = X_tool, Y_tool, Z_tool
        
        # 1. 算出原本完美对齐“平边”的基准四元数
        q_base = tft.quaternion_from_matrix(rot_mat)

        # 2. 补偿 30° 的物理安装错位 (尖角撞平边的相位差)
        # 注意：如果跑实机时发现反而卡得更死了，说明旋转方向反了，请把 30.0 改为 -30.0
        offset_rad = math.radians(30.0) 
        q_offset = tft.quaternion_from_euler(0, 0, offset_rad)
        
        # 3. 将补偿叠加到最终姿态中
        q_final = tft.quaternion_multiply(q_base, q_offset)
        
        return q_final

    def callback(self, msg):
        if self.is_moving: return
        self.is_moving = True
        try:
            self.execute_alignment_sequence(msg.pose)
        except Exception as e:
            rospy.logerr(f"执行出错: {e}")
            self.arm_group.stop() # 发生异常立刻急停
        finally:
            self.is_moving = False

    def move_to_pose(self, x, y, z, q, speed_factor=0.3, is_cartesian=False):
        """
        核心调度函数：自动切换 PTP(关节空间) 和 Cartesian(笛卡尔直线)
        """
        target_pose = Pose()
        target_pose.position.x, target_pose.position.y, target_pose.position.z = x, y, z
        target_pose.orientation.x, target_pose.orientation.y, target_pose.orientation.z, target_pose.orientation.w = q[0], q[1], q[2], q[3]
        
        self.arm_group.set_max_velocity_scaling_factor(speed_factor)
        
        if is_cartesian:
            # 执行极度平滑的绝对直线运动 (步进 eef_step=0.005m)
            waypoints = [target_pose]
            (plan, fraction) = self.arm_group.compute_cartesian_path(waypoints, eef_step=0.005, jump_threshold=0.0)
            if fraction < 0.95:
                raise RuntimeError(f"笛卡尔直线规划失败，完成度仅为 {fraction*100}%，为防止碰撞已紧急终止！")
            success = self.arm_group.execute(plan, wait=True)
        else:
            # 执行普通的关节空间运动 (自动避障)
            self.arm_group.set_pose_target(target_pose)
            success = self.arm_group.go(wait=True)
            self.arm_group.stop()
            self.arm_group.clear_pose_targets()
            
        if not success:
            raise RuntimeError("MoveIt 闭环执行报错，未能到达目标点！")

    def execute_alignment_sequence(self, visual_pose):
        t_x, t_y, t_z = visual_pose.position.x, visual_pose.position.y, visual_pose.position.z
        
        q_init = self.get_init_orientation()
        q_action = self.calculate_safe_quaternion(visual_pose.orientation)

        rot_mat = tft.quaternion_matrix(q_action)
        actual_n_x, actual_n_y, actual_n_z = -rot_mat[0, 2], -rot_mat[1, 2], -rot_mat[2, 2]

        actual_target_x = t_x + actual_n_x * self.TCP_OFFSET
        actual_target_y = t_y + actual_n_y * self.TCP_OFFSET
        actual_target_z = t_z + actual_n_z * self.TCP_OFFSET

        pre_x = actual_target_x + actual_n_x * 0.12
        pre_y = actual_target_y + actual_n_y * 0.12
        pre_z = actual_target_z + actual_n_z * 0.12

        # --------------------------------------------------
        # 动作序列执行 (不再使用死等 sleep，全程闭环确认)
        # --------------------------------------------------
        rospy.loginfo("Step 1: 飞向目标上方预对齐点 (关节空间避障飞行)")
        self.move_to_pose(pre_x, pre_y, pre_z, q_action, speed_factor=0.3, is_cartesian=False)

        rospy.loginfo("Step 2: 沿法线平滑下降至螺栓口 (强制笛卡尔绝对直线盲插)")
        # 开启 is_cartesian=True，确保 100% 垂直插入，杜绝拉弧碰撞
        self.move_to_pose(actual_target_x + actual_n_x*0.01, actual_target_y + actual_n_y*0.01, actual_target_z + actual_n_z*0.01, q_action, speed_factor=0.05, is_cartesian=True)
        
        rospy.loginfo("✅ 成功抵达目的地！原地悬停停留 2.0 秒...")
        rospy.sleep(2.0) # 仅在此处保留真实的业务等待

        rospy.loginfo("Step 3: 沿法线原路垂直拔出 (强制笛卡尔绝对直线抽出)")
        self.move_to_pose(pre_x, pre_y, pre_z, q_action, speed_factor=0.1, is_cartesian=True)

        rospy.loginfo("Step 4: 提升至安全高度")
        self.move_to_pose(pre_x, pre_y, self.INIT_Z, q_action, speed_factor=0.3, is_cartesian=False)

        rospy.loginfo("Step 5: 恢复初始位姿")
        self.move_to_pose(self.INIT_X, self.INIT_Y, self.INIT_Z, q_init, speed_factor=0.3, is_cartesian=False)

        self.pub_done.publish(True)

if __name__ == '__main__':
    try:
        BoltAlignMoveIt()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
