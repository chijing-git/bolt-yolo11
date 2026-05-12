#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import math  # 用于角度与弧度的转换
import numpy as np
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from rm_msgs.msg import MoveJ_P
import tf.transformations as tft

class BoltAlignDirect:
    def __init__(self):
        rospy.init_node('bolt_align_direct', anonymous=True)
        
        # ROS 话题通信设置
        self.pub_movej = rospy.Publisher('/rm_driver/MoveJ_P_Cmd', MoveJ_P, queue_size=10)
        self.pub_done = rospy.Publisher('/arm/task_done', Bool, queue_size=10)
        self.sub = rospy.Subscriber("/bolt_locate_base_pose", PoseStamped, self.callback)
        self.is_moving = False
        
        # 初始点坐标 (安全等待位)
        self.INIT_X, self.INIT_Y, self.INIT_Z = -0.011925, -0.147105, 0.454817
        self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW = -2.63, 0.056, 3.098  

        # 硬件 TCP 同轴补偿 (法兰盘到底端的距离 125mm)
        self.TCP_OFFSET = 0.125
        rospy.loginfo("[INIT] 专家级装配系统启动: 125mm物理同轴补偿 + 30°法兰相位补丁已挂载...")
        rospy.sleep(1.0) 

    def get_init_orientation(self):
        return tft.quaternion_from_euler(self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW)

    # ==========================================
    # 核心大脑：视觉四元数解析与物理相位补偿
    # ==========================================
    def calculate_safe_quaternion(self, orientation):
        # 1. 解析视觉传来的目标四元数，提取三轴方向
        q_in = [orientation.x, orientation.y, orientation.z, orientation.w]
        R_bolt = tft.quaternion_matrix(q_in)[:3, :3]
        X_b, Y_b, Z_b = R_bolt[:, 0], R_bolt[:, 1], R_bolt[:, 2]
        
        # 2. 极端斜率安全保护 (强制垂直下压)
        if np.dot(Z_b, np.array([0.0, 0.0, 1.0])) < 0.819: 
            rospy.logwarn("[安全警报] 螺栓表面过斜，已强制修正为垂直下压！")
            Z_b = np.array([0.0, 0.0, 1.0])
            Y_b = np.cross(Z_b, X_b)
            if np.linalg.norm(Y_b) < 1e-6: Y_b = np.array([0.0, 1.0, 0.0])
            Y_b /= np.linalg.norm(Y_b)
            X_b = np.cross(Y_b, Z_b)
            
        # 3. 计算机械臂所需的基础对齐姿态 (法兰盘 X 轴对准螺栓平边)
        Z_tool = -Z_b 
        X_tool = X_b
        Y_tool = np.cross(Z_tool, X_tool)
        
        rot_mat = np.eye(4)
        rot_mat[:3, 0], rot_mat[:3, 1], rot_mat[:3, 2] = X_tool, Y_tool, Z_tool
        q_base = tft.quaternion_from_matrix(rot_mat)
        
        # 4. 【专家级补丁】补偿真实套筒安装时的 30° 错位 (尖角 vs 平边)
        # 警告：如果在实机上发现套筒尖角依然死死顶住了螺栓的平边，
        # 说明旋转方向反了，请立刻将这里的 30.0 修改为 -30.0 ！！！
        offset_rad = math.radians(30.0) 
        q_offset = tft.quaternion_from_euler(0, 0, offset_rad)
        
        # 5. 将补丁叠加到最终姿态
        q_final = tft.quaternion_multiply(q_base, q_offset)
        
        return q_final

    def callback(self, msg):
        if self.is_moving: return
        self.is_moving = True
        try:
            self.execute_alignment_sequence(msg.pose)
        except Exception as e:
            rospy.logerr(f"执行出错: {e}")
        finally:
            self.is_moving = False

    def send_movej_p(self, x, y, z, q, speed=0.3, wait_time=3.5):
        """开环发送点位并死等执行完毕"""
        cmd = MoveJ_P()
        cmd.Pose.position.x, cmd.Pose.position.y, cmd.Pose.position.z = x, y, z
        cmd.Pose.orientation.x, cmd.Pose.orientation.y, cmd.Pose.orientation.z, cmd.Pose.orientation.w = q[0], q[1], q[2], q[3]
        cmd.speed = speed
        self.pub_movej.publish(cmd)
        rospy.sleep(wait_time) 

    def execute_alignment_sequence(self, visual_pose):
        # 获取视觉识别出的绝对坐标
        t_x, t_y, t_z = visual_pose.position.x, visual_pose.position.y, visual_pose.position.z
        
        q_init = self.get_init_orientation()
        q_action = self.calculate_safe_quaternion(visual_pose.orientation)

        # 提取目标姿态的法向量，用于计算退让点和补偿
        rot_mat = tft.quaternion_matrix(q_action)
        actual_n_x, actual_n_y, actual_n_z = -rot_mat[0, 2], -rot_mat[1, 2], -rot_mat[2, 2]

        # --------------------------------------------------
        # 数学计算：将法兰盘停在完美的位置，让 125mm 的套筒刚好怼进孔里
        # --------------------------------------------------
        actual_target_x = t_x + actual_n_x * self.TCP_OFFSET
        actual_target_y = t_y + actual_n_y * self.TCP_OFFSET
        actual_target_z = t_z + actual_n_z * self.TCP_OFFSET

        # 预对齐点：沿着法线往外退 12cm
        pre_x = actual_target_x + actual_n_x * 0.12
        pre_y = actual_target_y + actual_n_y * 0.12
        pre_z = actual_target_z + actual_n_z * 0.12

        # --------------------------------------------------
        # 执行工序
        # --------------------------------------------------
        rospy.loginfo("Step 1: 沿法线飞向目标上方预对齐点 (已叠加 30° 偏航补偿)")
        self.send_movej_p(pre_x, pre_y, pre_z, q_action, speed=0.05, wait_time=3.5)

        rospy.loginfo("Step 2: 沿法线平滑下降至螺栓口 (致命盲插点)")
        # 插入时留了 1cm (0.01) 余量，靠末端倒角和微小重力顺进去
        self.send_movej_p(actual_target_x + actual_n_x*0.01, actual_target_y + actual_n_y*0.01, actual_target_z + actual_n_z*0.01, q_action, speed=0.03, wait_time=5.0)
        
        rospy.loginfo("✅ 成功抵达目的地！[调试模式] 原地悬停停留 2.0 秒...")
        rospy.sleep(2.0) 

        rospy.loginfo("Step 3: 沿法线原路垂直拔出")
        self.send_movej_p(pre_x, pre_y, pre_z, q_action, speed=0.1, wait_time=3.5)

        rospy.loginfo("Step 4: 提升至安全高度")
        self.send_movej_p(pre_x, pre_y, self.INIT_Z, q_action, speed=0.1, wait_time=3.5)

        rospy.loginfo("Step 5: 恢复初始位姿")
        self.send_movej_p(self.INIT_X, self.INIT_Y, self.INIT_Z, q_init, speed=0.1, wait_time=3.5)

        self.pub_done.publish(True)
        rospy.loginfo("================ 一个完整的装配周期结束 ================")

if __name__ == '__main__':
    try:
        BoltAlignDirect()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
