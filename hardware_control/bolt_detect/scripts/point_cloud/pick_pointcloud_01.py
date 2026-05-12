#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
from geometry_msgs.msg import Pose
from std_msgs.msg import Bool
from rm_msgs.msg import MoveJ_P
import tf.transformations as tft

class BoltAlignDirect:
    def __init__(self):
        rospy.init_node('bolt_align_direct', anonymous=True)
        
        self.pub_movej = rospy.Publisher('/rm_driver/MoveJ_P_Cmd', MoveJ_P, queue_size=10)
        self.pub_done = rospy.Publisher('/arm/task_done', Bool, queue_size=10)
        self.sub = rospy.Subscriber("/bolt_locate_base_pose", Pose, self.callback)
        self.is_moving = False
        
        self.INIT_X, self.INIT_Y, self.INIT_Z = -0.011925, -0.147105, 0.454817
        self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW = -2.63, 0.056, 3.098  

        # --- 专家级注入：纯数学 TCP 硬件补偿 (单位：米) ---
        self.TCP_OFFSET = 0.188 

        rospy.loginfo("[INIT] 物理同轴补偿 & 掩码姿态节点已启动...")
        rospy.sleep(1.0) 

    def get_init_orientation(self):
        return tft.quaternion_from_euler(self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW)

    def calculate_dynamic_quaternion(self, normal_vec, yaw_target):
        # 修复点 1：强制声明为 float 类型，并抛弃 /= 写法
        N = np.array([normal_vec.x, normal_vec.y, normal_vec.z], dtype=float)
        N = N / np.linalg.norm(N)
        
        # 修复点 2：使用 0.0 明确浮点数身份
        cos_theta = np.dot(N, np.array([0.0, 0.0, 1.0]))
        if cos_theta < 0.819: 
            rospy.logwarn("[安全警报] 螺栓表面过斜，已强制修正为垂直下压！")
            N = np.array([0.0, 0.0, 1.0]) # 必须是浮点数

        Z_tool = -N 
        world_X = np.array([1.0, 0.0, 0.0])
        Y_tool = np.cross(Z_tool, world_X)
        if np.linalg.norm(Y_tool) < 1e-6: 
            Y_tool = np.cross(Z_tool, np.array([0.0, 1.0, 0.0]))
            
        # 修复点 3：抛弃 /= 写法
        Y_tool = Y_tool / np.linalg.norm(Y_tool)
        X_tool = np.cross(Y_tool, Z_tool)
        
        rot_mat = np.eye(4)
        rot_mat[:3, 0], rot_mat[:3, 1], rot_mat[:3, 2] = X_tool, Y_tool, Z_tool
        
        # 注入偏航角
        yaw_rot_mat = tft.rotation_matrix(yaw_target, (0, 0, 1))
        final_rot_mat = rot_mat @ yaw_rot_mat
        
        return tft.quaternion_from_matrix(final_rot_mat)

    def callback(self, msg):
        if self.is_moving: return
        self.is_moving = True
        try:
            self.execute_alignment_sequence(msg)
        except Exception as e:
            rospy.logerr(f"执行出错: {e}")
        finally:
            self.is_moving = False

    def send_movej_p(self, x, y, z, q, speed=0.3):
        cmd = MoveJ_P()
        cmd.Pose.position.x, cmd.Pose.position.y, cmd.Pose.position.z = x, y, z
        cmd.Pose.orientation.x, cmd.Pose.orientation.y, cmd.Pose.orientation.z, cmd.Pose.orientation.w = q[0], q[1], q[2], q[3]
        cmd.speed = speed
        self.pub_movej.publish(cmd)
        rospy.sleep(3.5) 

    def execute_alignment_sequence(self, visual_pose):
        t_x, t_y, t_z = visual_pose.position.x, visual_pose.position.y, visual_pose.position.z
        n_x, n_y, n_z = visual_pose.orientation.x, visual_pose.orientation.y, visual_pose.orientation.z
        
        yaw_target = visual_pose.orientation.w 
        
        q_init = self.get_init_orientation()
        q_action = self.calculate_dynamic_quaternion(visual_pose.orientation, yaw_target)

        # ==========================================================
        # 专家级降维打击：TCP 数学反向偏移补偿 (叠加安全修正后的法向)
        # ==========================================================
        # 注意：这里也必须提取修正后的法向 N，而不是直接用视觉传来的 n_x, n_y, n_z
        # 因为如果触发了安全修正，实际下压方向已经变成了纯粹的 [0,0,1]
        rot_mat = tft.quaternion_matrix(q_action)
        actual_n_x, actual_n_y, actual_n_z = -rot_mat[0, 2], -rot_mat[1, 2], -rot_mat[2, 2]

        actual_target_x = t_x + actual_n_x * self.TCP_OFFSET
        actual_target_y = t_y + actual_n_y * self.TCP_OFFSET
        actual_target_z = t_z + actual_n_z * self.TCP_OFFSET

        pre_x = actual_target_x + actual_n_x * 0.12
        pre_y = actual_target_y + actual_n_y * 0.12
        pre_z = actual_target_z + actual_n_z * 0.12

        rospy.loginfo("Step 1: 沿法线飞向目标上方预对齐点 (已叠加 188mm 硬件补偿与对准偏航角)")
        self.send_movej_p(pre_x, pre_y, pre_z, q_action, speed=0.05)

        rospy.loginfo("Step 2: 沿法线平滑下降至螺栓口 (盲插点)")
        self.send_movej_p(actual_target_x + actual_n_x*0.01, actual_target_y + actual_n_y*0.01, actual_target_z + actual_n_z*0.01, q_action, speed=0.03)
        
        rospy.loginfo("✅ 六角扳手盲插对准完毕，执行模拟拧紧...")
        rospy.sleep(2.0) 

        rospy.loginfo("Step 3: 沿法线原路垂直拔出")
        self.send_movej_p(pre_x, pre_y, pre_z, q_action, speed=0.1)

        rospy.loginfo("Step 4: 提升至安全高度脱困")
        self.send_movej_p(pre_x, pre_y, self.INIT_Z, q_action, speed=0.1)

        rospy.loginfo("Step 5: 恢复初始观察位姿")
        self.send_movej_p(self.INIT_X, self.INIT_Y, self.INIT_Z, q_init, speed=0.1)

        self.pub_done.publish(True)

if __name__ == '__main__':
    try:
        BoltAlignDirect()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
