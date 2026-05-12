#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import sys
import numpy as np
from geometry_msgs.msg import Point, Pose
from std_msgs.msg import Bool
from rm_msgs.msg import MoveJ_P
import tf.transformations as tft

class BoltAlignDirect:
    def __init__(self):
        rospy.init_node('bolt_align_direct', anonymous=True)
        
        self.pub_movej = rospy.Publisher('/rm_driver/MoveJ_P_Cmd', MoveJ_P, queue_size=10)
        self.pub_done = rospy.Publisher('/arm/task_done', Bool, queue_size=10)

        # 接收转换节点传来的基座系 6D 姿态
        self.sub = rospy.Subscriber("/bolt_locate_base_6d", Pose, self.callback)
        self.is_moving = False
        
        # ==========================================================
        # 1. 【初始观察位置与姿态】
        # ==========================================================
        self.INIT_X = -0.011925 
        self.INIT_Y = -0.147105
        self.INIT_Z = 0.454817
        self.INIT_ROLL  = -2.63  
        self.INIT_PITCH = 0.056  
        self.INIT_YAW   = 3.098  

        # ==========================================================
        # 2. 【机械臂最舒服的基础下压姿态】
        # (我们将以此为基准，进行无自转的纯倾角补偿！)
        # ==========================================================
        self.ACTION_ROLL  = -3.1415
        self.ACTION_PITCH = 0.000
        self.ACTION_YAW   = 3.1415

        rospy.loginfo("[INIT] 最小倾角补偿装配节点已启动，防麻花死锁机制已挂载。")
        rospy.sleep(1.0) 

    def get_init_orientation(self):
        return tft.quaternion_from_euler(self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW)

    def callback(self, msg):
        if self.is_moving: return
        
        if msg.position.z < -0.05: 
            return

        rospy.loginfo(f"⭐ 收到目标坐标: X={msg.position.x:.3f}, Y={msg.position.y:.3f}, Z={msg.position.z:.3f}")
        self.is_moving = True
        try:
            self.execute_alignment_sequence(msg)
        except Exception as e:
            rospy.logerr(f"执行出错: {e}")
        finally:
            self.is_moving = False

    def send_movej_p(self, x, y, z, q, speed=0.05): # 专家强调：依然保持极低速 0.05 测试！
        cmd = MoveJ_P()
        cmd.Pose.position.x, cmd.Pose.position.y, cmd.Pose.position.z = x, y, z
        cmd.Pose.orientation.x, cmd.Pose.orientation.y, cmd.Pose.orientation.z, cmd.Pose.orientation.w = q[0], q[1], q[2], q[3]
        cmd.speed = speed
        self.pub_movej.publish(cmd)
        rospy.sleep(3.5) 

    def execute_alignment_sequence(self, visual_target_pose):
        # 1. 获取平移坐标
        t_x = visual_target_pose.position.x
        t_y = visual_target_pose.position.y
        t_z = visual_target_pose.position.z
        q_init = self.get_init_orientation()

        # ==========================================================
        # 【专家级数学核心：最小旋转防麻花算法】
        # ==========================================================
        # a. 提取视觉传来的螺栓真实法向量 (目标 Z 轴)
        q_vision = [visual_target_pose.orientation.x, visual_target_pose.orientation.y, 
                    visual_target_pose.orientation.z, visual_target_pose.orientation.w]
        R_vision = tft.quaternion_matrix(q_vision)[:3, :3]
        z_target = R_vision[:, 2] 
        z_target = z_target / np.linalg.norm(z_target) # 归一化

        # b. 获取机械臂最舒服、绝对安全的垂直基础姿态 (当前 Z 轴)
        q_action_base = tft.quaternion_from_euler(self.ACTION_ROLL, self.ACTION_PITCH, self.ACTION_YAW)
        R_action_base = tft.quaternion_matrix(q_action_base)[:3, :3]
        z_current = R_action_base[:, 2]

        # c. 计算从当前 Z 轴到目标 Z 轴的“最短旋转路径” (叉乘求旋转轴，点乘求旋转角)
        v = np.cross(z_current, z_target)
        c = np.dot(z_current, z_target)
        s = np.linalg.norm(v)

        if s < 1e-5: # 如果倾角几乎为 0，不需要补偿
            R_final = R_action_base
            rospy.loginfo("法向量极度平行，维持基础安全姿态。")
        else:
            # 使用罗德里格斯旋转公式 (Rodrigues' rotation formula) 构建纯倾斜矩阵
            kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R_tilt = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))
            
            # 将纯倾斜矩阵叠加到我们舒服的基础姿态上！彻底抛弃视觉传来的瞎转的 X/Y 轴！
            R_final = R_tilt @ R_action_base
            rospy.loginfo("✅ 极简倾斜补偿计算完毕，自转已物理锁死！")

        # 将最终的安全旋转矩阵转换为四元数
        T_final = np.eye(4)
        T_final[:3, :3] = R_final
        q_action_safe_dynamic = tft.quaternion_from_matrix(T_final)
        # ==========================================================

        rospy.loginfo("Step 1: 直飞预对齐点 (仅施加倾角补偿，绝对不自转)")
        self.send_movej_p(t_x, t_y, t_z + 0.1, q_action_safe_dynamic, speed=0.05)

        rospy.loginfo("Step 2: 保持贴合姿态，平滑下压")
        self.send_movej_p(t_x, t_y, t_z + 0.010, q_action_safe_dynamic, speed=0.05)
        
        rospy.loginfo("✅ 动作执行完毕。")
        rospy.sleep(2.0) 

        rospy.loginfo("Step 3: 保持贴合姿态安全抬起")
        self.send_movej_p(t_x, t_y, t_z + 0.15, q_action_safe_dynamic, speed=0.05)

        rospy.loginfo("Step 4: 退回观察点，恢复相机视野")
        self.send_movej_p(self.INIT_X, self.INIT_Y, self.INIT_Z, q_init, speed=0.1)

        self.pub_done.publish(True)

if __name__ == '__main__':
    try:
        BoltAlignDirect()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
