#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import sys
from geometry_msgs.msg import Point
from std_msgs.msg import Bool
from rm_msgs.msg import MoveJ_P
import tf.transformations as tft

class BoltAlignDirect:
    def __init__(self):
        rospy.init_node('bolt_align_direct', anonymous=True)
        
        # 发布者：现在只需要关节空间运动 (彻底抛弃直线插补 MoveL)
        self.pub_movej = rospy.Publisher('/rm_driver/MoveJ_P_Cmd', MoveJ_P, queue_size=10)
        
        # 发布者：任务完成反馈，通知视觉节点解锁
        self.pub_done = rospy.Publisher('/arm/task_done', Bool, queue_size=10)

        # 订阅：坐标转换后的基座坐标
        self.sub = rospy.Subscriber("/bolt_locate_base", Point, self.callback)
        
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
        # 2. 【动作执行姿态】（就近原则，防止 360 度自转）
        # ==========================================================
        self.ACTION_ROLL  = -3.1415
        self.ACTION_PITCH = 0.000
        self.ACTION_YAW   = 3.1415

        rospy.loginfo("[INIT] 极简自动化对齐节点已启动，全程采用平滑关节插补 (MoveJ_P)。")
        rospy.sleep(1.0) 

    def get_orientation(self, mode="INIT"):
        """获取指定模式下的四元数"""
        if mode == "ACTION":
            q = tft.quaternion_from_euler(self.ACTION_ROLL, self.ACTION_PITCH, self.ACTION_YAW)
        else:
            q = tft.quaternion_from_euler(self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW)
        return q

    def callback(self, msg):
        """收到基座坐标后的回调"""
        if self.is_moving: return
        
        if msg.z < -0.05: 
            rospy.logwarn(f"忽略异常深度目标: Z={msg.z:.3f}")
            return

        rospy.loginfo(f"收到新目标: X={msg.x:.3f}, Y={msg.y:.3f}, Z={msg.z:.3f}")
        self.is_moving = True
        try:
            self.execute_alignment_sequence(msg)
        except Exception as e:
            rospy.logerr(f"执行出错: {e}")
        finally:
            self.is_moving = False

    def send_movej_p(self, x, y, z, q, speed=0.3):
        """发送关节空间点到点运动命令"""
        cmd = MoveJ_P()
        cmd.Pose.position.x, cmd.Pose.position.y, cmd.Pose.position.z = x, y, z
        cmd.Pose.orientation.x, cmd.Pose.orientation.y, cmd.Pose.orientation.z, cmd.Pose.orientation.w = q
        cmd.speed = speed
        self.pub_movej.publish(cmd)
        
        # 根据经验，给关节运动足够的物理响应时间
        rospy.sleep(3.5) 

    def execute_alignment_sequence(self, visual_target):
        """
        极简动作序列：直飞预对齐 -> 下探 -> 抬起 -> 原路飞回
        """
        t_x, t_y, t_z = visual_target.x, visual_target.y, visual_target.z
        
        q_init = self.get_orientation("INIT")
        q_action = self.get_orientation("ACTION")

        # Step 1: 直接以完美的关节弧线，飞向目标上方预对齐点 (Z+10cm)，同步完成姿态翻转
        rospy.loginfo("Step 1: 关节平滑插补，直飞目标上方预对齐点 (Z+10cm)")
        self.send_movej_p(t_x, t_y, t_z + 0.10, q_action, speed=0.25)

        # Step 2: 保持垂直姿态，关节平滑下降至表面上方 3cm
        # 放弃 MoveL 的死板要求，让机械臂用最舒服的方式探下去
        rospy.loginfo("Step 2: 关节平滑下降至表面上方 3cm")
        self.send_movej_p(t_x, t_y, t_z + 0.03, q_action, speed=0.15)
        
        rospy.loginfo("✅ 已平稳到达目标上方。")
        rospy.sleep(2.0) # 模拟抓取或动作停顿

        # Step 3: 原路关节平滑抬起
        rospy.loginfo("Step 3: 关节平滑安全抬起")
        self.send_movej_p(t_x, t_y, t_z + 0.15, q_action, speed=0.2)

        # Step 4: 一步到位，直接退回初始观察坐标，并同步恢复倾斜观察姿态
        rospy.loginfo("Step 4: 退回初始观察坐标并恢复姿态")
        self.send_movej_p(self.INIT_X, self.INIT_Y, self.INIT_Z, q_init, speed=0.25)

        # 发布完成信号，解锁视觉
        rospy.loginfo("任务结束，解锁视觉识别。")
        self.pub_done.publish(True)

if __name__ == '__main__':
    try:
        BoltAlignDirect()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
