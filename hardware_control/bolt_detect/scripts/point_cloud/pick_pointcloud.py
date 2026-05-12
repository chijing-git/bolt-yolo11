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

        # 订阅带有法向量的新话题
        self.sub = rospy.Subscriber("/bolt_locate_base_pose", Pose, self.callback)
        
        self.is_moving = False
        
        # 初始/安全观察位
        self.INIT_X, self.INIT_Y, self.INIT_Z = -0.011925, -0.147105, 0.454817
        self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW = -2.63, 0.056, 3.098  

        rospy.loginfo("[INIT] 安全增强版动态对齐节点已启动...")
        rospy.sleep(1.0) 

    def get_init_orientation(self):
        return tft.quaternion_from_euler(self.INIT_ROLL, self.INIT_PITCH, self.INIT_YAW)

    def calculate_dynamic_quaternion(self, normal_vec):
        """
        专家级安全姿态生成器：
        1. 锁定全局 X 轴参考，防止相机绕 Z 轴大幅度翻转。
        2. 引入倾角硬限位，防止相机连接件撞击桌面。
        """
        # 工具 Z 轴应该指向螺栓内部，即法向量的反方向
        N = np.array([normal_vec.x, normal_vec.y, normal_vec.z])
        N /= np.linalg.norm(N)
        
        # --- 专家安全策略 1：倾角限制 ---
        # 计算法线与世界坐标系垂直轴 [0,0,1] 的夹角余弦
        cos_theta = np.dot(N, np.array([0, 0, 1]))
        if cos_theta < 0.819: # 夹角大于 35 度时 (cos 35 approx 0.819)
            rospy.logwarn("[安全警报] 螺栓表面过斜，已强制修正为垂直下压以保护相机！")
            N = np.array([0, 0, 1])

        Z_tool = -N 
        
        # --- 专家安全策略 2：全局方向锚定 ---
        # 强制让相机的 X 轴（连接件伸出的方向）尽量指向基座前方 [1, 0, 0]
        # 这样无论螺栓法线怎么变，相机的姿态都会保持在一个很窄的波动范围内
        world_X = np.array([1, 0, 0])
        
        Y_tool = np.cross(Z_tool, world_X)
        if np.linalg.norm(Y_tool) < 1e-6: # 万一法线刚好水平指向前方（极罕见）
            Y_tool = np.cross(Z_tool, np.array([0, 1, 0]))
            
        Y_tool /= np.linalg.norm(Y_tool)
        X_tool = np.cross(Y_tool, Z_tool)
        
        # 重组为 4x4 旋转矩阵
        rot_mat = np.eye(4)
        rot_mat[:3, 0] = X_tool
        rot_mat[:3, 1] = Y_tool
        rot_mat[:3, 2] = Z_tool
        
        return tft.quaternion_from_matrix(rot_mat)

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
        
        q_init = self.get_init_orientation()
        # 调用安全版姿态生成器
        q_action = self.calculate_dynamic_quaternion(visual_pose.orientation)

        # 获取法线向量分量用于计算偏移
        n_x, n_y, n_z = visual_pose.orientation.x, visual_pose.orientation.y, visual_pose.orientation.z
        
        # 预对齐点 (上方 12cm，留足转弯半径)
        pre_x, pre_y, pre_z = t_x + n_x*0.12, t_y + n_y*0.12, t_z + n_z*0.12

        rospy.loginfo("Step 1: 沿法线飞向目标上方 12cm 预对齐点")
        self.send_movej_p(pre_x, pre_y, pre_z, q_action, speed=0.05)

        rospy.loginfo("Step 2: 沿法线平滑下降至表面上方 3cm")
        self.send_movej_p(t_x + n_x*0.03, t_y + n_y*0.03, t_z + n_z*0.03, q_action, speed=0.05)
        
        rospy.loginfo("✅ 角度贴合完毕，执行模拟抓取...")
        rospy.sleep(2.0) 

        rospy.loginfo("Step 3: 沿法线原路垂直抬起至 12cm 净空区")
        self.send_movej_p(pre_x, pre_y, pre_z, q_action, speed=0.1)

        # --- 专家安全策略 3：高空脱困路径 ---
        rospy.loginfo("Step 4: [关键] 先将末端提升至安全巡航高度，再平移")
        # 保持当前姿态，先向上提至初始位的高度 (INIT_Z)，防止相机扫到桌面物品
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
