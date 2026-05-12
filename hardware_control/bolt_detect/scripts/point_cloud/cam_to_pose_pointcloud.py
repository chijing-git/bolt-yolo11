#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
import tf
import tf.transformations as tft
from geometry_msgs.msg import Pose

class CamToBaseTransformer:
    def __init__(self):
        rospy.init_node("cam_to_base", anonymous=True)
        self.tf_listener = tf.TransformListener()
        
        self.NPY_PATH = "/root/bolt_work/ruierman_ws/handeye_T_cam2gripper.npy"
        self.T_cam_to_end = self.load_handeye_matrix()
        
        # ==========================================
        # ！！！ 专家级修正：尊重物理现实，恢复大写 Link6 ！！！
        # ==========================================
        self.base_frame = "base_link"
        self.tool_frame = "Link6"  # <--- 绝对服从你底层驱动的真实 TF 命名
        
        # 订阅和发布都升级为 Pose
        self.sub_pose = rospy.Subscriber("/bolt_detect/precise_pose", Pose, self.pose_callback)
        self.pub_base = rospy.Publisher("/bolt_locate_base_pose", Pose, queue_size=10)
        
        rospy.loginfo("[INIT] 3D位姿跃迁节点已就绪，已挂载手眼矩阵，等待法向量坐标...")

    def load_handeye_matrix(self):
        """直接反序列化 numpy 的 4x4 齐次变换矩阵"""
        try:
            T = np.load(self.NPY_PATH)
            rospy.loginfo(f"[专家系统] 成功加载手眼标定矩阵 (Z轴偏移: {T[2,3]*1000:.1f}mm)")
            return T
        except Exception as e:
            rospy.logerr(f"[致命错误] 无法加载手眼矩阵 {self.NPY_PATH}: {e}")
            exit(1)

    def pose_callback(self, msg):
        rospy.loginfo("--- [TRANS] 收到 3D 视觉坐标及法向量，准备空间跃迁 ---")
        
        P_cam = np.array([msg.position.x, msg.position.y, msg.position.z, 1.0])
        N_cam = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, 0.0]) # 向量末尾为 0，不受平移影响

        try:
            # 严格使用带有大写 L 的 Link6 进行查询
            self.tf_listener.waitForTransform(self.base_frame, self.tool_frame, rospy.Time(0), rospy.Duration(1.5))
            (trans, rot) = self.tf_listener.lookupTransform(self.base_frame, self.tool_frame, rospy.Time(0))
            
            T_end_to_base = tft.quaternion_matrix(rot)
            T_end_to_base[:3, 3] = trans
            
            # 矩阵连乘获取相机到基座的完整变换矩阵
            T_cam_to_base = T_end_to_base @ self.T_cam_to_end
            
            # 执行物理变换
            P_base = T_cam_to_base @ P_cam
            N_base = T_cam_to_base @ N_cam
            
            # 归一化转换后的法向量
            N_base_vec = N_base[:3] / np.linalg.norm(N_base[:3])
            
            pub_msg = Pose()
            pub_msg.position.x, pub_msg.position.y, pub_msg.position.z = P_base[:3]
            pub_msg.orientation.x, pub_msg.orientation.y, pub_msg.orientation.z = N_base_vec
            pub_msg.orientation.w = 0.0
            
            self.pub_base.publish(pub_msg)
            # 专家注：增加终端直观输出，方便你肉眼核对坐标合理性
            rospy.loginfo(f"⭐ 跃迁成功! 螺栓绝对基准坐标: X={P_base[0]:.4f}m, Y={P_base[1]:.4f}m, Z={P_base[2]:.4f}m")
            
        except Exception as e:
            rospy.logerr(f"TF 树转换失败，请检查机械臂通讯状态: {e}")

if __name__ == '__main__':
    try:
        CamToBaseTransformer()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
