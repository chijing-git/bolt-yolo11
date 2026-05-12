#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
import tf
import tf.transformations as tft
from geometry_msgs.msg import PoseStamped

class CamToBaseTransformer:
    def __init__(self):
        rospy.init_node("cam_to_base", anonymous=True)
        self.tf_listener = tf.TransformListener()
        
        self.NPY_PATH = "/root/bolt_work/ruierman_ws/handeye_T_cam2gripper.npy"
        self.T_cam_to_end = self.load_handeye_matrix()
        
        self.base_frame = "base_link"
        self.tool_frame = "Link6"  
        
        self.sub_pose = rospy.Subscriber("/bolt_detect/precise_pose", PoseStamped, self.pose_callback)
        self.pub_base = rospy.Publisher("/bolt_locate_base_pose", PoseStamped, queue_size=10)
        rospy.loginfo("[INIT] 3D位姿全矩阵跃迁节点已就绪...")

    def load_handeye_matrix(self):
        try:
            T = np.load(self.NPY_PATH)
            return T
        except Exception as e:
            rospy.logerr(f"[致命错误] 无法加载手眼矩阵: {e}")
            exit(1)

    def pose_callback(self, msg):
        sensor_time = msg.header.stamp
        
        # 提取相机坐标系下的完整姿态
        P_cam = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z, 1.0])
        q_cam = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]
        
        try:
            self.tf_listener.waitForTransform(self.base_frame, self.tool_frame, sensor_time, rospy.Duration(0.5))
            (trans, rot) = self.tf_listener.lookupTransform(self.base_frame, self.tool_frame, sensor_time)
            
            T_end_to_base = tft.quaternion_matrix(rot)
            T_end_to_base[:3, 3] = trans
            
            # 手眼标定链
            T_cam_to_base = T_end_to_base @ self.T_cam_to_end
            
            # 【专家级矩阵乘法】将相机的目标位姿无损投射到 Base 坐标系！
            T_bolt_cam = tft.quaternion_matrix(q_cam)
            T_bolt_cam[:3, 3] = P_cam[:3]
            
            T_bolt_base = T_cam_to_base @ T_bolt_cam # 魔法在这里发生！
            
            pub_msg = PoseStamped()
            pub_msg.header.stamp = sensor_time 
            pub_msg.header.frame_id = self.base_frame
            
            pub_msg.pose.position.x = T_bolt_base[0, 3]
            pub_msg.pose.position.y = T_bolt_base[1, 3]
            pub_msg.pose.position.z = T_bolt_base[2, 3]
            
            q_base = tft.quaternion_from_matrix(T_bolt_base)
            pub_msg.pose.orientation.x = q_base[0]
            pub_msg.pose.orientation.y = q_base[1]
            pub_msg.pose.orientation.z = q_base[2]
            pub_msg.pose.orientation.w = q_base[3]
            
            self.pub_base.publish(pub_msg)
            rospy.loginfo(f"⭐ 跃迁成功! X={pub_msg.pose.position.x:.4f}, Y={pub_msg.pose.position.y:.4f}, Z={pub_msg.pose.position.z:.4f}")
            
        except Exception as e:
            rospy.logwarn(f"TF查找失败: {e}")

if __name__ == '__main__':
    try:
        CamToBaseTransformer()
        rospy.spin()
    except rospy.ROSInterruptException: pass
