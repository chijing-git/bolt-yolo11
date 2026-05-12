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
        
        self.base_frame = "base_link"
        self.tool_frame = "Link6"  
        
        self.sub_pose = rospy.Subscriber("/bolt_detect/precise_pose", Pose, self.pose_callback)
        self.pub_base = rospy.Publisher("/bolt_locate_base_pose", Pose, queue_size=10)
        rospy.loginfo("[INIT] 3D位姿跃迁节点已就绪...")

    def load_handeye_matrix(self):
        try:
            T = np.load(self.NPY_PATH)
            return T
        except Exception as e:
            rospy.logerr(f"[致命错误] 无法加载手眼矩阵: {e}")
            exit(1)

    def pose_callback(self, msg):
        P_cam = np.array([msg.position.x, msg.position.y, msg.position.z, 1.0])
        N_cam = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, 0.0]) 

        try:
            self.tf_listener.waitForTransform(self.base_frame, self.tool_frame, rospy.Time(0), rospy.Duration(1.5))
            (trans, rot) = self.tf_listener.lookupTransform(self.base_frame, self.tool_frame, rospy.Time(0))
            
            T_end_to_base = tft.quaternion_matrix(rot)
            T_end_to_base[:3, 3] = trans
            
            T_cam_to_base = T_end_to_base @ self.T_cam_to_end
            P_base = T_cam_to_base @ P_cam
            N_base = T_cam_to_base @ N_cam
            N_base_vec = N_base[:3] / np.linalg.norm(N_base[:3])
            
            pub_msg = Pose()
            pub_msg.position.x, pub_msg.position.y, pub_msg.position.z = P_base[:3]
            pub_msg.orientation.x, pub_msg.orientation.y, pub_msg.orientation.z = N_base_vec
            
            # --- 专家级修改：绝不能置 0！原样传递透传过来的 Yaw 角度 ---
            pub_msg.orientation.w = msg.orientation.w 
            
            self.pub_base.publish(pub_msg)
            rospy.loginfo(f"⭐ 跃迁成功! X={P_base[0]:.4f}, Y={P_base[1]:.4f}, Z={P_base[2]:.4f}")
            
        except Exception as e:
            rospy.logerr(f"TF 树转换失败: {e}")

if __name__ == '__main__':
    try:
        CamToBaseTransformer()
        rospy.spin()
    except rospy.ROSInterruptException: pass
