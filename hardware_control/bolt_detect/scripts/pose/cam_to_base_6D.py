#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
import tf
import tf.transformations as tft
import yaml
import math
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point, Pose
from sensor_msgs.msg import Image, CameraInfo

class CamToBaseTransformer:
    def __init__(self):
        rospy.init_node("cam_to_base", anonymous=True)
        self.bridge = CvBridge()
        self.tf_listener = tf.TransformListener()
        self.depth_image = None
        self.camera_intrinsics = None
        
        self.YAML_PATH = rospy.get_param("~handeye_yaml", "/root/bolt_work/rm_rs_d435_eye_on_hand.yaml")
        self.T_cam_to_end = self.load_handeye_yaml()
        
        self.sub_info = rospy.Subscriber("/camera/color/camera_info", CameraInfo, self.info_callback)
        self.sub_depth = rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)
        self.sub_pose = rospy.Subscriber("/bolt_detect/precise_6d_pose", Pose, self.pose_callback)
        
        self.pub_base = rospy.Publisher("/bolt_locate_base", Point, queue_size=10)
        self.pub_base_6d = rospy.Publisher("/bolt_locate_base_6d", Pose, queue_size=10)
        
        rospy.loginfo("[INIT] 坐标转换节点已就绪，正在监听 6D 姿态流...")

    def load_handeye_yaml(self):
        try:
            with open(self.YAML_PATH, "r") as f:
                data = yaml.safe_load(f)
            q = data["transformation"]
            T = tft.quaternion_matrix([q["qx"], q["qy"], q["qz"], q["qw"]])
            T[:3, 3] = [q["x"], q["y"], q["z"]]
            rospy.loginfo(">>> 成功加载手眼标定矩阵 (Eye-in-Hand)")
            return T
        except Exception as e:
            rospy.logerr(f"标定加载失败: {e}")
            exit(1)

    def info_callback(self, msg): 
        self.camera_intrinsics = msg
        
    def depth_callback(self, msg): 
        try: 
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, "16UC1")
        except: pass

    def pose_callback(self, msg):
        u, v, z_vis = msg.position.x, msg.position.y, msg.position.z
        
        P_cam_point = self.get_3d_camera_coordinate(u, v, z_vis)
        if P_cam_point is None: return 
            
        rospy.loginfo(f"--- [TRANS] 收到视觉目标, 构建 4x4 位姿矩阵 ---")

        q_cam = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        T_bolt_to_cam = tft.quaternion_matrix(q_cam)
        T_bolt_to_cam[:3, 3] = P_cam_point[:3] 

        try:
            self.tf_listener.waitForTransform("base_link", "Link6", rospy.Time(0), rospy.Duration(1.5))
            (trans, rot) = self.tf_listener.lookupTransform("base_link", "Link6", rospy.Time(0))
            
            T_end_to_base = tft.quaternion_matrix(rot)
            T_end_to_base[:3, 3] = trans
            
            # [专家保留]：基座系位姿 = (末端相对于基座) * (相机相对于末端) * (螺栓相对于相机)
            T_bolt_to_base = T_end_to_base @ self.T_cam_to_end @ T_bolt_to_cam
            
            # [专家核心修改]：防止机械臂姿态翻转引发撞击！
            # 螺栓的Z轴是向上的，机械臂末端Z轴需要向下。我们绕X轴旋转180度(pi)，实现夹爪朝向的反转。
            R_flip = tft.euler_matrix(math.pi, 0, 0)
            T_grasp_to_base = T_bolt_to_base @ R_flip
            
            # 提取修正后的最终安全抓取位姿
            t_base = T_grasp_to_base[:3, 3]
            q_base = tft.quaternion_from_matrix(T_grasp_to_base)
            
            self.pub_base.publish(Point(x=t_base[0], y=t_base[1], z=t_base[2]))
            
            pose_msg_base = Pose()
            pose_msg_base.position.x = t_base[0]
            pose_msg_base.position.y = t_base[1]
            pose_msg_base.position.z = t_base[2]
            pose_msg_base.orientation.x = q_base[0]
            pose_msg_base.orientation.y = q_base[1]
            pose_msg_base.orientation.z = q_base[2]
            pose_msg_base.orientation.w = q_base[3]
            self.pub_base_6d.publish(pose_msg_base)
            
            rospy.loginfo(f"⭐ 6D 安全抓取转换成功! 基座系平移: [{t_base[0]:.3f}, {t_base[1]:.3f}, {t_base[2]:.3f}]")
            
        except Exception as e:
            rospy.logerr(f"TF 树转换失败: {e}")

    def get_3d_camera_coordinate(self, u, v, z_vis):
        if self.depth_image is None or self.camera_intrinsics is None: return None
        h, w = self.depth_image.shape
        if not (0 <= u < w and 0 <= v < h): return None
            
        u_i, v_i = int(u), int(v)
        win = self.depth_image[max(0,v_i-2):min(h,v_i+3), max(0,u_i-2):min(w,u_i+3)]
        valid = win[win > 0]
        z_c = np.median(valid)/1000.0 if len(valid) >= 5 else z_vis
        
        K = self.camera_intrinsics.K
        return np.array([(u-K[2])*z_c/K[0], (v-K[5])*z_c/K[4], z_c, 1.0])

if __name__ == '__main__':
    try:
        CamToBaseTransformer()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
