#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 该代码实现了一个ROS节点，专门用于将相机坐标系下的螺栓位置转换到机械臂基座坐标系。
# 主要功能包括：订阅相机内参和深度图像，接收像素坐标，计算相机坐标系下的3D位置，并通过TF转换发布到基座坐标系。   
# 前提条件：需要正确加载手眼标定文件，并确保TF树中存在相应的变换关系，并且需要启动realsense的ROS节点以提供图像和相机信息。

import rospy
import numpy as np
import tf
import tf.transformations as tft
import yaml
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from sensor_msgs.msg import Image, CameraInfo

class CamToBaseTransformer:
    def __init__(self):
        rospy.init_node("cam_to_base", anonymous=True)
        self.bridge = CvBridge()
        self.tf_listener = tf.TransformListener()
        self.depth_image = None
        self.camera_intrinsics = None
        
        # ==========================================================
        # 【配置区】 - 方便检查 YAML 路径
        # ==========================================================
        self.YAML_PATH = rospy.get_param("~handeye_yaml", "/root/bolt_work/rm_rs_d435_eye_on_hand.yaml")
        # ==========================================================
        
        # --- 恢复标定文件路径 ---
        self.T_cam_to_end = self.load_handeye_yaml()
        
        self.sub_info = rospy.Subscriber("/camera/color/camera_info", CameraInfo, self.info_callback)
        self.sub_depth = rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self.depth_callback)
        self.sub_pixel = rospy.Subscriber("/bolt_detect/precise_point", Point, self.pixel_callback)
        
        self.pub_base = rospy.Publisher("/bolt_locate_base", Point, queue_size=10)
        rospy.loginfo("[INIT] 坐标转换节点已就绪，等待像素坐标...")

    def load_handeye_yaml(self):
        try:
            with open(self.YAML_PATH, "r") as f:
                data = yaml.safe_load(f)
            q = data["transformation"]
            T = tft.quaternion_matrix([q["qx"], q["qy"], q["qz"], q["qw"]])
            T[:3, 3] = [q["x"], q["y"], q["z"]]
            return T
        except Exception as e:
            rospy.logerr(f"标定加载失败，请检查文件是否存在: {self.YAML_PATH} \n错误详情: {e}")
            exit(1)

    def info_callback(self, msg): 
        self.camera_intrinsics = msg
        
    def depth_callback(self, msg): 
        try: 
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, "16UC1")
        except Exception as e: 
            pass

    def pixel_callback(self, msg):
        u, v, z_vis = msg.x, msg.y, msg.z
        rospy.loginfo(f"--- [TRANS] 收到视觉坐标: ({u:.1f}, {v:.1f}) ---")

        P_cam = self.get_3d_camera_coordinate(u, v, z_vis)
        if P_cam is None: 
            rospy.logwarn("--- [TRANS] 计算 3D 相机坐标失败 ---")
            return 

        try:
            # 增加等待时间解决 Time jump 问题
            self.tf_listener.waitForTransform("base_link", "Link6", rospy.Time(0), rospy.Duration(1.5))
            (trans, rot) = self.tf_listener.lookupTransform("base_link", "Link6", rospy.Time(0))
            
            T_end_to_base = tft.quaternion_matrix(rot)
            T_end_to_base[:3, 3] = trans
            P_base = T_end_to_base @ (self.T_cam_to_end @ P_cam)
            
            self.pub_base.publish(Point(x=P_base[0], y=P_base[1], z=P_base[2]))
            rospy.loginfo(f"⭐ 转换成功! 发布基座坐标: [{P_base[0]:.3f}, {P_base[1]:.3f}, {P_base[2]:.3f}]")
        except Exception as e:
            rospy.logerr(f"TF 树转换失败 (通常是因为机械臂未启动或 TF 名称错误): {e}")

    def get_3d_camera_coordinate(self, u, v, z_vis):
        if self.depth_image is None or self.camera_intrinsics is None: 
            return None
        h, w = self.depth_image.shape
        if not (0 <= u < w and 0 <= v < h): 
            return None
            
        u_i, v_i = int(u), int(v)
        # 获取深度，与你在脚本 A 里的容错逻辑类似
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
