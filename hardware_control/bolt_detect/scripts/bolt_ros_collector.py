#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import os
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from datetime import datetime

class ROSImageCollector:
    def __init__(self):
        # 初始化纯净的数据采集节点
        rospy.init_node('bolt_ros_collector_node', anonymous=True)
        self.bridge = CvBridge()
        
        # ==========================================================
        # 【保存路径配置】
        # 采集的照片会自动存在这个目录下，方便你后续打包到 Windows 炼丹
        # ==========================================================
        self.save_dir = "/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_real_dataset"
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.latest_color_frame = None
        
        # ！！！核心降维打击：直接订阅推理时完全一样的 ROS 话题！！！
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback, queue_size=1)
        
        cv2.namedWindow("ROS_Homogeneous_Collector", cv2.WINDOW_NORMAL)
        rospy.loginfo(f">>> [同源采集器] 节点已启动。保存路径: {self.save_dir}")

    def image_callback(self, msg):
        # 捕获最原汁原味的、带有真实环境红外散斑的 ROS 画面
        self.latest_color_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def run(self):
        print("\n=============================================")
        print("专家级同源数据采集终端已上线！")
        print("请将鼠标点击弹出的画面窗口，然后使用键盘：")
        print(" [S] 键 : 极速保存当前纯净原图")
        print(" [Q] 键 : 安全退出")
        print("=============================================\n")
        
        rate = rospy.Rate(30)
        save_count = 0
        
        while not rospy.is_shutdown():
            if self.latest_color_frame is not None:
                # 深拷贝：用于在屏幕上画字，绝不污染真实保存的图像
                draw_img = self.latest_color_frame.copy()
                
                # 提示信息渲染 (渲染在预览图上)
                cv2.putText(draw_img, f"Captured: {save_count}/50", (30, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(draw_img, "Press 'S' to Save, 'Q' to Quit", (30, 100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                cv2.imshow("ROS_Homogeneous_Collector", draw_img)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    # ！！！保存纯净的 self.latest_color_frame (没有文字水印的高清原图)！！！
                    ts = datetime.now().strftime("%H%M%S_%f")[:10]
                    filename = os.path.join(self.save_dir, f"ros_real_1080p_{ts}.jpg")
                    cv2.imwrite(filename, self.latest_color_frame)
                    
                    save_count += 1
                    rospy.loginfo(f"[成功] 截获第 {save_count} 张同源物理图像: {filename}")
                    
                    # 视觉反馈：屏幕闪白光，证明抓拍成功
                    flash_img = np.ones_like(draw_img) * 255
                    cv2.imshow("ROS_Homogeneous_Collector", flash_img)
                    cv2.waitKey(50)
                    
                elif key == ord('q'):
                    rospy.loginfo(">>> 收到退出指令，采集结束。请去标图吧！")
                    break
                    
            rate.sleep()
            
        cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        collector = ROSImageCollector()
        collector.run()
    except rospy.ROSInterruptException:
        pass
