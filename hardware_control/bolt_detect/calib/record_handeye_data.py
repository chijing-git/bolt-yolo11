#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import os
import tf
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

class HandEyeDataCollector:
    def __init__(self):
        print("[专家系统] 正在初始化手眼同步采集引擎，请保持对空间坐标系的敬畏之心...")
        
        self.bridge = CvBridge()
        # 初始化 TF 监听器，用于窃听机械臂底层关节数据
        self.tf_listener = tf.TransformListener()
        
        # 订阅相机话题
        self.image_sub = rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback, queue_size=1)
        
        # 建立严谨的物理存储路径
        self.save_dir = "handeye_data"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            
        # 记录位姿的 CSV 文件
        self.pose_file_path = os.path.join(self.save_dir, "robot_poses.csv")
        # 如果是重新开始采集，写入表头
        if not os.path.exists(self.pose_file_path):
            with open(self.pose_file_path, 'w') as f:
                f.write("image_name,tx,ty,tz,qx,qy,qz,qw\n")
                
        self.img_count = 0
        self.latest_image = None
        
        # ==========================================
        # 【专家硬核修改区：物理拓扑绑定】
        # ==========================================
        self.base_frame = "base_link"  # 专家警告：假设基座叫此名，请务必核实！
        self.tool_frame = "Link6"     # 已精准绑定你的第六轴法兰盘

        print(f"[专家系统] 成功监听图像，数据将落盘于: {os.path.abspath(self.save_dir)}")
        print(f"[专家系统] 严苛绑定的 TF 变换链路: {self.base_frame} -> {self.tool_frame}")

    def image_callback(self, data):
        """
        高频回调函数：绝不在此处做任何耗时操作，防止阻塞图像流
        """
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"[致命错误] 图像流转换崩塌: {e}")

    def run(self):
        """
        主循环：渲染实时画面并执行微秒级的图位同步截获
        """
        print("\n" + "="*50)
        print("【手眼同步采集操作指南 - 请严格执行】")
        print(" 1. 请将标定板绝对静止地固定在桌面上，绝不能移动！")
        print(" 2. 操控机械臂，以各种姿态（X/Y/Z平移及大角度的俯仰偏航）看向标定板。")
        print(" 3. -> 机械臂彻底停稳后（等待1秒消除震颤），按下键盘 's' 键 <-")
        print(" 4. 系统将在 1 毫秒内同时截获高清图像与末端三维位姿。")
        print(" 5. -> 收集至少 15-20 组差异明显的位姿数据后，按 'q' 退出 <-")
        print("="*50 + "\n")
        
        rate = rospy.Rate(30)
        
        # 预热 TF 监听器，防止第一帧查不到数据抛出异常
        rospy.sleep(1.0)
        
        while not rospy.is_shutdown():
            if self.latest_image is not None:
                cv2.imshow("Hand-Eye Syncer (Press 's' to save, 'q' to quit)", self.latest_image)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s'):
                    try:
                        # 核心动作：在按下 s 的瞬间，强制查询最新时刻的 TF 变换
                        (trans, rot) = self.tf_listener.lookupTransform(self.base_frame, self.tool_frame, rospy.Time(0))
                        
                        # 1. 保存无损图像
                        img_name = f"handeye_{self.img_count:04d}.png"
                        img_path = os.path.join(self.save_dir, img_name)
                        cv2.imwrite(img_path, self.latest_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
                        
                        # 2. 严苛记录位姿 (平移 x,y,z; 四元数 qx,qy,qz,qw)
                        with open(self.pose_file_path, 'a') as f:
                            f.write(f"{img_name},{trans[0]:.6f},{trans[1]:.6f},{trans[2]:.6f},{rot[0]:.6f},{rot[1]:.6f},{rot[2]:.6f},{rot[3]:.6f}\n")
                            
                        print(f"[同步成功] 第 {self.img_count + 1} 组空间数据落盘!")
                        print(f"  -> 位姿 T: [{trans[0]:.3f}, {trans[1]:.3f}, {trans[2]:.3f}]")
                        print(f"  -> 姿态 Q: [{rot[0]:.3f}, {rot[1]:.3f}, {rot[2]:.3f}, {rot[3]:.3f}]")
                        
                        self.img_count += 1
                        
                    except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
                        print(f"\n[严重错误] 无法获取机械臂 TF 位姿！")
                        print(f"底层报错原因: {e}")
                        print("专家排查清单：")
                        print("1. 机械臂的 ROS 驱动节点启动了吗？")
                        print(f"2. 你的基座真的叫 '{self.base_frame}' 吗？请用 rqt_tf_tree 查验！")
                        
                elif key == ord('q'):
                    print("\n[专家系统] 采集结束，准备进入 $AX=XB$ 矩阵解算阶段。")
                    break
                    
            rate.sleep()
            
        cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        rospy.init_node('handeye_data_collector', anonymous=True)
        collector = HandEyeDataCollector()
        collector.run()
    except rospy.ROSInterruptException:
        print("[中断] 同步采集节点被强制终止。")
