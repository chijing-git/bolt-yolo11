#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import os

class CalibrationImageCollector:
    def __init__(self):
        print("[专家系统] 正在初始化图像采集节点，请保持对底层数据流的怀疑态度...")
        # 初始化 cv_bridge，负责 ROS 与 OpenCV 的数据转化
        self.bridge = CvBridge()
        
        # 订阅指定的 D435i 彩色图像话题 (请确保此前已 roslaunch 启动相机)
        self.image_sub = rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback, queue_size=1)
        
        # 建立严谨的物理存储路径
        self.save_dir = "calibration_images"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            
        self.img_count = 0
        self.latest_image = None
        
        print(f"[专家系统] 成功监听话题: /camera/color/image_raw")
        print(f"[专家系统] 高质量图像将落盘于: {os.path.abspath(self.save_dir)}")

    def image_callback(self, data):
        """
        高频回调函数：将 ROS Image 严谨转换为 OpenCV BGR 格式
        绝不在此处做任何耗时操作，以防阻塞图像流队列
        """
        try:
            # D435i 彩色图通常是 rgb8，必须严谨转化为 cv2 默认的 bgr8
            self.latest_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"[致命错误] cv_bridge 内存转换崩塌: {e}")

    def run(self):
        """
        主循环：渲染实时画面并监听键盘中断进行无损物理截帧
        """
        print("\n" + "="*50)
        print("【物理截帧操作指南 - 请严格执行】")
        print(" 1. 请将 9x12 (内部54个二维码) 的 ChArUco 标定板置于纯净背景中。")
        print(" 2. 变换各种极限倾斜角度（Pitch, Yaw, Roll），检查是否有高光反光。")
        print(" 3. -> 画面清晰无运动模糊时，按下键盘 's' 键截取当前帧 <-")
        print(" 4. -> 严苛收集满 20-30 张有效图像后，按下 'q' 键退出 <-")
        print("="*50 + "\n")
        
        # 限制循环渲染频率为 30Hz，防止 GUI 线程吃满 CPU
        rate = rospy.Rate(30) 
        
        while not rospy.is_shutdown():
            if self.latest_image is not None:
                # 实时渲染监控画面
                cv2.imshow("Calibration Viewer (Press 's' to save, 'q' to quit)", self.latest_image)
                
                # 等待 1 毫秒并捕获键盘输入事件
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s'):
                    # 格式化命名，确保按顺序排列 (例如：calib_img_0000.png)
                    img_name = os.path.join(self.save_dir, f"calib_img_{self.img_count:04d}.png")
                    # 写入参数：禁止任何 PNG 有损压缩，保留 100% 原始像素数据
                    cv2.imwrite(img_name, self.latest_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
                    print(f"[成功截获] 已严谨保存第 {self.img_count + 1} 张无损图像 -> {img_name}")
                    self.img_count += 1
                elif key == ord('q'):
                    print("\n[专家系统] 收到退出指令，安全释放相机底层资源。")
                    break
                    
            rate.sleep()
            
        cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        # 初始化 ROS1 节点，要求完全匿名以避免节点名冲突
        rospy.init_node('calibration_image_collector', anonymous=True)
        collector = CalibrationImageCollector()
        collector.run()
    except rospy.ROSInterruptException:
        print("[中断] ROS 节点被强制物理终止。")
