#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import sys
import select
import termios
import tty
import os
from rm_msgs.msg import Stop

class SoftwareEStop:
    def __init__(self):
        rospy.init_node('rm_software_estop_watchdog', anonymous=True)
        self.estop_pub = rospy.Publisher('/rm_driver/Emergency_Stop', Stop, queue_size=10)
        self.estop_triggered = False # 状态锁
        
        rospy.loginfo("\033[1;31m===================================================\033[0m")
        rospy.loginfo("\033[1;31m[CRITICAL] 终极软件急停守护进程已启动！\033[0m")
        rospy.loginfo("\033[1;33m>>> 请将此终端窗口置于最前！\033[0m")
        rospy.loginfo("\033[1;33m>>> 发现异常时，狂按【空格键】触发绝对刹车！\033[0m")
        rospy.loginfo("\033[1;31m===================================================\033[0m")

    def get_key(self):
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], 0.05) 
        if rlist:
            key = sys.stdin.read(1)
        else:
            key = ''
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        return key

    def run(self):
        self.settings = termios.tcgetattr(sys.stdin)
        try:
            while not rospy.is_shutdown():
                if not self.estop_triggered:
                    key = self.get_key()
                    if key == ' ':
                        self.estop_triggered = True
                        rospy.logerr("\033[1;41m [!!! 致命急停触发 !!!] 正在锁死控制器并斩断动作流！ \033[0m")
                        
                        # 专家级操作：无视 anonymous=True，利用正则强杀动作节点
                        os.system("rosnode list | grep bolt_align_direct | xargs rosnode kill > /dev/null 2>&1")
                        rospy.logerr("\033[1;43m [系统拦截] 动作分发节点已被强制终止！ \033[0m")
                        rospy.logerr("\033[1;41m [系统锁定] 机械臂已冻结，请手动按 Ctrl+C 退出并重新初始化！ \033[0m")

                else:
                    # 触发后进入死循环：持续高频发布刹车指令（压制底层缓存）
                    stop_msg = Stop()
                    stop_msg.state = True 
                    self.estop_pub.publish(stop_msg)
                    rospy.sleep(0.1) # 10Hz 持续压制

                if self.estop_triggered == False and self.get_key() == '\x03': 
                    break # 捕获 Ctrl+C
                    
        except Exception as e:
            rospy.logerr(f"急停监听器异常: {e}")
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)

if __name__ == '__main__':
    try:
        estop = SoftwareEStop()
        estop.run()
    except rospy.ROSInterruptException:
        pass
