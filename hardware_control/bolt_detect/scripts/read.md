先在终端输入：go_bolt 进入docker，ROS1的环境
再启动机械臂的启动节点 ./start.bash
启动相机节点roslaunch realsense2_camera rs_camera.launch align_depth:=true
roslaunch realsense2_camera rs_camera.launch \
    align_depth:=false \
    color_width:=1280 \
    color_height:=720 \
    color_fps:=30 \
    enable_infra1:=false \
    enable_infra2:=false
    
roslaunch realsense2_camera rs_camera.launch \
    align_depth:=true \
    color_width:=1280 \
    color_height:=720 \
    color_fps:=30
启动检测节点： rosrun bolt_work bolt_detect_boundingbox.py（yolo框） rosrun bolt_work bolt_detect_pose.py(关键点检测)
启动坐标转换节点：rosrun bolt_work cam_to_base.py
启动机械臂控制节点 ：  rosrun bolt_work bolt_pick_direct.py
