import cv2
import time
import logging
from ultralytics import YOLO

# 保持专家级的日志审计标准
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(filename)s] - %(message)s')

def live_pose_estimation(model_path, camera_source=0, conf_threshold=0.6):
    """
    专家级实时位姿估计测试引擎（迭代版）：
    改进点：修复了时间戳漏洞，引入标准日志，并增加了关键点坐标的安全提取层。
    """
    logging.info(f"正在加载视觉核心权重: {model_path}")
    
    # 1. 极其严谨地加载模型
    try:
        model = YOLO(model_path)
    except Exception as e:
        logging.critical(f"致命错误：模型加载失败。请核实物理路径或依赖版本。堆栈: {e}")
        raise RuntimeError("模型初始化失败") from e

    # 2. 唤醒本地硬件摄像头 (参数化输入，便于切换内外置相机)
    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        logging.critical(f"致命错误：无法打通与视觉传感器 (ID: {camera_source}) 的硬件连接！")
        return

    logging.info("视觉传感器已上线。进入极速推理循环... (按 'q' 安全终止)")
    
    # 修复：初始化基准锚点为当前真实时间，避免首帧 FPS 计算崩溃
    prev_time = time.time()

    # 3. 开启极速推理循环
    try:
        while True:
            success, frame = cap.read()
            if not success:
                logging.warning("物理视频流发生丢帧或中断。")
                break

            # 4. 执行前向传播
            results = model.predict(source=frame, conf=conf_threshold, verbose=False)
            
            # 5. 审查与数据提取：这才是视觉伺服的真正数据源
            # 持怀疑态度：必须检查是否真的检测到了目标，防止空张量导致后续控制算法崩溃
            if results and len(results[0].boxes) > 0:
                # 提取关键点对象 (包含 xy 坐标和置信度)
                keypoints = results[0].keypoints
                if keypoints is not None and keypoints.has_visible:
                    # 获取像素坐标张量 (此处仅为示例，可根据机械臂逆运动学需求进一步转换)
                    # kpts_data = keypoints.xy[0].cpu().numpy() 
                    pass 
            else:
                pass # 当前帧未检测到有效位姿，需保持机械臂当前状态或触发预警

            # 6. 调用底层画笔进行可视化渲染
            annotated_frame = results[0].plot()

            # 7. 严苛的性能审查：实时 FPS 计算
            curr_time = time.time()
            time_diff = curr_time - prev_time
            fps = 1 / time_diff if time_diff > 0 else 0.0
            prev_time = curr_time
            
            # 渲染监控水印
            cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 8. 推送至显示器
            cv2.imshow("Expert Vision Servoing Test", annotated_frame)

            # 9. 安全中断机制
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logging.info("接收到终止指令，开始执行清理流...")
                break

    except Exception as e:
        logging.error(f"推理循环中发生未捕获的运行时异常: {e}")
    finally:
        # 10. 确保硬件资源绝对被释放 (即使发生异常)
        cap.release()
        cv2.destroyAllWindows()
        logging.info("硬件句柄已释放，审查流程安全结束。")

if __name__ == "__main__":
    # =====================================================================
    # 【专家配置区】
    # =====================================================================
    BEST_WEIGHTS_PATH = r"E:\yolov11_code\ultralytics-8.3.39\runs\pose_0311\pose\bolt_7kpts_realsense_fusion_03112\weights\best.pt"
    CAMERA_ID = 0 # 0为内置，1为外接USB等
    CONFIDENCE_LIMIT = 0.6
    
    live_pose_estimation(BEST_WEIGHTS_PATH, camera_source=CAMERA_ID, conf_threshold=CONFIDENCE_LIMIT)