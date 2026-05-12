import os
from ultralytics import YOLO

# ================= ⚙️ 实验配置 (Research Settings) =================
# 1. 权重文件路径 (通常选择训练出的 best.pt)
MODEL_PATH = 'E:/yolov11_code/ultralytics-8.3.39/runs/detect/boundingbox0123/weights/best.pt' 

# 2. 数据集配置文件 (确保里面有 test: ../test/images 路径)
DATA_YAML = 'E:/yolov11_code/ultralytics-8.3.39/bolt_boundingbox.yaml' 

# 3. 硬件与精度设置
DEVICE = 0  # 使用 GPU (0) 或 'cpu'
IMG_SIZE = 960  # 必须与训练时的 imgsz 保持一致
CONF_THRESH = 0.001  # 测试指标时建议设低，以获取完整的 PR 曲线
IOU_THRESH = 0.6     # NMS 的 IoU 阈值

def run_test():
    # --- 步骤 1: 加载模型 ---
    # 专家建议：这里可以尝试开启半精度 (half=True) 来测试模型在边缘端的真实推理速度
    model = YOLO(MODEL_PATH)

    print(f"🚀 开始对测试集进行学术评估...")

    # --- 步骤 2: 执行验证 (Validation mode on Test split) ---
    # 我们使用 val 模式但指定 split='test'，这样会生成 PR 曲线和混淆矩阵
    results = model.val(
        data=DATA_YAML,
        split='test',      # ⚠️ 关键点：强制指定使用 test 集
        imgsz=IMG_SIZE,
        batch=16,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        device=DEVICE,
        save_json=True,    # 保存 json 结果用于 COCO 评估 (如有需要)
        project='runs/test', # 结果保存的主目录
        name='bolt_test_experiment', # 本次测试实验的名称
        plots=True         # 生成 PR 曲线、F1 曲线和混淆矩阵
    )

    # --- 步骤 3: 提取并打印核心指标 (用于论文表格) ---
    print("\n" + "="*30)
    print("📊 测试集核心指标汇总:")
    print(f"mAP@50: {results.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"mAP@50-95: {results.results_dict['metrics/mAP50-95(B)']:.4f}")
    print(f"Precision: {results.results_dict['metrics/precision(B)']:.4f}")
    print(f"Recall: {results.results_dict['metrics/recall(B)']:.4f}")
    
    # 计算推理延迟 (Latency)
    speed = results.speed
    total_time = speed['preprocess'] + speed['inference'] + speed['postprocess']
    print(f"每张图片平均延迟: {total_time:.2f} ms")
    print("="*30)

    # --- 步骤 4: 可视化检测结果 (定性分析) ---
    # 随机预测几张测试集图片，保存下来放入论文中展示
    print("📸 正在生成定性检测样本...")
    model.predict(
        source='E:/yolo_picture/bolt_pose_far_approch_0121/far/zengqiang_bolt_final/images/test', # 填写测试集图片所在的文件夹
        save=True,
        conf=0.25, # 预测时的置信度可以稍微设高，保证画面整洁
        project='runs/test',
        name='qualitative_results'
    )

if __name__ == '__main__':
    run_test()