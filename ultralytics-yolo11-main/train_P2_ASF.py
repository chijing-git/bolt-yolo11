import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
# 多卡训练参考<YOLOV11配置文件.md>下方常见错误和解决方案
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# BILIBILI UP 魔傀面具
# 训练参数官方详解链接：https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings:~:text=a%20training%20run.-,Train%20Settings,-The%20training%20settings

# 训练过程中loss出现nan，可以尝试关闭AMP，就是把下方amp=False的注释去掉。
# 训练时候输出的AMP Check使用的YOLO11n的权重不是代表载入了预训练权重的意思，只是用于测试AMP，正常的不需要理会。

# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!

# 在20250502更新中，修改保存权重的逻辑，训练结束(注意是正常训练结束后，手动停止的没有)后统一会保存4个模型，
# 分别是best.pt、last.pt、best_fp32.pt、last_fp32.pt，其中不带fp32后缀的是fp16格式保存的，
# 但由于有些模块对fp16非常敏感，会出现后续使用val.py的时候精度为0的情况，这种情况下可以用后缀带fp32去测试。

# 想找到哪些yaml是做轻量化的话可以用get_all_yaml_param_and_flops.py脚本，这个脚本里面有对应的教程视频。

# YOLO11配置文件路径：ultralytics/cfg/models/11
# YOLO12配置文件路径：ultralytics/cfg/models/12 预训练权重在这里下:https://github.com/sunsmarterjie/yolov12 Turbo版本
# YOLO13配置文件路径：ultralytics/cfg/models/13 预训练权重在这里下:https://github.com/iMoonLab/yolov13


if __name__ == '__main__':
    # 1. 使用新增了 P2 头的架构图纸
    model = YOLO('ultralytics/cfg/models/11/yolo11-ASF-P2.yaml') 

    # 2. 加载预训练权重（迁移学习）
    model.load('yolo11n.pt') 

    model.train(
        data=r'E:\yolo_picture\yolo改进\魔鬼yolov11v12改进\yolov11v12模型改进\ultralytics-yolo11-20260410\ultralytics-yolo11-main\dataset_path.yaml', 
        cache=False,
        
        # 4. [绝对锁定变量]：保持和旧基线完全一致的 640 分辨率！
        imgsz=640, 
        
        epochs=150,
        patience=30,
        
        # 恢复 batch=16，640 分辨率下显存完全吃得消
        batch=16,  
        workers=4,
        optimizer='AdamW', 
        project='runs/train',
        
        # [规范命名] 标明这是 640 分辨率的 P2 对照版本
        name='bolt_ASF_P2_640_orin_0507', 
        
        # ================= 🛡️ 核心防御：绝对控制变量 =================
        # 目的：为了和旧基线做绝对公平的对比，增强全部关闭，只测 P2 头的独立效能
        degrees=0.0,      
        scale=0.0,        
        shear=0.0,        
        perspective=0.0,  
        fliplr=0.0,       
        flipud=0.0,       
        mosaic=0.0,       
        # ==============================================================
    )