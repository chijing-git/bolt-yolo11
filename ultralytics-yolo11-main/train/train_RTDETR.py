import warnings, os
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    # 调用 RT-DETR 模型并加载预训练权重
    model = RTDETR('rtdetr-l.pt') 

    model.train(
        data=r'E:\Bolt_Assembly_MLOps\ultralytics-yolo11-main\dataset_path.yaml', 
        cache=False,
        imgsz=640, 
        epochs=200,
        patience=30,
        
        # 硬件防爆参数 (必须保留，与控制变量无关，纯粹为了让显卡活下去)
        batch=4,  
        workers=4,
        optimizer='AdamW', # Transformer 专属优化器
        project='runs/train',
        
        # 严苛控制实验命名
        name='bolt_rtdetr_StrictControl_0514', 
        
        # ================= 🛡️ 绝对控制变量：与 YOLO 完全对齐 =================
        degrees=0.0,      
        scale=0.0,        
        shear=0.0,        
        perspective=0.0,  
        fliplr=0.0,       
        flipud=0.0,       
        mosaic=0.0,       
        # ==============================================================
    )