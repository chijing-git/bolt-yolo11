# 这个脚本的作用是检查当前环境中 PyTorch 是否能够使用 CUDA（GPU加速），以及相关的 CUDA 和 cuDNN 版本信息。
# 这对于确保你的深度学习模型能够充分利用 GPU 资源非常重要，尤其是在训练大型模型时。脚本还会显示当前显存的使用情况，帮助你了解 GPU 资源的分配情况。
import torch

# 1. 检查 PyTorch 能不能抓到显卡的手
is_cuda = torch.cuda.is_available()
print(f"1. 是否能使用 CUDA (GPU加速): {is_cuda}")

if is_cuda:
    # 2. 看看显卡的具体型号（你的“引擎”有多强）
    print(f"2. 显卡型号: {torch.cuda.get_device_name(0)}")

    # 3. 看看 PyTorch 关联的 CUDA Toolkit 版本（你的“工具箱”版本）
    print(f"3. PyTorch 关联的 CUDA 版本: {torch.version.cuda}")

    # 4. 看看 cuDNN 版本（这个是深度学习的“加速氮气”，非常关键）
    # cuDNN 是 CUDA Toolkit 里的核心加速组件
    print(f"4. cuDNN 版本: {torch.backends.cudnn.version()}")
    
    # 5. 看看当前环境里显存的使用情况
    print(f"5. 当前已用显存: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
else:
    print("❌ 警告：目前只能用 CPU 跑，你的螺栓识别可能会非常卡！")