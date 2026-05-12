#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================================
# 【RMSE 自动分析工具：全局配置区】
# ==========================================================
# 指向我们刚刚两个识别脚本共同写入的那个数据表
LOG_FILE = '/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/bolt_experiment_log.csv'

# ！！！【绝对真值 Ground Truth】！！！
# 专家提醒：请填入你机械臂在完美对准状态下，记录到的绝对稳定坐标。
# 这里我先填入一个假设值，你跑出真实数据后必须修改这里！
GT_X_PX = 808.0   # 完美的 X 像素中心
GT_Y_PX = 475.5   # 完美的 Y 像素中心
GT_Z_M  = 0.335   # 完美的 Z 物理深度 (米)

# 【像素当量转换】
# 用于将像素误差 (Pixel) 转换为物理误差 (mm)
# 计算公式: 深度(mm) / 相机焦距fx = 335 / 900 ≈ 0.37
PX_TO_MM = 0.37 
# ==========================================================

def calculate_metrics():
    if not os.path.exists(LOG_FILE):
        print(f"❌ 专家警告：找不到实验日志文件 {LOG_FILE}。请先运行机械臂和识别脚本采集数据！")
        return

    # 读取 CSV 数据
    df = pd.read_csv(LOG_FILE)
    algos = df['Algorithm'].unique()
    
    results = []

    print("\n" + "="*65)
    print(f"{'算法标识 (Algorithm)':<25} | {'RMSE_X(mm)':<10} | {'RMSE_Y(mm)':<10} | {'RMSE_Z(mm)':<10}")
    print("-" * 65)

    for algo in algos:
        data = df[df['Algorithm'] == algo]
        
        # 1. 计算各轴的物理误差距离 (mm)
        err_x = (data['Final_X_px'] - GT_X_PX) * PX_TO_MM
        err_y = (data['Final_Y_px'] - GT_Y_PX) * PX_TO_MM
        err_z = (data['Final_Z_m'] - GT_Z_M) * 1000.0 # 深度直接将米转为毫米
        
        # 2. 核心 RMSE 公式: 误差平方 -> 求平均 -> 开根号
        rmse_x = np.sqrt(np.mean(err_x**2))
        rmse_y = np.sqrt(np.mean(err_y**2))
        rmse_z = np.sqrt(np.mean(err_z**2))
        
        results.append({
            'Algorithm': algo,
            'RMSE_X': rmse_x,
            'RMSE_Y': rmse_y,
            'RMSE_Z': rmse_z
        })
        
        print(f"{algo:<25} | {rmse_x:10.3f} | {rmse_y:10.3f} | {rmse_z:10.3f}")

    print("="*65 + "\n")

    # --- 3. 自动生成学术对比图表 ---
    if len(results) > 0:
        res_df = pd.DataFrame(results)
        res_df.set_index('Algorithm').plot(kind='bar', figsize=(10, 6), colormap='viridis')
        plt.title('RMSE Comparison between Algorithms (Unit: mm)', fontsize=14, fontweight='bold')
        plt.ylabel('RMSE Error (mm)', fontsize=12)
        plt.xlabel('Detection Algorithm', fontsize=12)
        plt.xticks(rotation=15)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # 导出高清图片供论文直接使用
        output_img = "/root/bolt_work/ruierman_ws/src/bolt_detect/scripts/rmse_comparison.png"
        plt.savefig(output_img, dpi=300)
        print(f"✅ 专家提示：学术对比柱状图已生成并保存至 -> {output_img}")
        
        # 如果你是在带有桌面的 Ubuntu 上运行，可以取消下面这行的注释直接预览图片
        # plt.show() 

if __name__ == "__main__":
    calculate_metrics()
