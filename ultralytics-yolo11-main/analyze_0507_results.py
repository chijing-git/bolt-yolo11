# -*- coding: utf-8 -*-
"""
学术分析脚本：读取所有 0507 后缀的 YOLO 训练 CSV，生成双 Y 轴学术对比图。
- 左轴：mAP50 / mAP50-95
- 右轴：val/box_loss / val/cls_loss / val/dfl_loss
- 叠加移动平均线（窗口=5）以消除噪声。
"""

import os
import glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ======================== 全局设置 ========================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 8,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

# 颜色表 (Tableau 10)
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
MODEL_NAMES = {
    "results_11n_baseline": "YOLOv11n Baseline",
    "results_P2": "P2",
    "results_ASF": "ASF",
    "results-P2_ASF": "P2 + ASF",
}


def moving_average(data, window=5):
    """计算简单移动平均，首部不足窗口用原始值填充。"""
    if len(data) < window:
        return data
    ma = np.convolve(data, np.ones(window) / window, mode="valid")
    # 前面填充原始值
    pad = data[: window - 1]
    return np.concatenate([pad, ma])


def load_csv_files():
    """用 os.path 匹配 runs/train/*0507*/results*.csv，返回 {模型名: DataFrame} 字典。"""
    base = "runs/train"
    pattern = os.path.join(base, "*0507*", "results*.csv")
    csv_paths = glob.glob(pattern)
    if not csv_paths:
        raise FileNotFoundError(f"未找到 0507 CSV 文件，搜索模式: {pattern}")

    data = {}
    for p in sorted(csv_paths):
        fname = os.path.splitext(os.path.basename(p))[0]
        display_name = MODEL_NAMES.get(fname, fname)  # fallback to filename
        df = pd.read_csv(p)
        if len(df) == 0:
            print(f"⚠️  {display_name} 为空，跳过")
            continue
        data[display_name] = df
        print(f"✓ 加载 {display_name}: {len(df)} epochs")
    return data


def make_two_axes_plot(ax, df, model_name, color, use_ma=True, window=5):
    """
    在给定 ax 上绘制双 Y 轴：
    - 左轴：mAP50(B) + mAP50-95(B)（实线 = 原始，虚线 = 移动平均）
    - 右轴：val/box_loss, val/cls_loss, val/dfl_loss（细线 = 原始，粗线 = MA）
    """
    epochs = df["epoch"].values
    ax2 = ax.twinx()

    # ---- 左轴：mAP ----
    mAP50_raw = df["metrics/mAP50(B)"].values
    mAP50_95_raw = df["metrics/mAP50-95(B)"].values
    # 过滤 epoch 0（mAP 为 0）
    mask = mAP50_raw > 0.001

    (line_map50,) = ax.plot(epochs, mAP50_raw, color=color, linewidth=1.0,
                              alpha=0.5, label=f"{model_name} mAP50")
    (line_map50_95,) = ax.plot(epochs, mAP50_95_raw, color=color, linewidth=1.0,
                                alpha=0.3, linestyle="--", label=f"{model_name} mAP50-95")

    if use_ma and len(mAP50_raw) >= window:
        mAP50_ma = moving_average(mAP50_raw, window)
        ax.plot(epochs, mAP50_ma, color=color, linewidth=1.8,
                label=f"{model_name} mAP50 (MA{window})")
        mAP50_95_ma = moving_average(mAP50_95_raw, window)
        ax.plot(epochs, mAP50_95_ma, color=color, linewidth=1.4, linestyle="--",
                label=f"{model_name} mAP50-95 (MA{window})")

    # ---- 右轴：Loss ----
    loss_colors = ["#E24A33", "#8EBA42", "#988ED5"]  # red, green, purple
    loss_labels = ["val/box_loss", "val/cls_loss", "val/dfl_loss"]
    for i, (col, lc) in enumerate(zip(loss_labels, loss_colors)):
        if col in df.columns:
            val = df[col].values
            # 去除 NaN
            valid = ~np.isnan(val)
            if not valid.any():
                continue
            ax2.plot(epochs[valid], val[valid], color=lc, linewidth=0.8, alpha=0.4,
                     linestyle=(0, (3, 1)))
            if use_ma and valid.sum() >= window:
                val_filled = pd.Series(val).interpolate().values
                val_ma = moving_average(val_filled, window)
                ax2.plot(epochs, val_ma, color=lc, linewidth=1.5,
                         label=f"{model_name} {col.split('/')[-1]} (MA{window})")

    # 轴标签
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP", color="#4C72B0")
    ax2.set_ylabel("Loss", color="#E24A33")
    ax.tick_params(axis="y", labelcolor="#4C72B0")
    ax2.tick_params(axis="y", labelcolor="#E24A33")

    return line_map50, line_map50_95


def plot_overview(data_dict):
    """图1：四模型 mAP50 + val/box_loss 对比（双 Y 轴），整张图。"""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax2 = ax.twinx()

    lines_map, lines_loss = [], []
    for i, (name, df) in enumerate(data_dict.items()):
        epochs = df["epoch"].values
        color = COLORS[i % len(COLORS)]
        window = 5

        # mAP50 原始 + MA
        mAP50 = df["metrics/mAP50(B)"].values
        ax.plot(epochs, mAP50, color=color, linewidth=0.8, alpha=0.4)
        if len(mAP50) >= window:
            mAP50_ma = moving_average(mAP50, window)
            l1, = ax.plot(epochs, mAP50_ma, color=color, linewidth=1.8,
                          label=f"{name} mAP50")
            lines_map.append(l1)

        # val/box_loss 原始 + MA
        if "val/box_loss" in df.columns:
            box = df["val/box_loss"].values
            valid = ~np.isnan(box)
            if valid.any():
                box_filled = pd.Series(box).interpolate().values
                if len(box_filled) >= window:
                    box_ma = moving_average(box_filled, window)
                    l2, = ax2.plot(epochs, box_ma, color=color, linewidth=1.5,
                                   linestyle="--", label=f"{name} box_loss")
                    lines_loss.append(l2)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("mAP50", color="#4C72B0", fontsize=12)
    ax2.set_ylabel("val/box_loss", color="#E24A33", fontsize=12)
    ax.tick_params(axis="y", labelcolor="#4C72B0")
    ax2.tick_params(axis="y", labelcolor="#E24A33")

    # 合并图例
    all_lines = lines_map + lines_loss
    labels = [l.get_label() for l in all_lines]
    ax.legend(all_lines, labels, loc="lower right", ncol=2, framealpha=0.9,
              fontsize=7.5)

    ax.set_title("Convergence Phase: 4-Model mAP50 & val/box_loss Comparison (0507)", fontsize=13, weight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "0507_overview_comparison.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"✓ 已保存 {out_path}")
    return out_path


def plot_single_model(data_dict):
    """图2：每个模型独立子图（2×2），均在单张图中。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for i, (name, df) in enumerate(data_dict.items()):
        ax = axes[i]
        color = COLORS[i % len(COLORS)]
        make_two_axes_plot(ax, df, name, color, use_ma=True, window=5)

        # 合并左右轴图例
        lines_left, labels_left = ax.get_legend_handles_labels()
        ax2 = ax.get_shared_y_axes().get_siblings(ax)
        # twinx legend
        for a in ax.figure.axes:
            if a is not ax and a.bbox.bounds == ax.bbox.bounds:
                lines_right, labels_right = a.get_legend_handles_labels()
                all_lines = lines_left + lines_right
                all_labels = labels_left + labels_right
                # 去重
                seen = set()
                unique_lines, unique_labels = [], []
                for ln, lb in zip(all_lines, all_labels):
                    if lb not in seen:
                        seen.add(lb)
                        unique_lines.append(ln)
                        unique_labels.append(lb)
                ax.legend(unique_lines, unique_labels, loc="lower right",
                          fontsize=6.5, ncol=2, framealpha=0.85)
                break

        ax.set_title(f"{name}", fontsize=12, weight="bold")
        ax.grid(True, alpha=0.3)

    # 隐藏多余子图
    for j in range(len(data_dict), 4):
        axes[j].set_visible(False)

    fig.suptitle("Per-Model Convergence Analysis (Last 50 Epochs, 0507)",
                 fontsize=14, weight="bold", y=1.01)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "0507_per_model_analysis.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"✓ 已保存 {out_path}")
    return out_path


def print_stats(data_dict):
    """打印每个模型最后 10 epoch 的均值统计。"""
    print("\n" + "=" * 70)
    print("  最后 10 Epoch 均值统计 (收敛阶段)")
    print("=" * 70)
    for name, df in data_dict.items():
        last10 = df.tail(10)
        mAP50_mean = last10["metrics/mAP50(B)"].mean()
        mAP50_95_mean = last10["metrics/mAP50-95(B)"].mean()
        box_mean = last10["val/box_loss"].mean()
        cls_mean = last10["val/cls_loss"].mean() if "val/cls_loss" in df.columns else float("nan")
        dfl_mean = last10["val/dfl_loss"].mean() if "val/dfl_loss" in df.columns else float("nan")

        # 波动性（最后10epoch标准差）
        mAP50_std = last10["metrics/mAP50(B)"].std()
        box_std = last10["val/box_loss"].std()

        print(f"\n--- {name} ---")
        print(f"  mAP50:     {mAP50_mean:.4f} ± {mAP50_std:.4f}")
        print(f"  mAP50-95:  {mAP50_95_mean:.4f}")
        print(f"  Box Loss:  {box_mean:.4f} ± {box_std:.4f}")
        print(f"  Cls Loss:  {cls_mean:.4f}")
        print(f"  DFL Loss:  {dfl_mean:.4f}")

        # 收敛判断
        if box_std < 0.005 and mAP50_std < 0.002:
            print(f"  >> 判断：已高度收敛 ✓")
        elif box_std < 0.01 and mAP50_std < 0.005:
            print(f"  >> 判断：基本收敛，轻微波动")
        else:
            print(f"  >> 判断：仍有明显波动，或需更多训练")

    print("\n" + "=" * 70)


# ======================== 主流程 ========================
if __name__ == "__main__":
    print("=" * 60)
    print("  0507 实验结果学术分析脚本")
    print("=" * 60)

    # 1. 加载数据
    data = load_csv_files()
    if len(data) < 2:
        print("⚠️  至少需要 2 个模型才能对比，退出。")
        exit(1)

    # 2. 统计输出
    print_stats(data)

    # 3. 生成图表
    plot_overview(data)
    plot_single_model(data)

    print("\n✓ 所有图表已生成完毕。")