# -*- coding: utf-8 -*-
"""
学术分析脚本：读取所有 0507 后缀的 YOLO 训练 CSV，生成清晰的 mAP 与 Loss 分离对比图。
- 图表分离：mAP 和 Loss 分别绘制在独立的子图/图片中
- 图例内部防遮挡：Y 轴上限拔高 20%，图例置于上方空白区
- 特征清晰化：linewidth=2.5，grid alpha=0.3，高对比度配色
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
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

# 颜色表 (Tableau 10)
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
LOSS_COLORS = ["#E24A33", "#8EBA42", "#988ED5"]  # box_loss, cls_loss, dfl_loss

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
        display_name = MODEL_NAMES.get(fname, fname)
        df = pd.read_csv(p)
        if len(df) == 0:
            print(f"⚠️  {display_name} 为空，跳过")
            continue
        data[display_name] = df
        print(f"✓ 加载 {display_name}: {len(df)} epochs")
    return data


def set_ylim_with_headroom(ax, data_arrays, headroom=0.20):
    """将 Y 轴上限设为数据最大值的 (1+headroom)，为图例留出上方空白区。"""
    all_vals = []
    for arr in data_arrays:
        arr_clean = arr[~np.isnan(arr) & ~np.isinf(arr)]
        if len(arr_clean) > 0:
            all_vals.append(np.max(arr_clean))
    if all_vals:
        vmax = max(all_vals)
        if np.isfinite(vmax) and vmax > 0:
            ax.set_ylim(top=vmax * (1 + headroom))
    # 同时确保 bottom 不低于 0
    bottom, top = ax.get_ylim()
    if not np.isfinite(bottom) or bottom < 0:
        ax.set_ylim(bottom=0, auto=True)


def style_axes(ax, xlabel="Epoch"):
    """统一美化坐标轴：网格 + 加粗刻度。"""
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3, linewidth=0.6)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=10)


# ================================================================
#  图1: 四模型汇总对比 — 上下两个独立子图（mAP | Loss）
# ================================================================
def plot_overview(data_dict):
    """生成一张含上下两个子图的汇总图：
    上：4 模型 mAP50 + mAP50-95 对比
    下：4 模型 val/box_loss 对比
    """
    fig, (ax_map, ax_loss) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    all_mAP50 = []
    all_box = []

    # ---- 上子图：mAP ----
    for i, (name, df) in enumerate(data_dict.items()):
        epochs = df["epoch"].values
        color = COLORS[i % len(COLORS)]
        window = 5

        mAP50 = df["metrics/mAP50(B)"].values
        mAP50_95 = df["metrics/mAP50-95(B)"].values

        # 原始值 (半透明)
        ax_map.plot(epochs, mAP50, color=color, linewidth=1.0, alpha=0.25)
        ax_map.plot(epochs, mAP50_95, color=color, linewidth=1.0, alpha=0.15, linestyle="--")

        # 移动平均 (粗线)
        if len(mAP50) >= window:
            ax_map.plot(epochs, moving_average(mAP50, window), color=color,
                        linewidth=2.5, label=f"{name} mAP50")
            all_mAP50.append(mAP50)
        if len(mAP50_95) >= window:
            ax_map.plot(epochs, moving_average(mAP50_95, window), color=color,
                        linewidth=2.0, linestyle="--", label=f"{name} mAP50-95")

        # 收集 box_loss 数据用于下方子图
        if "val/box_loss" in df.columns:
            box = df["val/box_loss"].values
            all_box.append(box)

    ax_map.set_ylabel("mAP")
    set_ylim_with_headroom(ax_map, all_mAP50, headroom=0.20)
    # 图例置于上方空白区
    ax_map.legend(loc="upper right", framealpha=0.9, fontsize=8, ncol=2,
                  columnspacing=0.5, handlelength=1.8, borderpad=0.4)
    ax_map.set_title("Convergence Phase: 4-Model mAP Comparison (0507, MA=5)",
                     fontsize=13, weight="bold")
    style_axes(ax_map, xlabel="")

    # ---- 下子图：val/box_loss ----
    for i, (name, df) in enumerate(data_dict.items()):
        epochs = df["epoch"].values
        color = COLORS[i % len(COLORS)]
        window = 5

        if "val/box_loss" in df.columns:
            box = df["val/box_loss"].values
            valid = ~np.isnan(box)
            if valid.sum() >= window:
                box_filled = pd.Series(box).interpolate().values
                ax_loss.plot(epochs, box_filled, color=color, linewidth=0.8, alpha=0.25)
                ax_loss.plot(epochs, moving_average(box_filled, window), color=color,
                             linewidth=2.5, label=f"{name}")

    ax_loss.set_ylabel("val/box_loss")
    set_ylim_with_headroom(ax_loss, all_box, headroom=0.20)
    ax_loss.legend(loc="upper right", framealpha=0.9, fontsize=8, ncol=2,
                   columnspacing=0.5, handlelength=1.8, borderpad=0.4)
    ax_loss.set_title("4-Model val/box_loss Comparison", fontsize=13, weight="bold")
    style_axes(ax_loss, xlabel="Epoch")

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "0507_overview_comparison.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"✓ 已保存 {out_path}")
    return out_path


# ================================================================
#  图2: 四模型独立分析 — mAP 篇 (2×2 子图)
# ================================================================
def plot_mAP_grid(data_dict):
    """2×2 子图，每个模型独占一个子图，展示 mAP50 + mAP50-95 曲线。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    window = 5

    for i, (name, df) in enumerate(data_dict.items()):
        ax = axes[i]
        epochs = df["epoch"].values
        color = COLORS[i % len(COLORS)]

        mAP50 = df["metrics/mAP50(B)"].values
        mAP50_95 = df["metrics/mAP50-95(B)"].values

        # 原始值 (半透明)
        ax.plot(epochs, mAP50, color=color, linewidth=1.0, alpha=0.25)
        ax.plot(epochs, mAP50_95, color=color, linewidth=1.0, alpha=0.15, linestyle="--")

        # 移动平均 (粗线)
        if len(mAP50) >= window:
            ax.plot(epochs, moving_average(mAP50, window), color=color,
                    linewidth=2.5, label=f"mAP50 (MA{window})")
        if len(mAP50_95) >= window:
            ax.plot(epochs, moving_average(mAP50_95, window), color="#C44E52",
                    linewidth=2.0, linestyle="--", label=f"mAP50-95 (MA{window})")

        ax.set_ylabel("mAP")
        set_ylim_with_headroom(ax, [mAP50, mAP50_95], headroom=0.20)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8, borderpad=0.4)
        ax.set_title(f"{name}", fontsize=12, weight="bold")
        style_axes(ax)

    # 隐藏多余子图
    for j in range(len(data_dict), 4):
        axes[j].set_visible(False)

    fig.suptitle("Per-Model mAP Curves (Last 50 Epochs, 0507, MA=5)",
                 fontsize=14, weight="bold", y=1.01)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "0507_mAP_analysis.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"✓ 已保存 {out_path}")
    return out_path


# ================================================================
#  图3: 四模型独立分析 — Loss 篇 (2×2 子图)
# ================================================================
def plot_loss_grid(data_dict):
    """2×2 子图，每个模型独占一个子图，展示 val/box_loss + val/cls_loss + val/dfl_loss。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    window = 5
    loss_labels = ["val/box_loss", "val/cls_loss", "val/dfl_loss"]
    loss_display = ["box_loss", "cls_loss", "dfl_loss"]

    for i, (name, df) in enumerate(data_dict.items()):
        ax = axes[i]
        epochs = df["epoch"].values

        all_loss_arrays = []
        for j, (col, display) in enumerate(zip(loss_labels, loss_display)):
            if col in df.columns:
                val = df[col].values
                valid = ~np.isnan(val)
                if not valid.any():
                    continue
                val_filled = pd.Series(val).interpolate().values
                all_loss_arrays.append(val_filled)
                # 原始 (半透明)
                ax.plot(epochs, val_filled, color=LOSS_COLORS[j % 3], linewidth=0.8, alpha=0.2)
                # MA (粗线)
                if valid.sum() >= window:
                    ax.plot(epochs, moving_average(val_filled, window), color=LOSS_COLORS[j % 3],
                            linewidth=2.5, label=f"{display} (MA{window})")

        ax.set_ylabel("Loss")
        set_ylim_with_headroom(ax, all_loss_arrays, headroom=0.20)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8, borderpad=0.4)
        ax.set_title(f"{name}", fontsize=12, weight="bold")
        style_axes(ax)

    # 隐藏多余子图
    for j in range(len(data_dict), 4):
        axes[j].set_visible(False)

    fig.suptitle("Per-Model Loss Curves (Last 50 Epochs, 0507, MA=5)",
                 fontsize=14, weight="bold", y=1.01)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "0507_loss_analysis.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"✓ 已保存 {out_path}")
    return out_path


# ================================================================
#  统计输出
# ================================================================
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

        mAP50_std = last10["metrics/mAP50(B)"].std()
        box_std = last10["val/box_loss"].std()

        print(f"\n--- {name} ---")
        print(f"  mAP50:     {mAP50_mean:.4f} ± {mAP50_std:.4f}")
        print(f"  mAP50-95:  {mAP50_95_mean:.4f}")
        print(f"  Box Loss:  {box_mean:.4f} ± {box_std:.4f}")
        print(f"  Cls Loss:  {cls_mean:.4f}")
        print(f"  DFL Loss:  {dfl_mean:.4f}")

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

    data = load_csv_files()
    if len(data) < 2:
        print("⚠️  至少需要 2 个模型才能对比，退出。")
        exit(1)

    # 1. 统计输出
    print_stats(data)

    # 2. 生成三张图表
    plot_overview(data)      # 上下双子图：mAP 汇总 + Loss 汇总
    plot_mAP_grid(data)      # 2×2 mAP 独立分析
    plot_loss_grid(data)     # 2×2 Loss 独立分析

    print("\n✓ 所有图表已生成完毕：")
    print("  • 0507_overview_comparison.png  (上下子图：mAP + Loss 汇总)")
    print("  • 0507_mAP_analysis.png         (2×2 mAP 独立分析)")
    print("  • 0507_loss_analysis.png        (2×2 Loss 独立分析)")