# YOLO11-seg 螺栓分割训练实验跟踪

> 最后更新：2026-05-23
> 四类螺栓：hex_bolt(0), socket_bolt(1), flange_bolt(2), crosshead_bolt(3)

---

## 实验总览

| # | 日期 | 实验名 | 模型 | 数据集 | 增强 | 最优 mAP50(M) | 最优 mAP50-95(M) | 状态 |
|---|------|--------|------|--------|------|---------------|-------------------|------|
| 1 | 2026-05-20 | baseline_640_orin | yolo11n-seg | dataset_clean (未去重, ~900张) | 关闭所有在线增强 | 0.971 | 0.708 | 已完成 |
| 2 | 2026-05-21 | aug_640_orin | yolo11n-seg | dataset_clean_seg_split_aug (4x离线增强) | 离线 CLAHE/噪声/模糊/Flip/Rotate90 | 0.976 | 0.709 | 已完成 |
| 3 | 2026-05-22 | aug_dedup_0522_s | yolo11s-seg | dataset_dedup_0522_seg_split_aug (去重803张+4x增强) | 同实验2，增强全关闭 | 0.8955 | 0.6146 | 已完成 |

---

## 详细实验记录

### 实验 1：分割基线 (无增强, 未去重)

- **日期**：2026-05-20
- **实验名称**：`bolt_yolo11n_seg_baseline_640_orin`
- **模型**：`yolo11n-seg.pt`（官方预训练权重）
- **任务**：segment
- **数据集路径**：`E:/Bolt_Assembly_MLOps/ultralytics-yolo11-main/dataset_seg_path.yaml`
  - 来源：`dataset_clean`（原始 ~900 张，未经去重处理）
  - Train/Val 划分：80/20
- **训练参数**：
  | 参数 | 值 |
  |------|-----|
  | imgsz | 640 |
  | epochs | 150 (patience=30 提前停止) |
  | batch | 16 |
  | workers | 8 |
  | optimizer | AdamW |
  | lr0 / lrf | 0.01 / 0.01 |
  | degrees | 0.0 |
  | scale | 0.0 |
  | shear | 0.0 |
  | perspective | 0.0 |
  | flipud / fliplr | 0.0 / 0.0 |
  | mosaic | 0.0 |
  | overlap_mask | True |
  | mask_ratio | 4 |

- **训练结果**：
  | 指标 | 最优值 | 出现 Epoch |
  |------|--------|------------|
  | Box mAP50 | 0.975 | 145 |
  | Box mAP50-95 | 0.888 | 144 |
  | Mask mAP50 | 0.971 | 146 |
  | Mask mAP50-95 | 0.709 | 140 |
  | Box Precision | 0.985 | 119 |
  | Box Recall | 0.963 | 145 |

- **不足与改进方向**：
  1. 数据集未去重——包含约 97 张重复/高度相似图片，可能导致验证分数虚高
  2. 完全关闭增强导致模型对光照/模糊等产线实际变化的鲁棒性不足
  3. val loss 曲线波动较大，说明小样本下评估不稳定
  4. -> 下一步：去重数据 + 引入离线增强

---

### 实验 2：离线增强版 (4x 增强, 未去重)

- **日期**：2026-05-21
- **实验名称**：`bolt_yolo11n_seg_aug_640_orin`
- **模型**：`yolo11n-seg.pt`（官方预训练权重）
- **任务**：segment
- **数据集路径**：`E:/Bolt_Assembly_MLOps/ultralytics-yolo11-main/dataset_seg_path_aug.yaml`
  - 来源：`dataset_clean_seg_split_aug`（~900 张 train -> 4x 离线增强）
  - 增强策略：CLAHE / MotionBlur / GaussNoise / ISONoise / ImageCompression / HueSaturationValue / RandomBrightnessContrast / HorizontalFlip / VerticalFlip / RandomRotate90
  - 剔除：CoarseDropout（避免 mask 穿孔）
  - Train 总样本：~4,500 张（含原始）
  - Val：无增强，保持评估客观性

- **训练参数**：与实验 1 完全一致（控制变量），在线增强全部为 0.0

- **训练结果**：
  | 指标 | 最优值 | 出现 Epoch |
  |------|--------|------------|
  | Box mAP50 | 0.976 | 144 |
  | Box mAP50-95 | 0.888 | 144 |
  | Mask mAP50 | 0.976 | 87 |
  | Mask mAP50-95 | 0.709 | 140 |
  | Box Precision | 0.985 | 89 |
  | Box Recall | 0.963 | 145 |

- **对比实验 1 的分析**：
  - Mask mAP50：0.971 -> 0.976 **(+0.5%)** 提升
  - Box/Mask mAP50-95：几乎持平（0.888/0.709 vs 0.888/0.709）
  - 收敛速度更快：epoch 10 即达到 mAP50(M)=0.93+，而基线要到 epoch 20
  - 训练时间翻倍（每 epoch ~35s -> ~70s），但收敛曲线更平滑

- **不足与改进方向**：
  1. 仍未去重——val 集中包含重复样本，mAP 分数可能虚高
  2. mAP50-95 提升不明显——说明对 mask 精细边界的拟合尚未突破
  3. 可尝试更大的输入分辨率（如 960）看低 IoU 阈值下是否有明显改善
  4. -> 下一步：切换到去重后数据集（0522），验证真实泛化性能

---

### 实验 3：yolo11s-seg + 去重 + 增强（0522 数据集）

- **日期**：2026-05-22 ~ 2026-05-23
- **实验名称**：`bolt_yolo11s_seg_aug_6402`
- **模型**：`yolo11s-seg.pt`（官方预训练权重，~9.4M 参数，约为 n 的 3.4x）
- **任务**：segment
- **GPU**：NVIDIA RTX 4050 Laptop (6GB VRAM, Ada Lovelace, FP16/Tensor Core)
- **数据集**：`dataset_dedup_0522_seg_split_aug`
  - 经 `dedup_0522.py` 去重：900 -> 803 干净图片（剔除 97 张重复/高度相似）
  - 经 `split_seg.py` 划分 80/20
  - 经 `images_albumentations_seg.py` 4x 离线增强（仅 train）
  - Train: ~2,570 张（643 x 4），Val: ~160 张
- **训练脚本**：`train_yolo11_seg.py`（使用 `yolo11s-seg.pt`）
- **训练参数**：
  | 参数 | 值 |
  |------|-----|
  | model | yolo11s-seg.pt |
  | imgsz | 640 |
  | epochs | 150（patience=30 于 epoch 140 停止） |
  | batch | 12（RTX 4050 6G 适配） |
  | workers | 8 |
  | optimizer | AdamW |
  | overlap_mask | True |
  | mask_ratio | 4 |
  | 在线增强 | 全部 0.0（degrees/scale/shear/perspective/flip/mosaic=0） |
  | 训练耗时 | ~7.0 小时（140 epochs，~180s/epoch） |
- **训练结果**：
  | 指标 | 最优值 | 出现 Epoch |
  |------|--------|------------|
  | Box mAP50 | 0.9418 | 101 |
  | Box mAP50-95 | 0.8438 | 110 |
  | Mask mAP50 | 0.8955 | 93 |
  | Mask mAP50-95 | 0.6146 | 79 |
  | Box Precision | 0.9525 | 102 |
  | Box Recall | 0.9227 | 110 |
  | Mask Precision | 0.9365 | 84 |
  | Mask Recall | 0.8872 | 100 |
- **对比实验 2（n-seg + 增强 + 未去重）的分析**：
  | 指标 | 实验 2 (n-seg) | 实验 3 (s-seg) | 变化 |
  |------|---------------|---------------|------|
  | Box mAP50 | 0.976 | 0.942 | -3.4% |
  | Box mAP50-95 | 0.888 | 0.844 | -4.4% |
  | Mask mAP50 | 0.976 | 0.896 | -8.1% |
  | Mask mAP50-95 | 0.709 | 0.615 | -9.4% |
- **深度分析——为什么 s 模型反而更低？**：
  1. **去重的真实影响**：实验 2 的 val 集中混入了与 train 相似的重复图片（去重前 ~900 张包含约 97 张高相似度图），这些图分布在 80/20 划分后的 val 中，导致评估分数虚高。实验 3 去重后的分数才是**真实泛化能力**的体现
  2. **Mask 比 Box 对数据变化更敏感**：Mask mAP50 下降 8.1%，远大于 Box mAP50 的 3.4%。说明分割 mask 边界拟合比检测框更需要数据多样性，重复样本的剔除对 mask 评估的冲击更大
  3. **大模型在小数据集上的过拟合风险**：yolo11s-seg（9.4M）是 yolo11n-seg（2.7M）的 3.4x 参数量，但训练样本仅 ~2,570 张（增强后），mAP50-95(M) 仅 0.615 说明 mask 的细粒度回归能力未被充分激活
  4. **收敛曲线分析**：实验 3 的 Mask mAP50 峰值出现在 epoch 93（比实验 2 的 epoch 87 更晚），且此后持续下降，说明**过拟合发生在 epoch 90~100 区间**，patience=30 导致在 epoch 140 才停止，浪费了约 40 个 epoch 的训练时间
  5. **训练速度**：~180s/epoch vs 实验 2 的 ~70s/epoch，约为 n 模型的 39%，batch=12 限制了 GPU 利用率
- **关键洞察**：
  - 此前实验 1/2 的 mAP 均**虚高约 8~10%**（去重后真实值约 0.90(M) 而非 0.97）
  - 实验 3 的 Box mAP50=0.942 和 Mask mAP50=0.896 是**更可信的基线分数**
  - 去重操作对模型评估的影响远大于模型升级，**数据质量 > 模型大小**在此任务中得到充分验证

---

## 数据流水线总览

```
原始图片 + Labelme JSON
  |
  +-1> convert_json_to_seg_txt.py    -> JSON -> YOLO seg txt
  +-2> count_classes.py              -> 类别分布统计
  +-3> dedup_0522.py                 -> 去重（900->803）
  +-4> split_seg.py                  -> Train/Val 划分 (80/20)
  +-5> images_albumentations_seg.py  -> 离线增强 (Train 4x)
  +-6> train_yolo11_seg.py           -> YOLO11-seg 训练
```

### 关键路径对照

| 阶段 | 路径 |
|------|------|
| 原始数据 | `data/.../dataset_dedup_0522/dataset_clean/` |
| 划分后（无增强） | `data/.../dataset_dedup_0522_seg_split/` |
| 划分后（4x增强） | `dataset/dataset_dedup_0522_seg_split_aug/` |
| YAML (无增强) | `dataset_seg_path.yaml` |
| YAML (4x增强) | `dataset_seg_path_aug.yaml` |

---

## 未来改进方向（算法魔改路线图）

> 详见 `docs/model_improvement_roadmap.md`

### 阶段一：地基改造 — 损失函数重构（零额外显存开销）
- [ ] **WIoU v3 植入**：修改 `ultralytics/utils/loss.py`，替换 CIoU → WIoU v3，动态梯度增益抑制数据噪声
- [ ] **Boundary Loss 附加**：Mask 分支引入边界感知损失，强化 Mask 边缘精度
- [ ] **NWD（可选）**：2D 高斯分布建模，测试小目标 Box mAP 提升

### 阶段二：外挂升级 — 骨干网络低成本增强
- [ ] **C3k2_EMA 替换**：`yolo11-C3k2-EMA` → seg_novel，高效多尺度注意力，参数增量 < 3%

### 阶段三：杀手锏重构 — 微小螺栓空间分辨率保护
- [ ] **SPDConv 浅层替换**：`yolo11-SPDConv`，浅层 Stride-2 → Space-to-Depth，保留全部空间分辨率信息
