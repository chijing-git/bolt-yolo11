# task_context — 项目对话上下文速查

> 每次会话的关键决策、参数变更、实验结论记录于此。下次任务开头引用此文件快速恢复上下文。

---

## 2026-05-25 — 训练队列 OOM 诊断 & 多模型 mAP 对比

### 环境信息
- **GPU**: RTX 5070 12GB
- **数据集**: `dataset_dedup_0522_seg_split_aug`（离线增强 ×4，train ~2500-3000 张）
- **模型底座**: YOLO11s-seg (11M 参数)
- **架构变体**: PConv / iRMB / AKConv / DynamicConv
- **训练轮数**: 150 epochs, imgsz=640

---

### batch_train_models.py 关键修复 (2026-05-25)

| 参数 | 原值 | 新值 | 原因 |
|------|------|------|------|
| `amp` | `False` | `True` | 显存 ~11GB → ~6.5GB（RTX 5070 12GB 必须在安全线内） |
| `batch` | `24` | `16` | 留安全余量给 AMP + dataloader 预取 |
| `workers` | `8` | `4` | 降低 CPU 端预取对 CUDA 内存的隐性占用 |
| `cache` | `False` | `'ram'` | 消除每 epoch 磁盘 I/O 瓶颈，加速训练 |
| `patience` | `10` | `20` | 容错 AKConv 等不稳定性架构早期 NaN 震荡 |
| 显存清理 | 无 | `del model` + `torch.cuda.empty_cache()` + `gc.collect()` in `finally` | 每个模型训练后彻底释放 CUDA 缓存，杜绝连续训练级联 OOM |

额外：新增 `torch.cuda.OutOfMemoryError` 专用捕获，OOM 后强制清理再继续下一个模型。

---

### 在线增强决策

- **在线增强全部关闭**（`mosaic=0.0`, `fliplr=0.0`, `flipud=0.0`, `degrees=0.0`, `scale=0.0`, `shear=0.0`, `perspective=0.0`）
- **保持不变**，不开启。

**原因**：
1. 数据已通过 `images_albumentations_seg.py` 离线增强（10 种变换，×4 倍：MotionBlur, CLAHE, GaussNoise, ISONoise, JPEG 压缩, 色温偏移, 亮度对比度, 水平/垂直翻转, 90° 旋转）
2. 开启在线增强会引入不可控的随机变量，**破坏架构对比实验的因果归因**（PConv vs iRMB vs AKConv 的 mAP 差异必须 100% 来自架构本身）
3. 离线增强 + 在线增强叠加会造成双重噪声，螺栓边缘模糊到不可分割

---

### 曾删除的崩坏模型目录

| 目录名 (runs/train/) | 状态 | 原因 |
|----------------------|------|------|
| `bolt_yolo11s_seg_akconv_aug_640` | 1 epoch 崩溃 | AKConv + amp=False 显存溢出 |
| `bolt_yolo11s_seg_pconv_aug_6403` | 3 epoch 崩溃 | 同上，连续训练级联 OOM |
| `bolt_yolo11s_seg_dynamicconv_aug_640` | v1, mAP 仅 0.6142 | 收敛失败 |
| `bolt_yolo11s_seg_dynamicconv_aug_6402` | v2, 仅 9 epoch | 崩溃 |
| `bolt_yolo11s_seg_dynamicconv_aug_6403` | 重复目录 | 合并至 v2 |

---

### 有效对比模型的 Best mAP50(B)

| 模型 | 目录名 (runs/train/) | Best mAP50(B) | 状态 |
|------|---------------------|---------------|------|
| **PConv** | `bolt_yolo11s_seg_pconv_aug_640` | 0.897 | ✅ 完整 |
| **iRMB** | `bolt_yolo11s_seg_irmb_aug_640` | 0.893 | ✅ 完整 |
| AKConv | - | - | ❌ 崩溃，待重训 |
| DynamicConv | - | - | ❌ 崩溃，待重训 |

---

### 相关脚本/文件

| 文件 | 路径 | 用途 |
|------|------|------|
| 批量训练脚本 | `batch_train_models.py` | 依次训练 PConv → iRMB → AKConv |
| 离线增强脚本 | `images_albumentations_seg.py` | train 集 ×4 倍离线增强 |
| 数据集 YAML | `dataset_seg_path_aug.yaml` | 增强后数据集的路径配置 |
| 模型 YAML 配置目录 | `bolt_training_pack/cfg_models_11_seg_novel/` | 各架构的 YOLO .yaml 文件 |
| mAP 对比脚本 | `compare_best_map.py` | 遍历 runs/train/ 提取 Best mAP50(B) |

---

> **下次任务提示**：在对话开头引用"参考 task_context.md 2026-05-25 节"即可还原全部上下文，包括修复后的训练参数、在线增强决策、已删模型清单和有效对比基线。