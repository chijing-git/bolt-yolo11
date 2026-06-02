---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-family: 'Times New Roman', '宋体', serif;
    font-size: 24px;
  }
  h1 {
    color: #1a3a5c;
    font-size: 36px;
  }
  h2 {
    color: #2c5f8a;
    font-size: 30px;
  }
  table {
    font-size: 18px;
    margin: 0 auto;
  }
  th {
    background-color: #2c5f8a;
    color: white;
  }
---

# 基于视觉引导的螺栓装配机器人系统架构分析

## 从二维检测到六维位姿解算与关节空间执行的全链路技术解析

**答辩人：XXX**  
**日期：2026年5月**

---

## 研究背景与目标

- **任务场景**：工业环境下螺栓目标检测与六自由度（6D）位姿估计
- **核心挑战**：
  - YOLO 二维检测 → 三维位姿解算的跨模态映射
  - 机械臂末端精准抓取的路径规划
- **课题目标**：
  - 构建 YOLO + 点云法向量 + 手眼标定的完整视觉伺服链路
  - 在关节空间中实现避奇点、高安全的运动规划

---

## 系统总体架构

```
YOLO 视觉检测 → BoundingBox ROI → 深度反投影 → 点云生成
    → PCA 法向量估计 → 6D 位姿 → 手眼变换 → 基座坐标系
    → 施密特正交化姿态 → MoveJ_P 安全序列 → 末端执行
```

**三大核心节点**：
1. **视觉检测节点**（boundingbox_pointcloud.py）
2. **坐标变换节点**（cam_to_pose_pointcloud.py）
3. **机械臂控制节点**（pick_pointcloud.py）

---

## 第一章：跨模态特征提取

### 从 Bounding Box 到局部点云的空间映射

- **输入**：YOLO 输出的 2D 包围框 `(x1, y1, x2, y2)`
- **ROI 内缩处理**：边界向内收缩 3 px，抑制边缘混叠效应
- **深度掩码滤波**：有效深度区间 0.15 m ~ 0.85 m
- **像素级反投影**（针孔相机模型）：

$$X_c = \frac{(u - c_x) \cdot Z_c}{f_x},\quad Y_c = \frac{(v - c_y) \cdot Z_c}{f_y}$$

- **三维中心**：有效点云质心 → $\mathbf{p}_{\text{center}}$

---

## 第一章（续）：相机内参动态注入

- 从 `.npz` 标定文件加载高精度内参矩阵 $\mathbf{K}$ 与畸变系数 $\mathbf{D}$
- 摒弃硬编码内参，重投影误差由标定文件显式记录
- **信号流小结**：

$$\text{YOLO}(I_{\text{RGB}}) \rightarrow \text{ROI}_{\text{depth}} \rightarrow \mathcal{P}_{\text{cam}} = \{(X_c^{(i)}, Y_c^{(i)}, Z_c^{(i)})\}$$

✅ 完成**二维像素 → 三维笛卡尔空间**的跨模态映射

---

## 第二章：6D 位姿解算核心理论

### Keypoint-free 范式

| 传统方法（PnP） | **本方案（Point Cloud 法向量）** |
|---|---|
| 需标注 6 个关键点 | **仅需 Bounding Box 标注** |
| PnP 共面退化风险 | **无 PnP 退化** |
| 6 点位置误差敏感 | **N 点均值 → 1/N 方差衰减** |
| 欧拉角万向节死锁 | **法向量 + 施密特正交化 → 无死锁** |
| 方向需启发式规则 | **几何朝向统一（Open3D）** |

---

## 第二章（续）：法向量估计流程

### 为什么选择某方向

1. **Open3D PCA 法向量估计**
   - 局部协方差矩阵 $\mathbf{C}(p_i)$ 特征分解
   - 最小特征值对应特征向量 = 法向量 $\mathbf{n}(p_i)$
   - 搜索半径 15 mm（≈ 螺栓外接圆直径 0.89 倍）

2. **朝向一致性**：`orient_normals_towards_camera_location`
   - 强制 $\mathbf{n} \cdot \mathbf{v}_{\text{view}} > 0$

3. **均值法向量**：$\bar{\mathbf{n}} = \frac{1}{N}\sum \mathbf{n}(p_i)$ → 单位化

4. **6D 位姿输出**：$[\mathbf{p}_{\text{center}}, \hat{\mathbf{n}}_{\text{cam}}]$

---

## 第三章：空间变换与手眼标定

### 齐次坐标变换链

$$\mathbf{P}_{\text{base}} = \mathbf{T}_{\text{end}}^{\text{base}} \cdot \mathbf{T}_{\text{cam}}^{\text{end}} \cdot \mathbf{P}_{\text{cam}}$$

- **手眼矩阵 $\mathbf{T}_{\text{cam}}^{\text{end}}$**：Tsai-Lenz 算法离线标定（Eye-in-Hand）
  - $\mathbf{A}\mathbf{X} = \mathbf{X}\mathbf{B}$ 经典方程
  - 要求 ≥ 10 组有效数据对
- **TF 实时查询**：`base_link → Link6`（1.5 s 缓冲超时）
- **法向量变换**：齐次坐标 $w = 0$ → 仅受旋转影响，不受平移影响

---

## 第三章（续）：末端姿态生成与运动规划

### 法向量驱动的动态姿态

1. 工具 Z 轴 = $-\hat{\mathbf{n}}_{\text{base}}$（指向螺栓内部）
2. **倾角安全限位**：与重力方向夹角 ≤ 35°
3. **施密特正交化**：以世界 X 轴为参考，叉积构造完整右手坐标系

### MoveJ_P 关节空间规划优势

| 特性 | MoveJ_P | MoveL（笛卡尔） |
|---|---|---|
| 奇点规避 | ✅ 关节空间插值 | ❌ 腕部奇点崩溃 |
| 运动平滑性 | ✅ 光滑关节弧线 | 直线约束 |
| 工业成熟度 | ✅ `rm_msgs/MoveJ_P` | — |

---

## 五步安全动作序列

| 步骤 | 目标位置 | 姿态 | 速度 | 物理意义 |
|---|---|---|---|---|
| 1 | $\mathbf{p} + \hat{\mathbf{n}} \times 0.12$ m | 动态四元数 | 0.05 | 飞至目标上方 12 cm |
| 2 | $\mathbf{p} + \hat{\mathbf{n}} \times 0.03$ m | 动态四元数 | 0.05 | 下降至表面上方 3 cm |
| 3 | $\mathbf{p} + \hat{\mathbf{n}} \times 0.12$ m | 动态四元数 | 0.10 | 垂直抬起至安全净空 |
| 4 | $\mathbf{p} + \hat{\mathbf{n}} \times 0.12$ m（Z 提升） | 动态四元数 | 0.10 | **高空脱困**再平移 |
| 5 | 初始观察位姿 | 初始四元数 | 0.10 | 恢复观察姿态 |

每步间隔 3.5 s 物理响应时间

---

## 三条技术路线对比

| 维度 | 亚像素精炼 | Keypoint + PnP | **点云法向量（本方案）** |
|---|---|---|---|
| 标注需求 | BBox（低） | 6 Keypoint（高） | **BBox（低）** |
| 输出维度 | 3D（仅位置） | 6D | **6D** |
| 姿态稳定性 | — | 欧拉角（死锁） | **正交化（无死锁）** |
| 噪声鲁棒性 | 单点敏感 | 6 点敏感 | **N 点均值** |
| 推理开销 | 极低 | 中等 | **低** |
| 法向量一致性 | — | 启发式判断 | **几何统一** |

✅ 本方案在标注效率、噪声鲁棒性、姿态稳定性上均具优势

---

## 核心 ROS 话题拓扑

| 话题 | 消息类型 | 发布者 → 订阅者 |
|---|---|---|
| `/camera/color/image_raw` | Image | RealSense → 视觉检测 |
| `/camera/aligned_depth_to_color/image_raw` | Image | RealSense → 视觉/变换 |
| `/bolt_detect/precise_pose` | Pose | 视觉检测 → 坐标变换 |
| `/bolt_locate_base_pose` | Pose | 坐标变换 → 机械臂控制 |
| `/rm_driver/MoveJ_P_Cmd` | MoveJ_P | 机械臂控制 → 驱动层 |
| `/arm/task_done` | Bool | 机械臂控制 → 视觉检测 |

---

## 总结与创新点

### 主要贡献

1. **Keypoint-free 6D 位姿估计**：免除关键点标注，降低数据制备成本
2. **PCA 法向量解耦**：统计抗噪（$1/N$ 方差衰减），根治万向节死锁
3. **施密特正交化姿态重构**：几何完备的右手坐标系
4. **五步 MoveJ_P 安全序列**：高空脱困 + 倾角限位，物理安全性保障
5. **全链路模块化设计**：视觉 → 变换 → 控制三节点松耦合架构

---

## 致谢

**感谢各位老师批评指正！**

📧 联系方式：xxx@example.com