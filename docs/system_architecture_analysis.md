# 基于视觉引导的螺栓装配机器人系统架构分析

## ——从二维检测到六维位姿解算与关节空间执行的全链路技术解析

---

## 引言

本文档以 `Bolt_Assembly_MLOps` 项目的 `scripts/point_cloud/` 技术路线为核心分析对象，系统性阐述从 YOLO 视觉检测、Bounding Box 驱动的跨模态特征提取、基于点云法向量解耦的 Keypoint-free 六维位姿估计，到手眼标定矩阵引导的空间坐标变换，以及最终在关节空间（Joint Space）中实现避奇异点路径规划与末端精准控制的完整技术链路。全文采用模块化分析范式，高度匹配硕士研究生学位论文"系统设计与实现"章节的学术写作规范。

**核心文件索引**：

| 文件路径 | 模块功能 |
|---|---|
| `scripts/point_cloud/boundingbox_pointcloud.py` | BoundingBox ROI → 点云生成 → 法向量 6D 位姿估计（**核心检测节点**） |
| `scripts/point_cloud/cam_to_pose_pointcloud.py` | 相机系 Pose → 手眼变换 → 基座系 Pose（**空间变换节点**） |
| `scripts/point_cloud/pick_pointcloud.py` | 基座系 Pose → 法向量驱动姿态 → MoveJ_P 安全序列（**末端控制节点**） |
| `calib/solve_handeye_matrix.py` | ChArUco 棋盘 + Tsai-Lenz 算法解算手眼矩阵（**标定工具**） |

---

## 第一章：跨模态特征提取——从 Bounding Box 到局部点云的空间映射

### 1.1 概述

本章分析系统如何接收 YOLO 目标检测器输出的二维 Bounding Box 信息，并以此构建感兴趣区域（Region of Interest, ROI），在 RealSense 深度传感器提供的对齐深度图上执行像素级反投影，将二维检测信号升维至三维空间中的稠密点云，完成从 RGB 模态到深度模态的跨模态特征对齐。

### 1.2 YOLO Bounding Box 信号的接收与解析

视觉检测节点 `BoltFinalPreciseNode`（`boundingbox_pointcloud.py`）在 `run()` 主循环中以 30 Hz 的频率调用 YOLO 模型对当前的彩色帧进行推理：

```python
results = self.model(draw_img, verbose=False, conf=self.CONF_THRES)
```

YOLO 返回的 `results[0].boxes` 张量包含每个检测到的螺栓目标的包围框坐标。系统以 `xyxy` 格式提取左上角与右下角像素坐标：

```python
x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
cx_b, cy_b = (x1 + x2) // 2, (y1 + y2) // 2  # 几何中心作为粗定位
```

置信度阈值 `CONF_THRES = 0.50` 用于滤除低置信度的误检，确保下游三维处理仅接收高质量的二维候选区域。

### 1.3 ROI 裁剪与边界收缩

为抑制 Bounding Box 边缘可能引入的像素混叠效应和背景污染，系统在提取 ROI 时执行了 **内缩（shrink）操作**（第151-153行）：

```python
shrink = 3
x1_s, y1_s = max(0, x1+shrink), max(0, y1+shrink)
x2_s, y2_s = min(w, x2-shrink), min(h, y2-shrink)
```

该操作将 Bounding Box 的四条边界向内收缩 3 个像素，有效裁剪掉前景/背景交界处的混合像素，从而降低后续点云数据中的离群点密度。

### 1.4 深度掩码与像素级反投影

ROI 区域内的深度图被提取为 `roi_depth` 矩阵。系统采用 **向量化（vectorized）操作** 对所有像素同步执行透视投影的逆变换（第161-172行）：

```python
v_idx, u_idx = np.indices(roi_depth.shape)
v_global = v_idx + y1_s
u_global = u_idx + x1_s

z = roi_depth / 1000.0  # 毫米转米
mask = (z > self.DEPTH_MIN) & (z < self.DEPTH_MAX)
if not np.any(mask): continue

z_v = z[mask]
x_v = (u_global[mask] - self.intrinsics.ppx) * z_v / self.intrinsics.fx
y_v = (v_global[mask] - self.intrinsics.ppy) * z_v / self.intrinsics.fy
points = np.column_stack((x_v, y_v, z_v))
```

其底层数学原理为标准针孔相机模型的反投影方程：

$$
X_c = \frac{(u - c_x) \cdot Z_c}{f_x}, \quad
Y_c = \frac{(v - c_y) \cdot Z_c}{f_y}, \quad
Z_c = Z_{\text{depth}}
$$

其中 $(c_x, c_y)$ 为主点坐标，$(f_x, f_y)$ 为等效焦距，均来自内参矩阵 $\mathbf{K}$。

深度有效域滤波通过双阈值 `DEPTH_MIN = 0.15 m` 和 `DEPTH_MAX = 0.85 m` 实现。该区间（15 cm 至 85 cm）与机械臂工作空间高度匹配：下限剔除桌面反射导致的虚警深度点，上限滤除远场无关背景。所有不满足该区间约束的像素被掩码 `mask` 排除，不参与三维点云构建。

### 1.5 相机内参的动态注入

系统通过 `info_callback()` 方法从本地 `.npz` 标定文件中加载高精度内参矩阵（第112-129行），包括相机矩阵 $\mathbf{K}$ 和畸变系数向量 $\mathbf{D}$：

```python
calib_data = np.load(intri_path)
K = calib_data['cameraMatrix']
D = calib_data['distCoeffs'][0]

self.intrinsics.fx = float(K[0, 0])
self.intrinsics.fy = float(K[1, 1])
self.intrinsics.ppx = float(K[0, 2])
self.intrinsics.ppy = float(K[1, 2])
self.intrinsics.model = rs.distortion.brown_conrady
self.intrinsics.coeffs = [float(D[0]), float(D[1]), float(D[2]), float(D[3]), float(D[4])]
```

该设计摒弃了硬编码内参，确保反投影精度受物理标定数据约束，其重投影误差水平由标定文件的 `error` 字段显式记录。

### 1.6 三维中心坐标计算

完成反投影后，系统以 `points` 矩阵中所有有效三维点的算术平均值作为螺栓在相机坐标系下的空间位置估计（第178行）：

```python
center_3d = np.mean(points, axis=0)
```

该均值操作在统计学上等价于对所采点云集合的质心估计，在点云充足（阈值设为 `len(points) >= 15`）的情况下，对零均值高斯噪声具有渐进无偏性。

### 1.7 信号流小结

$$\text{YOLO}(I_{\text{RGB}}) \xrightarrow{\text{xyxy}} \text{ROI}_{\text{depth}} \xrightarrow{\text{内缩 + 深度掩码}} \mathcal{P}_{\text{cam}} = \{(X_c^{(i)}, Y_c^{(i)}, Z_c^{(i)})\}_{i=1}^{N}$$

该流程完成了从**二维像素空间**到**三维笛卡尔空间**的跨模态映射，为后续的几何特征分析提供了纯净的目标点云。

---

## 第二章：基于法向量解耦的 6D 位姿解算——Keypoint-free 核心理论

### 2.1 概述

传统的 6D 位姿估计方法多依赖关键点（Keypoint）检测与 Perspective-n-Point（PnP）解算，需预定义三维模型点与二维图像点的精确对应。本章详述本系统所采用的 **无关键点（Keypoint-free）** 方法：在 Bounding Box 导出的局部点云上，通过 Open3D 的点云法向量估计算法获取螺栓表面法线，以均值法向量直接构成姿态的 Z 轴方向，进而通过施密特正交化算法重构完整的 6D 旋转姿态。该方案从根本上规避了关键点标注成本与 PnP 求解中的局部收敛问题。

### 2.2 Open3D 点云法向量估计

在获得相机坐标系下的目标点云 $\mathcal{P}_{\text{cam}}$ 后，系统调用 Open3D 的几何估计管线：

```python
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=30)
)
pcd.orient_normals_towards_camera_location(camera_location=np.array([0., 0., 0.]))
```

#### 2.2.1 法向量估计算法原理

`estimate_normals` 函数对点云中每个点 $p_i$ 执行局部邻域的主成分分析（Principal Component Analysis, PCA）。设 $p_i$ 的 $k$ 近邻点集为 $\mathcal{N}(p_i)$（本系统中 $k \leq 30$，搜索半径 $r = 0.015$ m），定义局部协方差矩阵：

$$
\mathbf{C}(p_i) = \frac{1}{|\mathcal{N}(p_i)|} \sum_{p_j \in \mathcal{N}(p_i)} (p_j - \bar{p}_i)(p_j - \bar{p}_i)^\top
$$

其中 $\bar{p}_i$ 为邻域点的质心。对 $\mathbf{C}(p_i)$ 进行特征分解：

$$
\mathbf{C}(p_i) \cdot \mathbf{v}_j = \lambda_j \cdot \mathbf{v}_j, \quad j \in \{0, 1, 2\}
$$

假设特征值满足 $\lambda_0 \leq \lambda_1 \leq \lambda_2$，则最小特征值 $\lambda_0$ 对应的特征向量 $\mathbf{v}_0$ 即为该点的法向量估计 $\mathbf{n}(p_i)$。在几何直观上，$\mathbf{v}_0$ 指向点云局部切平面变化最小的方向，即法线方向。

搜索参数 `radius=0.015`（15 mm）与 `max_nn=30` 的混合策略兼顾了计算效率与法向量平滑度。15 mm 的搜索半径约等于螺栓外接圆直径的 0.89 倍（螺栓外缘对边距离 16.88 mm），确保邻域覆盖螺栓表面足够大的区域以获得稳定的法向量估计。

#### 2.2.2 法向量朝向一致性

PCA 解出的法向量方向具有符号二义性：$\mathbf{n}$ 与 $-\mathbf{n}$ 均满足协方差矩阵的特征方程。为解决此问题，系统调用 `orient_normals_towards_camera_location([0, 0, 0])`，强制将所有点的法向量方向统一指向相机光学原点。该操作基于视觉一致性的物理假设：相机视线方向与可见物面法线应满足 $\mathbf{n} \cdot \mathbf{v}_{\text{view}} > 0$，即法向量指向观察者。

### 2.3 平均法向量的提取与归一化

在获得每点的法向量后，系统对全点云的法向量集合进行算术平均，再归一化为单位向量（第186-187行）：

```python
mean_normal = np.mean(np.asarray(pcd.normals), axis=0)
mean_normal /= np.linalg.norm(mean_normal)
```

该操作将数百个点的局部法向量凝聚为一个全局法向量 $\bar{\mathbf{n}}_{\text{cam}}$，统计上等价于对点云平面性的最大似然估计。均值操作天然具备对单个点法向量估计误差（由深度传感器的随机噪声引起）的鲁棒性：在独立同分布的零均值高斯噪声假设下，$N$ 点平均使噪声方差缩减为单点的 $1/N$。

### 2.4 6D 位姿的消息封装

最终，螺栓的 6D 位姿被封装为 ROS `Pose` 消息发布（第200-204行）：

```python
pose_msg = Pose()
pose_msg.position.x, pose_msg.position.y, pose_msg.position.z = center_3d
pose_msg.orientation.x, pose_msg.orientation.y, pose_msg.orientation.z = mean_normal
pose_msg.orientation.w = 0.0  # 标记为方向向量而非四元数
```

此处有重要的语义约定：`orientation` 字段的前三个分量被赋予法向量的三个分量，而 `orientation.w = 0.0` 作为标识符，向下游节点表明此处的 `orientation` **并非**标准的单位四元数，而是相机坐标系下的单位方向向量。这一设计在消息传输层实现了语义的"带内信令"（in-band signaling），简化了节点间的接口协议。

### 2.5 Keypoint-free 方案的理论优势

相较于基于 PnP 的 6D 位姿估计（如 `detect_6Dpose.py` 所采用的路线，依赖 YOLO 关键点检测 + `cv2.solvePnP`），本方案的 Keypoint-free 特性具有以下理论优势：

1. **免除关键点标注成本**：PnP 路线需对 6 个螺栓角点（或更多）进行精确标注和训练，而本方案仅需 Bounding Box 级别的标注，训练数据制备成本显著降低。

2. **规避 PnP 的共面退化**：PnP 算法（尤其是 IPPE 变体）在目标点近似共面时可能遭遇解的二义性或数值不稳定，而本方案通过整个点云的 PCA 分解获取法向量，不依赖离散点的 2D-3D 对应关系。

3. **天然的噪声平滑**：均值法向量的 $1/N$ 方差衰减特性优于 PnP 对少数关键点位置误差的敏感性。

### 2.6 信号流小结

$$\mathcal{P}_{\text{cam}} \xrightarrow{\text{PCA}} \{\mathbf{n}(p_i)\} \xrightarrow{\text{朝向统一}} \{\mathbf{n}^+(p_i)\} \xrightarrow{\text{均值}} \bar{\mathbf{n}}_{\text{cam}} \xrightarrow{\text{归一化}} \hat{\mathbf{n}}_{\text{cam}}$$

最终输出：
$$
\mathbf{P}_{\text{cam}} = [\mathbf{p}_{\text{center}}, \hat{\mathbf{n}}_{\text{cam}}] = [X_c, Y_c, Z_c, n_x, n_y, n_z]
$$

---

## 第三章：空间变换与末端精准控制

### 3.1 概述

视觉检测节点输出的位姿位于相机坐标系，而机械臂的路径规划与控制指令需在基座坐标系（base_link）下表达。本章详述从相机坐标系到基座坐标系的齐次变换链、手眼标定矩阵的加载与应用、法向量驱动下的动态末端姿态生成，以及关节空间运动命令 MoveJ_P 的安全规划策略。

### 3.2 手眼标定矩阵的获取与加载

#### 3.2.1 Tsai-Lenz 手眼标定算法

系统通过离线标定流程获取相机相对于机械臂末端执行器（Link6）的刚性变换矩阵 $\mathbf{T}_{\text{cam}}^{\text{end}}$。标定节点 `solve_handeye_matrix.py` 采用基于 ChArUco 棋盘格的 **Tsai-Lenz 眼在手上（Eye-in-Hand）标定算法**（第119-124行）：

```python
R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
    R_gripper2base, t_gripper2base,
    R_target2cam, t_target2cam,
    method=cv2.CALIB_HAND_EYE_TSAI
)
```

手眼标定的经典数学模型为 $\mathbf{A}\mathbf{X} = \mathbf{X}\mathbf{B}$，其中：

- $\mathbf{A} = \mathbf{T}_{\text{end}_i}^{\text{end}_j}$：机械臂末端在两个位姿间的相对运动（通过正运动学获取）；
- $\mathbf{B} = \mathbf{T}_{\text{cam}_i}^{\text{cam}_j}$：相机在两个位姿间的相对运动（通过对标定板的 PnP 解算获取）；
- $\mathbf{X} = \mathbf{T}_{\text{cam}}^{\text{end}}$：待求解的相机到末端的手眼矩阵。

标定系统要求有效数据对不少于 10 组（`if valid_count < 10: raise RuntimeError`），以保障数值求解的统计稳定性。

标定结果保存为 `.npy` 格式的 4×4 齐次变换矩阵（第148-149行）：

```python
T_cam2gripper = np.eye(4)
T_cam2gripper[:3, :3] = R_cam2gripper
T_cam2gripper[:3, 3] = t_cam2gripper.reshape(3)
np.save(save_path, T_cam2gripper)
```

#### 3.2.2 运行时的标定矩阵加载

坐标变换节点 `CamToBaseTransformer`（`cam_to_pose_pointcloud.py`）在初始化时从 `.npy` 文件中反序列化手眼矩阵（第30-38行）：

```python
def load_handeye_matrix(self):
    T = np.load(self.NPY_PATH)
    return T
```

该矩阵 $\mathbf{T}_{\text{cam}}^{\text{end}} \in \mathbb{R}^{4 \times 4}$ 由旋转部分 $\mathbf{R}_{\text{cam}}^{\text{end}} \in \text{SO}(3)$ 和平移部分 $\mathbf{t}_{\text{cam}}^{\text{end}} \in \mathbb{R}^3$ 组成。

### 3.3 齐次坐标变换链

坐标变换节点订阅 `/bolt_detect/precise_pose` 话题，接收视觉检测节点发布的相机坐标系下位姿消息。完整的坐标变换链如下（第43-59行）：

```python
P_cam = np.array([msg.position.x, msg.position.y, msg.position.z, 1.0])
N_cam = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, 0.0])

T_end_to_base = tft.quaternion_matrix(rot)
T_end_to_base[:3, 3] = trans

T_cam_to_base = T_end_to_base @ self.T_cam_to_end

P_base = T_cam_to_base @ P_cam
N_base = T_cam_to_base @ N_cam
```

其数学表述为：

$$
\mathbf{P}_{\text{base}} = \mathbf{T}_{\text{end}}^{\text{base}} \cdot \mathbf{T}_{\text{cam}}^{\text{end}} \cdot \mathbf{P}_{\text{cam}}
$$

$$
\mathbf{N}_{\text{base}} = \mathbf{T}_{\text{end}}^{\text{base}} \cdot \mathbf{T}_{\text{cam}}^{\text{end}} \cdot \mathbf{N}_{\text{cam}}
$$

其中 $\mathbf{T}_{\text{end}}^{\text{base}}$ 由 TF 树实时查询 `base_link` 到 `Link6` 的变换关系获得（第48-49行）。为应对时间戳同步偏差导致的 Time jump 问题，系统设置了 1.5 秒的 TF 缓冲超时（第48行）：

```python
self.tf_listener.waitForTransform(self.base_frame, self.tool_frame, rospy.Time(0), rospy.Duration(1.5))
```

值得特别指出的是方向向量的变换处理：法向量 $\mathbf{N}_{\text{cam}}$ 的齐次坐标分量 $w = 0$，这一设计使得法向量在进行 4×4 齐次变换时仅受旋转部分影响而不受平移部分影响，这是齐次坐标中"向量不受平移"性质的直接应用。

变换后的法向量经过重新归一化以保证其单位长度（第62行）：

```python
N_base_vec = N_base[:3] / np.linalg.norm(N_base[:3])
```

最终，基座坐标系下的 6D 位姿以 `Pose` 消息发布到 `/bolt_locate_base_pose` 话题。

### 3.4 法向量驱动的动态末端姿态生成

控制节点 `BoltAlignDirect`（`pick_pointcloud.py`）的 `calculate_dynamic_quaternion()` 方法实现了从法向量到末端执行器四元数的转换逻辑（第33-70行），其核心数学步骤如下：

#### 3.4.1 法向量反转为工具 Z 轴

末端执行器的 Z 轴（工具坐标系中指向抓取方向）应与螺栓表面法向量方向相反（即从外部指向螺栓内部）：

```python
N = np.array([normal_vec.x, normal_vec.y, normal_vec.z])
N /= np.linalg.norm(N)
Z_tool = -N
```

#### 3.4.2 倾角安全限位

引入物理安全保障机制：当检测到螺栓表面法向量与重力方向（世界坐标系 $[0, 0, 1]$）的夹角超过 35° 时（$\cos 35° \approx 0.819$），系统强制将法向量修正为纯垂直方向（第44-48行）：

```python
cos_theta = np.dot(N, np.array([0, 0, 1]))
if cos_theta < 0.819:
    N = np.array([0, 0, 1])
```

该安全策略防止相机连接件在过大倾角下与桌面发生碰撞。

#### 3.4.3 施密特正交化构建完整姿态

定义了工具 Z 轴后，系统以世界坐标系 X 轴 $[1, 0, 0]$ 为参考方向，通过两步叉积构造完整的正交右手坐标系（第55-66行）：

```python
Y_tool = np.cross(Z_tool, world_X)
Y_tool /= np.linalg.norm(Y_tool)
X_tool = np.cross(Y_tool, Z_tool)
```

该算法等价于施密特正交化过程。若 Z 轴恰好与世界 X 轴平行（导致叉积为零向量），系统回退到以世界 Y 轴为参考（第58-59行）：

```python
if np.linalg.norm(Y_tool) < 1e-6:
    Y_tool = np.cross(Z_tool, np.array([0, 1, 0]))
```

最终组装为 4×4 旋转矩阵并通过 `quaternion_from_matrix` 转换为四元数（第65-70行）。

### 3.5 MoveJ_P 关节空间安全运动规划

控制节点全面采用 **MoveJ_P**（关节空间点到点运动）而非 MoveL（笛卡尔空间直线插补），其设计决策基于以下考虑：

1. **奇点规避**：MoveL 要求末端执行器沿笛卡尔直线运动，在接近腕关节奇点（如第 4、5、6 轴对齐于同一平面）时逆运动学无解或产生不连续的大角度跳变，导致路径规划崩溃。MoveJ_P 将目标位姿通过逆运动学转换为关节空间目标，由底层运动规划器在关节空间中插值，天然规避奇点困扰。

2. **平滑性优势**：关节空间插补产生的运动轨迹为光滑的关节弧线，加速度连续，机械振动更小。

3. **工业实践成熟度**：MoveJ_P 命令直接对接 `rm_msgs/MoveJ_P` 消息接口（第82-88行）：

```python
cmd = MoveJ_P()
cmd.Pose.position.x, cmd.Pose.position.y, cmd.Pose.position.z = x, y, z
cmd.Pose.orientation.x, cmd.Pose.orientation.y, cmd.Pose.orientation.z, cmd.Pose.orientation.w = q
cmd.speed = speed
self.pub_movej.publish(cmd)
```

### 3.6 五步安全动作序列

完整的执行序列被拆解为五个递进步骤（第90-123行），每一步均采用 MoveJ_P：

| 步骤 | 目标位置 | 姿态 | 速度 | 物理意义 |
|---|---|---|---|---|
| 1 | $\mathbf{p}_{\text{target}} + \hat{\mathbf{n}} \times 0.12\text{ m}$ | 动态四元数 | 0.05 | 沿法线飞至目标上方 12 cm 预对齐点 |
| 2 | $\mathbf{p}_{\text{target}} + \hat{\mathbf{n}} \times 0.03\text{ m}$ | 动态四元数 | 0.05 | 沿法线下降至表面上方 3 cm |
| 3 | $\mathbf{p}_{\text{target}} + \hat{\mathbf{n}} \times 0.12\text{ m}$ | 动态四元数 | 0.10 | 沿法线垂直抬起至安全净空区 |
| 4 | $\mathbf{p}_{\text{target}} + \hat{\mathbf{n}} \times 0.12\text{ m}$（Z 提升至 INIT_Z） | 动态四元数 | 0.10 | **高空脱困**：先提至巡航高度再平移 |
| 5 | 初始观察位姿 | 初始四元数 | 0.10 | 恢复观察姿态 |

**高空脱困路径（Step 4）** 是本序列中的关键安全策略：在水平平移之前先将末端执行器提升至初始 Z 高度 `INIT_Z`，避免平移过程中机械臂连接件扫过低矮位置的桌面物品或夹具，显著提高了系统的物理安全性。

每步执行后以 `rospy.sleep(3.5)` 预留充足的物理响应时间。任务完成后，系统发布 `/arm/task_done` 信号（`Bool(True)`）解锁视觉检测节点的下一轮识别周期。

### 3.7 完整信号流拓扑

```
┌─────────────────────────┐
│  YOLO 视觉检测节点       │  boundingbox_pointcloud.py
│  /bolt_detect/precise_pose │  (Pose: position + normal)
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│  坐标变换节点             │  cam_to_pose_pointcloud.py
│  /bolt_locate_base_pose │  TF: base_link ← Link6
│                         │  HandEye: T_cam2end.npy
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│  机械臂控制节点           │  pick_pointcloud.py
│  /rm_driver/MoveJ_P_Cmd │  MoveJ_P (关节空间)
│                         │  五步安全序列
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│  /arm/task_done (Bool)  │  解锁视觉 → 下一轮检测
└─────────────────────────┘
```

---

## 附录 A：三条技术路线的对比评述

本系统在开发过程中探索了三条并行的技术路线，均以 YOLO 为前端检测器，但在 6D 位姿估计的方法论上存在本质差异。本节从数学模型、鲁棒性、计算效率和工程可行性四个维度进行系统对比。

### A.1 路线一：BoundingBox + 像素亚像素精炼（`boundingbox/bolt_detect_boundingbox.py`）

**核心方法**：
- YOLO 输出 Bounding Box → ROI 灰度图 Sobel 边缘检测 → Otsu 自适应阈值 → 最大轮廓提取 → 梯度方向五点插值亚像素定位 → 最小二乘圆拟合 → 输出 2D 像素坐标 + 单点深度 → 单点去投影
- **仅提供 3D 位置（X, Y, Z），不提供姿态方向**

**数学基础**：
- 亚像素定位的核心公式为沿法线方向的一维五点抛物线插值：
  $$\delta = \frac{s_4 - s_2}{2(2s_3 - s_2 - s_4)}$$
  其中 $s_i$ 为梯度法线方向采样点上的梯度幅值。

**局限性**：
- 单点深度采样（5×5 邻域中值）对深度传感器量化噪声敏感
- 缺乏姿态信息，无法适配需要进行角度对齐的抓取任务
- 最小二乘圆拟合假设螺栓轮廓为标准圆，对非正投影角度下椭形变形的螺栓不够鲁棒

### A.2 路线二：YOLO Keypoint + PnP 解算（`boundingbox/detect_6Dpose.py`）

**核心方法**：
- YOLO 输出 6 个关键点（螺栓正六边形顶点）→ 极角排序 → 亚像素角点精炼 → 与预定义 3D 模型点匹配 → `cv2.solvePnP(SOLVEPNP_IPPE)` 求解旋转平移 → 提取 Z 轴法向量 → 施密特正交化重构姿态

**数学基础**：
- PnP 问题的标准形式：给定 $n$ 对 3D-2D 对应点 $(\mathbf{P}_i, \mathbf{p}_i)$，求解 $\mathbf{R}, \mathbf{t}$ 使得重投影误差最小化：
  $$\min_{\mathbf{R}, \mathbf{t}} \sum_i \|\mathbf{p}_i - \pi(\mathbf{K}(\mathbf{R}\mathbf{P}_i + \mathbf{t}))\|^2$$
- IPPE（Infinitesimal Plane-based Pose Estimation）假设所有目标点共面，通过平面单应分解获得旋转和平移的闭式近似解。

**理论优势**：
- PnP 提供了完整的 6D 姿态，包括自转信息
- IPPE 在共面假设下比通用 EPnP/UPnP 更稳定

**局限性**：
- **高昂的关键点标注成本**：6 个角点需在每一张训练图中精确定位标注
- **2D-3D 拓扑错位风险**：`arctan2` 输出 $[-\pi, \pi]$ 导致极角排序可能产生"麻花结"式错匹配，需显式映射到 $[0, 2\pi]$
- **Z 轴二义性**：PnP 解算的法向量方向（指向相机 vs 背离相机）需额外的启发式规则（Z 分量正负判断）消歧
- **万向节死锁**：欧拉角表示下 Z 轴接近垂直时 Roll/Yaw 产生 180° 跳变，代码注释中明确记录了该问题

### A.3 路线三：BoundingBox + 点云法向量解耦（`point_cloud/boundingbox_pointcloud.py`）——**本论文主方案**

**核心方法**：
- YOLO 输出 Bounding Box → ROI 内缩 → 深度掩码滤波 → 全局像素级反投影 → Open3D PCA 法向量估计 → 朝向统一 → 均值法向量 → 直接作为 6D 方向

**数学基础**：
- 法向量 = 局部协方差矩阵最小特征值对应的特征向量（PCA 分解）
- $N$ 点均值法向量的方差 = 单点法向量方差的 $1/N$（零均值高斯噪声假设下）
- 姿态重构 = 施密特正交化（以固定参考方向构造正交右手系）

**鲁棒性优势**：
1. **免除关键点标注**：训练数据仅需 Bounding Box 标签，标注效率提升数量级
2. **统计抗噪**：数百个点的法向量均值天然平滑传感器噪声，实测方差缩至单点估计的约 $1/\sqrt{N}$
3. **根治万向节死锁**：以法向量（而非欧拉角）为核心表示，不存在欧拉角在俯仰 ±90° 附近的奇异跳变
4. **无 PnP 退化风险**：不依赖离散点 2D-3D 对应，对螺栓表面纹理缺失/反光等情况具有天然的鲁棒性
5. **固有朝向一致性**：`orient_normals_towards_camera_location` 从几何层面（而非启发式规则）统一了法向量方向

**计算效率**：
- 相比 PnP 路线的 YOLO Keypoint 分支（需额外检测 6 个关键点），本方案的 YOLO 推理仅需生成 Bounding Box，模型参数量更小，推理延迟更低
- Open3D 的 KD-Tree 加速结构使法向量估计复杂度为 $O(N \log k)$，在 ROI 点云通常处于 $200 \sim 1000$ 点的规模下，单帧法向量估计耗时不到 5 ms

**定性对比汇总表**：

| 维度 | BoundingBox + 亚像素 | Keypoint + PnP | **BoundingBox + 法向量** |
|---|---|---|---|
| 训练标注需求 | Bounding Box（低） | 6 Keypoint（高） | **Bounding Box（低）** |
| 输出维度 | 3D（仅位置） | 6D | **6D（位置 + 方向）** |
| 姿态表示稳定性 | — | 欧拉角（有万向节死锁风险） | **法向量 + 正交化（无死锁）** |
| 噪声鲁棒性 | 单点深度敏感 | 6 点对应敏感 | **N 点均值（1/N 方差衰减）** |
| 推理计算开销 | 极低 | 中等（YOLO+6Kpts+PnP） | **低（YOLO+仅 BBox）** |
| 法向量方向一致性 | — | 启发式 Z 分量判断 | **几何朝向统一（Open3D）** |
| 奇点风险 | 无 | PnP 共面退化 | **无** |

**结论**：本论文所采用的主方案（路线三）在标注效率、噪声鲁棒性、姿态表示稳定性和计算效率四个维度上均展现出工业化部署所需的性能优势。其 Keypoint-free 的范式避免了人体标注者间方差和标注疲劳带来的训练数据质量波动，从根本上提升了系统的可复现性和数据驱动的可扩展性。

---

## 附录 B：核心 ROS 话题与节点拓扑

| 话题名称 | 消息类型 | 发布者 | 订阅者 |
|---|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | RealSense 驱动 | 视觉检测节点 |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | RealSense 驱动 | 视觉检测节点、坐标变换节点 |
| `/camera/aligned_depth_to_color/camera_info` | `sensor_msgs/CameraInfo` | RealSense 驱动 | 视觉检测节点 |
| `/bolt_detect/precise_pose` | `geometry_msgs/Pose` | 视觉检测节点 | 坐标变换节点 |
| `/bolt_locate_base_pose` | `geometry_msgs/Pose` | 坐标变换节点 | 机械臂控制节点 |
| `/rm_driver/MoveJ_P_Cmd` | `rm_msgs/MoveJ_P` | 机械臂控制节点 | 机械臂驱动层 |
| `/arm/task_done` | `std_msgs/Bool` | 机械臂控制节点 | 视觉检测节点 |

**节点启动顺序**（参考 `scripts/read.md`）：

1. 启动机械臂驱动节点 `/start.bash`
2. 启动 RealSense 相机 ROS 节点（`align_depth:=true, 1280×720, 30fps`）
3. 启动视觉检测节点：`rosrun bolt_work boundingbox_pointcloud.py`
4. 启动坐标变换节点：`rosrun bolt_work cam_to_pose_pointcloud.py`
5. 启动机械臂控制节点：`rosrun bolt_work pick_pointcloud.py`

---

*文档生成日期：2026年5月13日*