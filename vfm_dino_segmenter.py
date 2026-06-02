"""
vfm_dino_segmenter.py — VFM-YOLO-Segmenter: DINOv2 Backbone + Adapter + YOLO11 Neck/Head
========================================================================================

Architecture Overview
---------------------
  Input (672×672×3)
    │
    ▼
  DINOv2-ViT-S/14 (Frozen, no_grad)
    │  [B, N+1, 384]  token sequence
    ▼
  DINOAdapter (Trainable, GN-based)
    │  ┌─ P3 branch: upsample → 128ch, stride 8  (84×84)
    │  ├─ P4 branch: refine   → 256ch, stride 16 (42×42)
    │  └─ P5 branch: downsample → 512ch, stride 32 (21×21)
    ▼
  PAN-FPN Neck (Trainable, GN-based)
    │  YOLO11 PAN-FPN: top-down + bottom-up fusion
    ▼
  Segment Head (Trainable, GN-based)
    │  Box + Class + Mask Coeff prediction
    ▼
  (feats_list, mask_coeffs, protos)  →  v8SegmentationLoss + CustomBboxLoss(WIoU v3)

Design Constraints
------------------
  ✓ BatchNorm 绝对禁止 — 全部使用 GroupNorm (BS=2~4 友好)
  ✓ 不修改 ultralytics 源码 — 所有模块独立实现
  ✓ DINOv2 完全冻结 — 只训练 Adapter + Neck + Head
  ✓ FP16 混合精度 + 梯度累加
  ✓ 兼容 CustomBboxLoss(use_wiou_v3=True)
  ✓ 输入 672×672 (LCM of 14 and 32, 完美对齐 ViT patch 和 YOLO stride)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# ============================================================================
# Section 1: 轻量化 GN 基础模块 (GroupNorm-based building blocks)
# ============================================================================
# 设计原则：
#   - 所有归一化层强制使用 GroupNorm（BS=2~4 下 BN 统计量崩塌）
#   - gn_groups 默认 8，可自适应缩小确保整除
#   - 接口与 ultralytics 模块兼容，但内部实现完全独立
# ============================================================================


def _get_gn_groups(channels: int, max_groups: int = 8) -> int:
    """返回合理的 GroupNorm 组数，确保 channels % groups == 0。

    Args:
        channels: 通道数
        max_groups: 最大组数

    Returns:
        合适的 groups 数（≥1 且整除 channels）
    """
    if channels < max_groups:
        return channels  # 通道数极小时，退化为 LayerNorm-like
    for g in range(max_groups, 0, -1):
        if channels % g == 0:
            return g
    return 1  # fallback


class ConvGN(nn.Module):
    """标准卷积 + GroupNorm + SiLU 激活。

    对标 ultralytics 的 Conv 模块（Conv2d + BatchNorm2d + SiLU），
    但将 BatchNorm 替换为 GroupNorm，在极小 Batch Size 下保持稳定。
    """

    default_act = nn.SiLU()

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1,
                 p: Optional[int] = None, g: int = 1, d: int = 1,
                 act: bool = True, gn_groups: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s,
                              autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.gn = nn.GroupNorm(_get_gn_groups(c2, gn_groups), c2)
        self.act = self.default_act if act is True else (
            act if isinstance(act, nn.Module) else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """融合推理：跳过 GN，直接卷积 + 激活。"""
        return self.act(self.conv(x))


class DWConvGN(ConvGN):
    """深度可分离卷积 + GroupNorm + SiLU。

    对标 ultralytics 的 DWConv（深度卷积，BN）。
    """

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1,
                 d: int = 1, act: bool = True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class BottleneckGN(nn.Module):
    """标准残差瓶颈块 + GroupNorm。

    对标 ultralytics 的 Bottleneck（两个 Conv + BN），替换为 GN。
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True,
                 g: int = 1, k: Tuple[int, int] = (3, 3), e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)  # 隐藏层通道数
        self.cv1 = ConvGN(c1, c_, k[0], 1)
        self.cv2 = ConvGN(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3kGN(nn.Module):
    """C3k 模块 + GroupNorm：CSP bottleneck with 3 convolutions。

    对标 ultralytics 的 C3k(C3)，kernel size 可配置，全部 Conv 替换为 GN。
    """

    def __init__(self, c1: int, c2: int, n: int = 1,
                 shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvGN(c1, c_, 1, 1)
        self.cv2 = ConvGN(c1, c_, 1, 1)
        self.cv3 = ConvGN(2 * c_, c2, 1)
        self.m = nn.Sequential(*(
            BottleneckGN(c_, c_, shortcut, g, k=(k, k), e=1.0)
            for _ in range(n)
        ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k2GN(nn.Module):
    """C3k2 模块 + GroupNorm：Faster CSP Bottleneck with 2 convolutions。

    对标 ultralytics 的 C3k2(C2f)，是 YOLO11 Neck 的核心模块。
    参数 c3k=True 时使用 C3kGN，否则使用标准 BottleneckGN。

    Args:
        c1: 输入通道数
        c2: 输出通道数
        n: 内部 bottleneck 数量（会被 depth_multiple 缩放后传入）
        c3k: 是否使用 C3k 子模块（P5 大尺度用 True）
        e: 扩展比率
        shortcut: 残差连接
    """

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False,
                 e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__()
        self.c = int(c2 * e)  # 隐藏层通道 = c2 * e
        # cv1: 1×1 降维到 2 * hidden_channels（后续 split 为两条路径）
        self.cv1 = ConvGN(c1, 2 * self.c, 1, 1)
        # cv2: 将 (2 + n) * hidden_channels 融合回 c2
        self.cv2 = ConvGN((2 + n) * self.c, c2, 1)
        # m: n 个 bottleneck 串联
        self.m = nn.ModuleList(
            C3kGN(self.c, self.c, 2, shortcut, g, e=1.0, k=3)
            if c3k else
            BottleneckGN(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """CSP 前向：split → bottlenecks → concat → fuse"""
        y = list(self.cv1(x).chunk(2, 1))   # split into two halves
        y.extend(m(y[-1]) for m in self.m)  # chain bottlenecks on one half
        return self.cv2(torch.cat(y, 1))     # fuse all


# ============================================================================
# Section 2: ProtoGN — Mask 原型生成模块
# ============================================================================


class ProtoGN(nn.Module):
    """Mask Proto 模块 + GroupNorm。

    对标 ultralytics 的 Proto：3 层 Conv + 上采样 → mask prototypes。
    原版 Proto 使用 BatchNorm，这里全部替换为 GroupNorm。
    """

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        super().__init__()
        self.cv1 = ConvGN(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)
        self.cv2 = ConvGN(c_, c_, k=3)
        self.cv3 = ConvGN(c_, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


# ============================================================================
# Section 3: SegmentHeadGN — YOLO11 分割头 (GN 版)
# ============================================================================


class SegmentHeadGN(nn.Module):
    """YOLO11 Segment 检测头 + GroupNorm（完整替换 BN）。

    完全对标 ultralytics 的 Segment(Detect) 头的功能接口，包括：
      - cv2: bbox 回归分支（4 × reg_max 输出）
      - cv3: 分类分支（nc 输出）
      - cv4: mask 系数分支（nm 输出）
      - proto: mask prototype 生成
      - dfl: Distribution Focal Loss 积分层

    训练返回 (feats_list, mask_coeffs, protos)
    推理返回 (boxes, (boxes, mask_coeffs, protos))
    """

    dynamic = False
    export = False
    end2end = False
    max_det = 300
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc: int = 4, nm: int = 32, npr: int = 256,
                 ch: Tuple[int, ...] = (128, 256, 512)):
        super().__init__()
        self.nc = nc                          # 类别数（螺栓 4 类）
        self.nl = len(ch)                     # 检测层数（3 层：P3/P4/P5）
        self.reg_max = 16                     # DFL 通道
        self.no = nc + self.reg_max * 4       # 每 anchor 输出数 = 4 + 4*16 = 68
        self.stride = torch.zeros(self.nl)
        self.nm = nm                          # mask 系数维度
        self.npr = npr                        # proto 中间通道

        # --- bbox 回归分支（P3/P4/P5 各一条） ---
        c2 = max((16, ch[0] // 4, self.reg_max * 4))  # cv2 中间通道
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                ConvGN(x, c2, 3),
                ConvGN(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1)
            ) for x in ch
        )

        # --- 分类分支 ---
        c3 = max(ch[0], min(self.nc, 100))  # cv3 中间通道
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConvGN(x, x, 3), ConvGN(x, c3, 1)),
                nn.Sequential(DWConvGN(c3, c3, 3), ConvGN(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            ) for x in ch
        )

        # --- DFL 积分 ---
        try:
            from ultralytics.nn.modules.block import DFL
            self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        except ImportError:
            self.dfl = nn.Identity()

        # --- Mask 分支 ---
        self.proto = ProtoGN(ch[0], self.npr, self.nm)
        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(
            nn.Sequential(
                ConvGN(x, c4, 3),
                ConvGN(c4, c4, 3),
                nn.Conv2d(c4, self.nm, 1)
            ) for x in ch
        )

    def forward(self, x: List[torch.Tensor]):
        """前向传播。

        Args:
            x: [P3, P4, P5] 特征图列表，shape 分别为
               [B, 128, H/8, W/8], [B, 256, H/16, W/16], [B, 512, H/32, W/32]

        Returns (training):
            (feats_list, mask_coeffs, protos)
              - feats_list: [P3, P4, P5] 的检测输出 [B, no, Hi, Wi]
              - mask_coeffs: [B, nm, sum(Hi*Wi)]
              - protos: [B, nm, H_proto, W_proto]

        Returns (inference):
            (boxes, (boxes, mask_coeffs, protos))
        """
        p = self.proto(x[0])  # mask prototypes from P3 features
        bs = p.shape[0]

        # mask coefficients from all scales
        mc = torch.cat(
            [self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2
        )

        # detection forward (bbox + class)
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)

        if self.training:
            return x, mc, p
        # inference path
        return (torch.cat([self._inference(x), mc], 1),
                (x, mc, p))

    def _inference(self, x: List[torch.Tensor]) -> torch.Tensor:
        """解码预测框（复用 YOLO 的标准 decode 逻辑）。"""
        from ultralytics.utils.tal import dist2bbox, make_anchors

        shape = x[0].shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)

        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                a.transpose(0, 1) for a in make_anchors(x, self.stride, 0.5)
            )
            self.shape = shape

        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = dist2bbox(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides
        return torch.cat((dbox, cls.sigmoid()), 1)

    def bias_init(self):
        """初始化检测头偏置（需要先计算 stride）。"""
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)


# ============================================================================
# Section 4: PAN-FPN Neck (GN 版)
# ============================================================================


class PANFPN_GN(nn.Module):
    """YOLO11 PAN-FPN 颈部网络 + GroupNorm。

    完全对标 yolo11-seg.yaml 中 head 部分的 neck 架构（层 11-22）：
      Top-down FPN:   P5 → upsample → fuse P4 → upsample → fuse P3
      Bottom-up PAN:  P3_out → downsample → fuse P4_neck → downsample → fuse P5

    所有 Conv 和 C3k2 均使用 GN 版本，彻底消除 BatchNorm。

    Args:
        p3_ch: P3 输入通道（来自 Adapter P3 输出）
        p4_ch: P4 输入通道
        p5_ch: P5 输入通道
        depth: depth_multiple（s 模型 = 0.5，n=2 → round(2*0.5)=1）
    """

    def __init__(self, p3_ch: int = 128, p4_ch: int = 256, p5_ch: int = 512,
                 depth: float = 0.5):
        super().__init__()
        # depth 缩放后的重复次数
        n = max(round(2 * depth), 1)  # 原 neck 中 C3k2 的 n=2 → 缩放后 n=1

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # ---- Top-down path (FPN) ----
        # P5(512ch) → upsample → concat(P4, 256ch) → C3k2(768→256)
        self.p4_concat = Concat(1)
        self.p4_c3k2 = C3k2GN(p5_ch + p4_ch, p4_ch, n=n, c3k=False, e=0.5)

        # P4_neck(256ch) → upsample → concat(P3, 128ch) → C3k2(384→128)  ← P3 out
        self.p3_concat = Concat(1)
        self.p3_c3k2 = C3k2GN(p4_ch + p3_ch, p3_ch, n=n, c3k=False, e=0.5)

        # ---- Bottom-up path (PAN) ----
        # P3_out(128ch) → downsample(stride2) → concat(P4_neck, 256ch) → C3k2(384→256) ← P4 out
        self.p3_down = ConvGN(p3_ch, p3_ch, k=3, s=2)
        self.p4_out_concat = Concat(1)
        self.p4_out_c3k2 = C3k2GN(p3_ch + p4_ch, p4_ch, n=n, c3k=False, e=0.5)

        # P4_out(256ch) → downsample(stride2) → concat(P5, 512ch) → C3k2(768→512) ← P5 out
        self.p4_down = ConvGN(p4_ch, p4_ch, k=3, s=2)
        self.p5_out_concat = Concat(1)
        self.p5_out_c3k2 = C3k2GN(p4_ch + p5_ch, p5_ch, n=n, c3k=True, e=0.5)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: [p3, p4, p5] 来自 Adapter 的多尺度特征
              p3: [B, 128, H/8, W/8]
              p4: [B, 256, H/16, W/16]
              p5: [B, 512, H/32, W/32]

        Returns:
            [p3_out, p4_out, p5_out] 增强后的多尺度特征
              p3_out: [B, 128, H/8, W/8]
              p4_out: [B, 256, H/16, W/16]
              p5_out: [B, 512, H/32, W/32]
        """
        p3, p4, p5 = features

        # ---- Top-down ----
        # P5 upsample → fuse with P4
        p4_up = self.upsample(p5)
        p4_fused = self.p4_concat([p4_up, p4])
        p4_neck = self.p4_c3k2(p4_fused)

        # P4_neck upsample → fuse with P3
        p3_up = self.upsample(p4_neck)
        p3_fused = self.p3_concat([p3_up, p3])
        p3_out = self.p3_c3k2(p3_fused)

        # ---- Bottom-up ----
        # P3_out downsample → fuse with P4_neck
        p3_down = self.p3_down(p3_out)
        p4_out_fused = self.p4_out_concat([p3_down, p4_neck])
        p4_out = self.p4_out_c3k2(p4_out_fused)

        # P4_out downsample → fuse with P5
        p4_down = self.p4_down(p4_out)
        p5_out_fused = self.p5_out_concat([p4_down, p5])
        p5_out = self.p5_out_c3k2(p5_out_fused)

        return [p3_out, p4_out, p5_out]


class Concat(nn.Module):
    """沿指定维度拼接张量列表（对标 ultralytics 的 Concat）。"""

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat(x, self.d)


# ============================================================================
# Section 5: DINOAdapter — DINO Token → 多尺度特征图
# ============================================================================
# 这是整个架构的关键模块：将 ViT 的 1D token 序列转换为 YOLO Neck 需要的
# 3 个尺度的 2D 空间特征图。
#
# 空间维度计算（以 672×672 输入为例）：
#   DINO 输出: 48×48 patches (672/14=48), 每个 patch 一个 384-dim token
#   去掉 CLS token 后: [B, 2304, 384] → reshape → [B, 384, 48, 48]
#
# 目标尺度（stride 8/16/32）:
#   P3: 84×84 (672/8),  128ch
#   P4: 42×42 (672/16), 256ch
#   P5: 21×21 (672/32), 512ch
# ============================================================================


class DINOAdapter(nn.Module):
    """轻量化特征适配器：将 DINOv2 的单一尺度 token 序列适配为多尺度空间特征。

    架构设计：
      1. Token → Spatial: 移除 CLS token，reshape 为 2D 特征图
      2. Shared Refinement: 两层 ConvGN 共享特征提炼
      3. Multi-scale Heads: 并行的 P3/P4/P5 分支，通过不同 stride 和
         interpolation 实现精确的空间对齐

    全部使用 GroupNorm，BatchNorm-Free。

    Args:
        dino_embed_dim: DINOv2 的 token 维度（ViT-S/14 = 384）
        p3_ch: P3 输出通道数（YOLO11s 为 128）
        p4_ch: P4 输出通道数（YOLO11s 为 256）
        p5_ch: P5 输出通道数（YOLO11s 为 512）
        hidden_dim: 共享特征提炼的中间通道数
        gn_groups: GroupNorm 组数
    """

    def __init__(
        self,
        dino_embed_dim: int = 384,
        p3_ch: int = 128,
        p4_ch: int = 256,
        p5_ch: int = 512,
        hidden_dim: int = 384,
        gn_groups: int = 8,
    ):
        super().__init__()
        # ---- 共享特征提炼 ----
        self.shared_conv1 = ConvGN(dino_embed_dim, hidden_dim, k=3, s=1, p=1,
                                   gn_groups=gn_groups)
        self.shared_conv2 = ConvGN(hidden_dim, hidden_dim, k=3, s=1, p=1,
                                   gn_groups=gn_groups)

        # ---- P5 分支 (stride 32) ----
        # 48→24 (stride 2 conv), 24→21 (interpolate)
        self.p5_conv1 = ConvGN(hidden_dim, p5_ch, k=3, s=2, p=1,
                               gn_groups=gn_groups)
        self.p5_conv2 = ConvGN(p5_ch, p5_ch, k=3, s=1, p=1,
                               gn_groups=gn_groups)

        # ---- P4 分支 (stride 16) ----
        # 48→42 (interpolate, ~1.14x downsample)
        self.p4_conv1 = ConvGN(hidden_dim, p4_ch, k=3, s=1, p=1,
                               gn_groups=gn_groups)
        self.p4_conv2 = ConvGN(p4_ch, p4_ch, k=3, s=1, p=1,
                               gn_groups=gn_groups)

        # ---- P3 分支 (stride 8) ----
        # 48→96 (ConvTranspose2d stride 2), 96→84 (interpolate, ~1.14x downsample)
        self.p3_conv1 = ConvGN(hidden_dim, p3_ch, k=3, s=1, p=1,
                               gn_groups=gn_groups)
        self.p3_up = nn.ConvTranspose2d(p3_ch, p3_ch, kernel_size=2, stride=2,
                                        padding=0, bias=True)
        self.p3_conv2 = ConvGN(p3_ch, p3_ch, k=3, s=1, p=1,
                               gn_groups=gn_groups)

    def forward(self, x: torch.Tensor,
                target_sizes: Optional[Tuple[int, int, int]] = None
                ) -> List[torch.Tensor]:
        """
        Args:
            x: DINOv2 输出 token 序列 [B, N+1, embed_dim]
               包含 CLS token（第一个） + N 个 patch tokens
            target_sizes: (p3_size, p4_size, p5_size) 目标空间尺寸。
               若为 None，则根据输入自动计算（H_in/8, H_in/16, H_in/32）

        Returns:
            [p3, p4, p5]: stride 8, 16, 32 的特征图
              p3: [B, p3_ch, H/8, W/8]
              p4: [B, p4_ch, H/16, W/16]
              p5: [B, p5_ch, H/32, W/32]
        """
        B = x.shape[0]

        # --- Step 1: Token → Spatial ---
        # 移除 CLS token（索引 0），保留 patch tokens
        x = x[:, 1:, :]                          # [B, N, embed_dim]

        # 计算 2D 空间尺寸：N = (H/patch_size) * (W/patch_size)
        N = x.shape[1]
        H_spatial = W_spatial = int(N ** 0.5)     # 672/14 = 48

        # Reshape 为 2D 特征图
        x = x.transpose(1, 2).reshape(B, -1, H_spatial, W_spatial)
        # x: [B, 384, 48, 48]

        # --- Step 2: 共享特征提炼 ---
        x = self.shared_conv1(x)                  # [B, hidden, 48, 48]
        x = self.shared_conv2(x)                  # [B, hidden, 48, 48]

        # --- Step 3: 计算目标空间尺寸 ---
        if target_sizes is None:
            # 以输入分辨率为基准，按 YOLO stride 计算
            # H_spatial * 14 = input_H, input_H // stride = target_size
            input_h = H_spatial * 14               # 48*14 = 672
            p5_size = input_h // 32                # 21
            p4_size = input_h // 16                # 42
            p3_size = input_h // 8                 # 84
        else:
            p3_size, p4_size, p5_size = target_sizes

        # --- Step 4: 多尺度分支 ---
        # P5: 48→24 (conv stride 2) → interpolate to 21×21
        p5 = self.p5_conv1(x)                      # [B, 512, 24, 24]
        p5 = self.p5_conv2(p5)                      # [B, 512, 24, 24]
        p5 = F.interpolate(p5, size=(p5_size, p5_size),
                           mode="bilinear", align_corners=False)

        # P4: 48→42 (interpolate)
        p4 = self.p4_conv1(x)                      # [B, 256, 48, 48]
        p4 = self.p4_conv2(p4)                      # [B, 256, 48, 48]
        p4 = F.interpolate(p4, size=(p4_size, p4_size),
                           mode="bilinear", align_corners=False)

        # P3: 48→96 (transposed conv) → 84 (interpolate)
        p3 = self.p3_conv1(x)                      # [B, 128, 48, 48]
        p3 = self.p3_up(p3)                        # [B, 128, 96, 96]
        p3 = self.p3_conv2(p3)                      # [B, 128, 96, 96]
        p3 = F.interpolate(p3, size=(p3_size, p3_size),
                           mode="bilinear", align_corners=False)

        return [p3, p4, p5]


# ============================================================================
# Section 6: DINOSegmenter — 完整 VFM-YOLO-Segmenter
# ============================================================================


class DINOSegmenter(nn.Module):
    """DINOv2 + Adapter + YOLO11 Neck + Segment Head 的完整拼接网络。

    数据流:
        Image [B, 3, 672, 672]
          │
          ▼
        Frozen DINOv2-ViT-S/14  →  tokens [B, N+1, 384]
          │
          ▼
        DINOAdapter (Trainable)  →  [P3, P4, P5] 多尺度特征
          │
          ▼
        PAN-FPN Neck (Trainable) →  [P3', P4', P5'] 增强特征
          │
          ▼
        SegmentHeadGN (Trainable) →  (feats, mask_coeffs, protos)

    训练兼容 v8SegmentationLoss，推理返回标准 YOLO 格式。

    Args:
        nc: 类别数（螺栓 = 4）
        nm: mask 系数个数（默认 32）
        npr: proto 模块中间通道
        dino_model_name: DINOv2 变体（dinov2_vits14 / dinov2_vitb14 / ...）
        input_size: 输入分辨率（必须被 14 和 32 整除，推荐 672）
        freeze_backbone: 是否冻结 DINOv2（默认 True）
    """

    def __init__(
        self,
        nc: int = 4,
        nm: int = 32,
        npr: int = 256,
        dino_model_name: str = "dinov2_vits14",
        input_size: int = 672,
        freeze_backbone: bool = True,
        depth_multiple: float = 0.5,
        width_multiple: float = 0.5,
    ):
        super().__init__()
        self.input_size = input_size
        self.nc = nc
        self.nm = nm

        # 验证输入分辨率
        if input_size % 14 != 0:
            print(f"⚠️  input_size={input_size} 不被 14 整除 (ViT patch_size=14)，"
                  f"推荐使用 672 (LCM of 14, 32)")
        if input_size % 32 != 0:
            print(f"⚠️  input_size={input_size} 不被 32 整除 (YOLO max stride=32)，"
                  f"推荐使用 672 (LCM of 14, 32)")

        # ---- 通道配置（YOLO11s, width=0.5） ----
        self.p3_ch = int(256 * width_multiple)    # 128
        self.p4_ch = int(512 * width_multiple)    # 256
        self.p5_ch = int(1024 * width_multiple)   # 512

        # ---- 1. DINOv2 Backbone (Frozen) ----
        self.backbone = self._load_dinov2(dino_model_name)
        dino_embed_dim = self.backbone.embed_dim  # ViT-S: 384

        if freeze_backbone:
            self._freeze_backbone()
            print(f"🔒 DINOv2 backbone frozen ({sum(p.numel() for p in self.backbone.parameters()):,} params)")

        # ---- 2. Feature Adapter ----
        self.adapter = DINOAdapter(
            dino_embed_dim=dino_embed_dim,
            p3_ch=self.p3_ch,
            p4_ch=self.p4_ch,
            p5_ch=self.p5_ch,
            hidden_dim=dino_embed_dim,
        )

        # ---- 3. PAN-FPN Neck ----
        self.neck = PANFPN_GN(
            p3_ch=self.p3_ch,
            p4_ch=self.p4_ch,
            p5_ch=self.p5_ch,
            depth=depth_multiple,
        )

        # ---- 4. Segment Head ----
        self.head = SegmentHeadGN(
            nc=nc,
            nm=nm,
            npr=npr,
            ch=(self.p3_ch, self.p4_ch, self.p5_ch),
        )

        # ---- 5. Stride 计算 ----
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.head.stride = self.stride.clone()

        # 统计参数量
        self._log_params()

    def _load_dinov2(self, model_name: str) -> nn.Module:
        """通过 torch.hub 加载 Meta 官方 DINOv2 模型。"""
        print(f"📥 加载 DINOv2 backbone: {model_name}...")
        try:
            model = torch.hub.load(
                "facebookresearch/dinov2",
                model_name,
                skip_validation=True,
            )
        except Exception as e:
            print(f"❌ torch.hub.load 失败: {e}")
            print("💡 尝试本地加载或检查网络连接...")
            raise
        return model

    def _freeze_backbone(self):
        """彻底冻结 DINOv2 backbone：所有参数 requires_grad = False。"""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = False
        # 确认冻结成功
        trainable = sum(p.numel() for p in self.backbone.parameters()
                        if p.requires_grad)
        if trainable > 0:
            print(f"⚠️  警告：backbone 仍有 {trainable} 个可训练参数！")

    def _log_params(self):
        """统计并打印各模块参数量。"""
        def count(m): return sum(p.numel() for p in m.parameters())
        def count_trainable(m): return sum(
            p.numel() for p in m.parameters() if p.requires_grad
        )

        total = count(self)
        trainable = count_trainable(self)
        print(f"\n{'='*60}")
        print(f"  DINOSegmenter 参数统计")
        print(f"{'='*60}")
        print(f"  Backbone (DINOv2):  {count(self.backbone):>10,} params  "
              f"[{'FROZEN' if not any(p.requires_grad for p in self.backbone.parameters()) else 'TRAIN'}]")
        print(f"  Adapter:            {count(self.adapter):>10,} params")
        print(f"  Neck (PAN-FPN):     {count(self.neck):>10,} params")
        print(f"  Head (Segment):     {count(self.head):>10,} params")
        print(f"  {'─'*50}")
        print(f"  Total:              {total:>10,} params")
        print(f"  Trainable:          {trainable:>10,} params  "
              f"({100*trainable/total:.1f}%)")
        print(f"{'='*60}\n")

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, 3, H, W] 输入图像（推荐 672×672）

        Returns (training):
            (feats, mask_coeffs, protos) — 兼容 v8SegmentationLoss

        Returns (inference):
            (boxes, (boxes, mask_coeffs, protos)) — 标准 YOLO 输出
        """
        # 1. DINOv2 forward (no_grad if frozen)
        with torch.set_grad_enabled(not all(
            not p.requires_grad for p in self.backbone.parameters()
        )):
            dino_out = self.backbone.forward_features(x)

        # DINOv2 forward_features returns dict with 'x_norm_patchtokens'
        # or sometimes just the token tensor directly
        if isinstance(dino_out, dict):
            tokens = dino_out["x_norm_patchtokens"]
        elif isinstance(dino_out, (list, tuple)):
            tokens = dino_out[0]
        else:
            tokens = dino_out

        # 2. Adapter: tokens → multi-scale feature maps
        features = self.adapter(tokens)

        # 3. Neck: PAN-FPN feature fusion
        features = self.neck(features)

        # 4. Head: detection + segmentation
        return self.head(features)

    def get_trainable_params(self) -> List[nn.Parameter]:
        """返回所有可训练参数（用于 optimizer 配置）。"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_param_groups(self, lr: float,
                         adapter_lr_mult: float = 1.0,
                         neck_lr_mult: float = 1.0,
                         head_lr_mult: float = 1.0,
                         weight_decay: float = 0.0005,
                         ) -> List[dict]:
        """按模块分组返回优化器参数组，支持差异化学习率。

        Args:
            lr: 基础学习率
            adapter_lr_mult: Adapter 学习率倍数
            neck_lr_mult: Neck 学习率倍数
            head_lr_mult: Head 学习率倍数
            weight_decay: 权重衰减

        Returns:
            [{"params": [...], "lr": ..., "weight_decay": ...}, ...]
        """
        return [
            {
                "params": filter(lambda p: p.requires_grad,
                                 self.adapter.parameters()),
                "lr": lr * adapter_lr_mult,
                "weight_decay": weight_decay,
                "name": "adapter",
            },
            {
                "params": filter(lambda p: p.requires_grad,
                                 self.neck.parameters()),
                "lr": lr * neck_lr_mult,
                "weight_decay": weight_decay,
                "name": "neck",
            },
            {
                "params": filter(lambda p: p.requires_grad,
                                 self.head.parameters()),
                "lr": lr * head_lr_mult,
                "weight_decay": weight_decay,
                "name": "head",
            },
        ]


# ============================================================================
# Section 7: 辅助工具函数
# ============================================================================


def autopad(k: int, p: Optional[int] = None, d: int = 1) -> int:
    """计算 'same' padding（对标 ultralytics）。"""
    if d > 1:
        kernel_size = d * (k - 1) + 1 if isinstance(k, int) else d * (k[0] - 1) + 1
    else:
        kernel_size = k if isinstance(k, int) else k[0]
    if p is None:
        p = kernel_size // 2
    return p


def create_dino_segmenter(
    nc: int = 4,
    dino_model: str = "dinov2_vits14",
    input_size: int = 672,
    freeze_backbone: bool = True,
    depth: float = 0.5,
    width: float = 0.5,
) -> DINOSegmenter:
    """工厂函数：快速创建 DINOSegmenter 实例。

    Args:
        nc: 螺栓类别数（默认 4）
        dino_model: DINOv2 模型名
        input_size: 输入分辨率（推荐 672）
        freeze_backbone: 是否冻结 DINOv2
        depth: YOLO depth_multiple（s=0.5, n=0.5）
        width: YOLO width_multiple（s=0.5, n=0.25）

    Returns:
        DINOSegmenter 实例
    """
    return DINOSegmenter(
        nc=nc,
        dino_model_name=dino_model,
        input_size=input_size,
        freeze_backbone=freeze_backbone,
        depth_multiple=depth,
        width_multiple=width,
    )


# ============================================================================
# Section 8: 模块自检
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  DINOSegmenter 架构验证")
    print("=" * 60)

    # --- 测试 GN 基础模块 ---
    print("\n🧪 测试 ConvGN...")
    conv = ConvGN(128, 256, k=3, s=2, p=1)
    y = conv(torch.randn(2, 128, 48, 48))
    print(f"  ConvGN(128→256, s=2): {y.shape} ✓")

    print("\n🧪 测试 C3k2GN...")
    c3k2 = C3k2GN(768, 256, n=1, c3k=False, e=0.5)
    y = c3k2(torch.randn(2, 768, 42, 42))
    print(f"  C3k2GN(768→256, n=1): {y.shape} ✓")

    c3k2_p5 = C3k2GN(768, 512, n=1, c3k=True, e=0.5)
    y = c3k2_p5(torch.randn(2, 768, 21, 21))
    print(f"  C3k2GN(768→512, n=1, c3k=True): {y.shape} ✓")

    # --- 测试 DINOAdapter ---
    print("\n🧪 测试 DINOAdapter...")
    adapter = DINOAdapter(dino_embed_dim=384, p3_ch=128, p4_ch=256, p5_ch=512)
    # 模拟 DINOv2-S/14 在 672×672 输入下的输出 (48×48 patches)
    mock_tokens = torch.randn(2, 2305, 384)  # 1 CLS + 2304 patch tokens
    features = adapter(mock_tokens)
    for name, feat in zip(["P3", "P4", "P5"], features):
        print(f"  {name}: {feat.shape} ✓")

    # --- 测试 PAN-FPN Neck ---
    print("\n🧪 测试 PAN-FPN Neck...")
    neck = PANFPN_GN(p3_ch=128, p4_ch=256, p5_ch=512, depth=0.5)
    feats_out = neck(features)
    for name, feat in zip(["P3_out", "P4_out", "P5_out"], feats_out):
        print(f"  {name}: {feat.shape} ✓")

    # --- 测试 SegmentHeadGN ---
    print("\n🧪 测试 SegmentHeadGN...")
    head = SegmentHeadGN(nc=4, nm=32, npr=256, ch=(128, 256, 512))
    head.train()
    out = head(feats_out)
    print(f"  Training output:")
    print(f"    feats: {[o.shape for o in out[0]]}")
    print(f"    mask_coeffs: {out[1].shape}")
    print(f"    protos: {out[2].shape}")

    # --- 验证 BN-Free ---
    print("\n🔍 验证 BN-Free (检查无 BatchNorm 模块)...")
    bn_count = 0
    for module in [adapter, neck, head]:
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.SyncBatchNorm)):
                bn_count += 1
                print(f"    ❌ 发现 BN: {m}")
    gn_count = sum(1 for m in adapter.modules()
                   if isinstance(m, nn.GroupNorm))
    gn_count += sum(1 for m in neck.modules()
                    if isinstance(m, nn.GroupNorm))
    gn_count += sum(1 for m in head.modules()
                    if isinstance(m, nn.GroupNorm))
    print(f"  BatchNorm 实例数: {bn_count}")
    print(f"  GroupNorm 实例数: {gn_count}")
    print(f"  {'✅ 全部 BN-Free!' if bn_count == 0 else '❌ 仍有 BatchNorm 残留!'}")

    print("\n" + "=" * 60)
    print("  所有模块验证完成 ✅")
    print("=" * 60)
