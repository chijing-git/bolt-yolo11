"""
CoordEdgeRefine — Coordinate-Conditioned Implicit Edge Refinement

   在 Mask Proto 输出端引入基于坐标的隐式神经表示 (INR)，对边缘模糊带
   进行亚像素级动态重采样与渲染。类似 NeRF 的坐标编码思想，压缩到 2D 边缘。

   物理原理：
     - 边缘检测 conv 定位 mask 中梯度最大的过渡带像素
     - 归一化 (x, y) 坐标编码提供亚像素级位置信息
     - 小型 MLP (2 层 conv) 对边缘像素进行坐标条件化特征修正
     - 最终通过 edge_gate 混合：边缘区域用细化特征，平坦区域保留原特征

   使用方式：通过 forward hook 注入 Segment head 的 mask proto 输出
"""
import torch
import torch.nn as nn


class CoordEdgeRefine(nn.Module):
    def __init__(self, proto_channels=32, hidden_dim=48):
        super().__init__()
        # Edge detector: 1x1 conv + 3x3 depthwise → edge attention map
        self.edge_detect = nn.Sequential(
            nn.Conv2d(proto_channels, proto_channels // 4, 1),
            nn.BatchNorm2d(proto_channels // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(proto_channels // 4, proto_channels // 4, 3, padding=1,
                      groups=proto_channels // 4),
            nn.BatchNorm2d(proto_channels // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(proto_channels // 4, 1, 1),
            nn.Sigmoid(),
        )
        # Coordinate-conditioned refinement MLP
        # Input: proto (32ch) + coord (2ch) + edge_feat (1ch) = 35ch
        self.refine_mlp = nn.Sequential(
            nn.Conv2d(proto_channels + 2 + 1, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, proto_channels, 1),
        )

    def forward(self, proto):
        N, C, H, W = proto.shape

        # 1. Edge attention map
        edge_map = self.edge_detect(proto)  # (N, 1, H, W)

        # 2. Normalized coordinate grid [-1, 1]
        device = proto.device
        yy = torch.linspace(-1.0, 1.0, H, device=device)
        xx = torch.linspace(-1.0, 1.0, W, device=device)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        coord = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(N, -1, -1, -1)  # (N, 2, H, W)

        # 3. Concatenate proto + coord + edge_map
        feat = torch.cat([proto, coord, edge_map], dim=1)  # (N, C+2+1, H, W)

        # 4. Coordinate-conditioned refinement
        refined = self.refine_mlp(feat)  # (N, C, H, W)

        # 5. Edge-gated blend: refine edges, preserve flat regions
        alpha = edge_map.pow(2)  # sharpen the gate (square to reduce noise)
        output = alpha * refined + (1 - alpha) * proto

        return output


def apply_edge_refine_hook(model, proto_channels=32, hidden_dim=48):
    """
    Register a forward hook on the Segment head that applies CoordEdgeRefine
    to mask prototypes during training.
    """
    edge_refiner = CoordEdgeRefine(proto_channels, hidden_dim)

    def _hook(module, input, output):
        if module.training:
            x, mc, p = output
            p = edge_refiner(p.to(x[0].device))
            return (x, mc, p)
        return output

    # Segment head is the last module in the model
    segment_head = model.model.model[-1]
    handle = segment_head.register_forward_hook(_hook)

    return edge_refiner, handle
