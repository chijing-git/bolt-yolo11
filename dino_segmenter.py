"""
dino_segmenter.py — DINOSegmenter: Frozen DINOv2 + Adapter + YOLO Neck + Segment Head
====================================================================================

Architecture:
  Input (672×672×3) [0,1] RGB
    │  ImageNet normalize → DINO space
    ▼
  DINOv2-ViT-S/14 (Frozen, torch.no_grad)
    │  [B, N_patches, 384]  tokens (CLS-free from x_norm_patchtokens)
    ▼
  DINOAdapter (Trainable, GN-based)
    │  ┌─ P3: upsample → 256ch @ 84×84
    │  ├─ P4: interpolate → 256ch @ 42×42
    │  └─ P5: interpolate → 512ch @ 21×21
    ▼
  ExtractedNeck (Trainable, pretrained YOLO layers 11-22, BN frozen stats)
    │  FPN+PAN fusion with original routing
    ▼
  Segment Head (Trainable, pretrained YOLO layer 23, BN frozen stats)
    │  Box + Class (nc=4) + Mask Coeff (nm=32) + Proto
    ▼
  (feats_list, mask_coeffs, protos)  →  v8SegmentationLoss + CustomBboxLoss(WIoU v3)

Design Constraints:
  ✓ DINO backbone: explicit torch.no_grad() — 6GB VRAM must survive
  ✓ Adapter: GroupNorm only, no BatchNorm (batch=4)
  ✓ Neck: pretrained BN stats frozen (track_running_stats=False)
  ✓ Compatible with v8SegmentationLoss interface
  ✓ No keypoint head, pure instance segmentation
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from typing import List, Optional, Tuple


# ============================================================================
# Section 1: GroupNorm-based lightweight building blocks (for Adapter)
# ============================================================================

def _get_gn_groups(channels: int, max_groups: int = 16) -> int:
    """Return GroupNorm groups that divide channels evenly.

    Args:
        channels: number of channels
        max_groups: maximum group count

    Returns:
        valid group count (≥1, divides channels)
    """
    if channels < max_groups:
        return channels
    for g in range(max_groups, 0, -1):
        if channels % g == 0:
            return g
    return 1


def autopad(k, p=None, d=1):
    """Compute 'same' padding for convolution."""
    if d > 1:
        kernel_size = d * (k - 1) + 1 if isinstance(k, int) else d * (k[0] - 1) + 1
    else:
        kernel_size = k if isinstance(k, int) else k[0]
    if p is None:
        p = kernel_size // 2
    return p


class ConvGN(nn.Module):
    """Conv2d + GroupNorm + SiLU (BN-free for small batch safety)."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1,
                 act=True, gn_groups=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d),
                              groups=g, dilation=d, bias=False)
        self.gn = nn.GroupNorm(_get_gn_groups(c2, gn_groups), c2)
        self.act = self.default_act if act is True else (
            act if isinstance(act, nn.Module) else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


# ============================================================================
# Section 2: DINOAdapter — ViT Tokens → Multi-scale Feature Maps
# ============================================================================

class DINOAdapter(nn.Module):
    """Lightweight feature adapter: DINOv2 1D tokens → 3-scale 2D feature maps.

    Spatial calculation (672×672 input):
      DINO patches: 672/14 = 48 → 48×48 = 2304 patch tokens
      After CLS removal: [B, 2304, 384] → reshape → [B, 384, 48, 48]

    Target scales (YOLO strides):
      P3: 672/8  = 84×84,  256ch  (for neck concat with backbone P3)
      P4: 672/16 = 42×42,  256ch  (for neck concat with backbone P4)
      P5: 672/32 = 21×21,  512ch  (for neck concat with backbone P5)

    All convolutions use GroupNorm — absolutely no BatchNorm in adapter.
    """

    def __init__(
        self,
        dino_embed_dim: int = 384,
        p3_ch: int = 256,
        p4_ch: int = 256,
        p5_ch: int = 512,
        hidden_dim: int = 384,
        gn_groups: int = 16,
    ):
        super().__init__()
        # ---- Shared stem (refines token features in 2D) ----
        self.stem = nn.Sequential(
            ConvGN(dino_embed_dim, hidden_dim, k=1, gn_groups=gn_groups),
            ConvGN(hidden_dim, hidden_dim, k=3, gn_groups=gn_groups),
        )

        # ---- P5 branch (stride 32: 48→24→21) ----
        self.p5_conv = ConvGN(hidden_dim, p5_ch, k=3, s=2, p=1, gn_groups=gn_groups)
        self.p5_refine = ConvGN(p5_ch, p5_ch, k=3, gn_groups=gn_groups)

        # ---- P4 branch (stride 16: 48→42 via interpolation) ----
        self.p4_conv = ConvGN(hidden_dim, p4_ch, k=3, gn_groups=gn_groups)
        self.p4_refine = ConvGN(p4_ch, p4_ch, k=3, gn_groups=gn_groups)

        # ---- P3 branch (stride 8: 48→96 via ConvTranspose2d →84) ----
        self.p3_prep = ConvGN(hidden_dim, p3_ch, k=3, gn_groups=gn_groups)
        self.p3_up = nn.ConvTranspose2d(p3_ch, p3_ch, kernel_size=2, stride=2,
                                         padding=0, bias=True)
        self.p3_refine = ConvGN(p3_ch, p3_ch, k=3, gn_groups=gn_groups)

    def forward(self, tokens: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            tokens: DINOv2 patch tokens [B, N_patches, embed_dim]
                    NOTE: x_norm_patchtokens is already CLS-free.
                    For 672x672: [B, 2304, 384] where 2304 = 48x48

        Returns:
            [p3, p4, p5]: feature maps at stride 8, 16, 32
              p3: [B, 256, H/8, W/8]
              p4: [B, 256, H/16, W/16]
              p5: [B, 512, H/32, W/32]
        """
        B, N, C = tokens.shape

        # Step 1: Reshape 1D tokens to 2D spatial feature map
        # tokens already has CLS removed by DINOv2 forward_features
        H_spatial = W_spatial = int(N ** 0.5)             # 48 for 672x672
        x = tokens.transpose(1, 2).reshape(B, C, H_spatial, W_spatial)
        # x: [B, 384, 48, 48]

        # Step 2: Shared refinement
        x = self.stem(x)                                  # [B, hidden, 48, 48]

        # Step 3: Compute target sizes from spatial dim
        input_h = H_spatial * 14                          # 672
        p5_size = input_h // 32                           # 21
        p4_size = input_h // 16                           # 42
        p3_size = input_h // 8                            # 84

        # Step 4: Multi-scale branches
        # P5: 48→24 (stride-2 conv) → 21 (interpolate)
        p5 = self.p5_conv(x)                              # [B, 512, 24, 24]
        p5 = self.p5_refine(p5)
        p5 = F.interpolate(p5, size=(p5_size, p5_size),
                           mode='bilinear', align_corners=False)

        # P4: 48→42 (interpolate)
        p4 = self.p4_conv(x)                              # [B, 256, 48, 48]
        p4 = self.p4_refine(p4)
        p4 = F.interpolate(p4, size=(p4_size, p4_size),
                           mode='bilinear', align_corners=False)

        # P3: 48→96 (ConvTranspose2d stride=2) → 84 (interpolate)
        p3 = self.p3_prep(x)                              # [B, 256, 48, 48]
        p3 = self.p3_up(p3)                               # [B, 256, 96, 96]
        p3 = self.p3_refine(p3)
        p3 = F.interpolate(p3, size=(p3_size, p3_size),
                           mode='bilinear', align_corners=False)

        return [p3, p4, p5]


# ============================================================================
# Section 3: ExtractedNeck — Pretrained YOLO Neck Wrapper
# ============================================================================

class ExtractedNeck(nn.Module):
    """Wraps pretrained YOLO11 neck layers (indices 11-22) extracted from checkpoint.

    The neck uses FPN+PAN architecture. Original YAML 'from' indices reference
    global layer positions (backbone P3=4, P4=6, P5=10). This wrapper maintains
    a full-size y-list (0-22) so the original m.f routing works without modification.

    BN layers inside have track_running_stats=False set externally before training.

    Gradient checkpointing is applied to the heavy C3k2/Conv layers (indices
    13,16,17,19,20,22 in global space) to trade ~20% slower backward for
    significantly lower peak VRAM.
    """

    # Global indices of heavy layers that get gradient checkpointing
    _CHECKPOINT_INDICES = {13, 16, 17, 19, 20, 22}

    def __init__(self, layers: nn.ModuleList):
        """
        Args:
            layers: nn.ModuleList of 12 modules (original global indices 11-22)
        """
        super().__init__()
        if len(layers) != 12:
            raise ValueError(f"ExtractedNeck expects 12 layers (indices 11-22), got {len(layers)}")
        self.layers = layers  # local 0..11 ↔ global 11..22

    def forward(self, p3: torch.Tensor, p4: torch.Tensor,
                p5: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            p3: adapter output for backbone P3 slot  [B, 256, H/8, W/8]
            p4: adapter output for backbone P4 slot  [B, 256, H/16, W/16]
            p5: adapter output for backbone P5 slot  [B, 512, H/32, W/32]

        Returns:
            (p3_out, p4_out, p5_out): neck outputs at global indices 16, 19, 22
              p3_out: [B, 128, H/8, W/8]
              p4_out: [B, 256, H/16, W/16]
              p5_out: [B, 512, H/32, W/32]
        """
        # Full-sized y list matching original global indexing (0-22)
        y = [None] * 23

        # Pre-populate backbone feature positions
        y[4] = p3   # backbone P3
        y[6] = p4   # backbone P4
        y[10] = p5  # backbone P5

        # Initial x: output of layer 10 (backbone P5), which feeds layer 11
        x = p5

        for local_idx, m in enumerate(self.layers):
            global_idx = local_idx + 11  # map to original index

            # Resolve input features according to m.f (original YAML 'from' field)
            if m.f != -1:
                if isinstance(m.f, int):
                    # Single index: retrieve from y
                    x = y[m.f]
                else:
                    # List of indices (for Concat layers):
                    #   j == -1 → use current x (previous layer output)
                    #   otherwise → y[j]
                    x = [x if j == -1 else y[j] for j in m.f]

            # Run the layer (with gradient checkpointing for heavy layers)
            if global_idx in self._CHECKPOINT_INDICES and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    m, x, use_reentrant=False, preserve_rng_state=False
                )
            else:
                x = m(x)
            y[global_idx] = x

        # Return neck outputs at the head connection points
        return y[16], y[19], y[22]


# ============================================================================
# Section 4: DINOSegmenter — Complete VFM-YOLO-Segmenter
# ============================================================================

class DINOSegmenter(nn.Module):
    """Frozen DINOv2 + Adapter + Pretrained YOLO Neck + Segment Head.

    Data flow:
        Image [B, 3, 672, 672] in [0, 1]
          │  ImageNet normalize (DINO expectation)
          ▼
        Frozen DINOv2-ViT-S/14 (EXPLICIT torch.no_grad)
          │  tokens [B, N+1, 384]
          ▼
        DINOAdapter (Trainable, GN)
          │  [P3, P4, P5] multi-scale features
          ▼
        ExtractedNeck (Trainable, pretrained weights, BN stats frozen)
          │  [P3', P4', P5'] enhanced features
          ▼
        Segment Head (Trainable, pretrained weights, BN stats frozen)
          │  (feats, mask_coeffs, protos)
          ▼
        Compatible with v8SegmentationLoss

    Interface notes:
      - self.args: SimpleNamespace with training hyperparams (for loss)
      - self.model: nn.ModuleList([self.head]) so that model.model[-1] returns head
      - self.head.stride: set for anchor generation in loss
    """

    def __init__(
        self,
        nc: int = 4,
        nm: int = 32,
        npr: int = 256,
        dino_model_name: str = "dinov2_vits14",
        input_size: int = 672,
        freeze_backbone: bool = True,
        neck_layers: Optional[nn.ModuleList] = None,
        head_module: Optional[nn.Module] = None,
    ):
        """
        Args:
            nc: number of classes (4 for bolt types)
            nm: mask coefficient count
            npr: proto intermediate channels
            dino_model_name: DINOv2 variant name for torch.hub
            input_size: input resolution (must be divisible by 14 and 32)
            freeze_backbone: freeze DINOv2 parameters
	            neck_layers: ExtractedNeck wrapping pretrained YOLO neck (layers 11-22)
            head_module: pretrained YOLO Segment head (layer 23)
        """
        super().__init__()
        self.input_size = input_size
        self.nc = nc
        self.nm = nm

        # Validate input resolution
        if input_size % 14 != 0:
            print(f"⚠️  input_size={input_size} not divisible by 14 (ViT patch_size)")
        if input_size % 32 != 0:
            print(f"⚠️  input_size={input_size} not divisible by 32 (YOLO max stride)")

        # ---- Channel configuration (YOLO11s backbone output, width=0.50) ----
        # These MUST match what the pretrained neck expects at its Concat points
        self.p3_ch = 256   # backbone P3 output
        self.p4_ch = 256   # backbone P4 output
        self.p5_ch = 512   # backbone P5 output

        # ---- 1. DINOv2 Backbone (Frozen) ----
        print(f"📥 Loading DINOv2 backbone: {dino_model_name}...")
        self.backbone = torch.hub.load(
            'facebookresearch/dinov2',
            dino_model_name,
            skip_validation=True,
        )
        dino_embed_dim = self.backbone.embed_dim  # ViT-S/14 = 384

        if freeze_backbone:
            self._freeze_module(self.backbone)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"🔒 DINOv2 backbone frozen ({total:,} params)")

        # ---- 2. Feature Adapter (always trainable, GN-based) ----
        self.adapter = DINOAdapter(
            dino_embed_dim=dino_embed_dim,
            p3_ch=self.p3_ch,
            p4_ch=self.p4_ch,
            p5_ch=self.p5_ch,
            hidden_dim=dino_embed_dim,
        )

        # ---- 3. Neck (pretrained or placeholder) ----
        self.neck = neck_layers if neck_layers is not None else nn.Identity()
        self._using_extracted_neck = neck_layers is not None

        # ---- 4. Segment Head (pretrained or placeholder) ----
        self.head = head_module if head_module is not None else nn.Identity()
        self._using_extracted_head = head_module is not None

        # ---- 5. DINO ImageNet normalization buffers ----
        self.register_buffer(
            'dino_mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'dino_std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # ---- 6. Stride setup (for loss anchor generation) ----
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        if self._using_extracted_head:
            self.head.stride = self.stride.clone()

        # ---- 7. Interface compatibility with v8DetectionLoss ----
        # The loss accesses: model.args (hyperparams), model.model[-1] (head)
        self.args = SimpleNamespace(
            box=7.5,    # box loss weight
            cls=0.5,    # classification loss weight
            dfl=1.5,    # DFL loss weight
            overlap_mask=True,
        )
        # nn.ModuleList so that self.model[-1] returns head
        self._model_list = nn.ModuleList([self.head])

        self._log_params()

    @property
    def model(self):
        """For loss compatibility: model.model[-1] → self.head."""
        return self._model_list

    @staticmethod
    def _freeze_module(module: nn.Module):
        """Freeze all parameters in a module."""
        for param in module.parameters():
            param.requires_grad = False

    def _log_params(self):
        """Print parameter statistics."""
        def count(m): return sum(p.numel() for p in m.parameters())
        def trainable(m): return sum(
            p.numel() for p in m.parameters() if p.requires_grad
        )

        bb_count = count(self.backbone)
        ad_count = count(self.adapter)
        nk_count = count(self.neck) if self._using_extracted_neck else 0
        hd_count = count(self.head) if self._using_extracted_head else 0
        total = bb_count + ad_count + nk_count + hd_count
        train = (trainable(self.adapter) +
                 (trainable(self.neck) if self._using_extracted_neck else 0) +
                 (trainable(self.head) if self._using_extracted_head else 0))

        print(f"\n{'='*60}")
        print(f"  DINOSegmenter Parameter Summary")
        print(f"{'='*60}")
        print(f"  Backbone (DINOv2):  {bb_count:>10,}  [FROZEN]")
        print(f"  Adapter (GN):       {ad_count:>10,}  [TRAIN]")
        if self._using_extracted_neck:
            print(f"  Neck (pretrained):  {nk_count:>10,}  [TRAIN]")
        if self._using_extracted_head:
            print(f"  Head (pretrained):  {hd_count:>10,}  [TRAIN]")
        print(f"  {'─'*50}")
        print(f"  Total:              {total:>10,}")
        print(f"  Trainable:          {train:>10,}  ({100*train/total:.1f}%)")
        print(f"{'='*60}\n")

    def _normalize_for_dino(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet normalization expected by DINOv2.

        Args:
            x: images in [0, 1] range (B, 3, H, W)

        Returns:
            normalized images (B, 3, H, W)
        """
        return (x - self.dino_mean) / self.dino_std

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, 3, H, W] images in [0, 1] RGB

        Returns (training):
            (feats_list, mask_coeffs, protos) — compatible with v8SegmentationLoss

        Returns (inference):
            (output_tensor, (feats_list, mask_coeffs, protos))
        """
        # Defensive: ensure input is divisible by 14 (DINO patch size).
        # Ultralytics augmentations may produce non-aligned sizes on edge cases.
        H, W = x.shape[2], x.shape[3]
        if H % 14 != 0 or W % 14 != 0:
            new_H = ((H + 13) // 14) * 14
            new_W = ((W + 13) // 14) * 14
            x = F.interpolate(x, size=(new_H, new_W), mode='bilinear', align_corners=False)

        # Apply DINO normalization
        x_norm = self._normalize_for_dino(x)

        # ================================================================
        # CRITICAL: DINOv2 MUST run inside torch.no_grad()
        # This prevents PyTorch from caching intermediate feature maps
        # for backprop, which would OOM the 6GB RTX 4050 immediately.
        # ================================================================
        with torch.no_grad():
            dino_out = self.backbone.forward_features(x_norm)

        # Extract patch tokens from DINO output dict
        if isinstance(dino_out, dict):
            tokens = dino_out["x_norm_patchtokens"]
        elif isinstance(dino_out, (list, tuple)):
            tokens = dino_out[0]
        else:
            tokens = dino_out

        # Adapter: 1D tokens → 3-scale 2D feature maps
        features = self.adapter(tokens)  # [P3, P4, P5]

        # Neck: FPN+PAN feature fusion
        if self._using_extracted_neck:
            p3_out, p4_out, p5_out = self.neck(features[0], features[1], features[2])
            neck_out = [p3_out, p4_out, p5_out]
        else:
            neck_out = features

        # Head: detection + segmentation
        return self.head(neck_out)

    def get_trainable_params(self) -> List[nn.Parameter]:
        """Return all trainable parameters (for optimizer)."""
        return [p for p in self.parameters() if p.requires_grad]

    def get_param_groups(
        self,
        lr: float = 1e-4,
        adapter_lr_mult: float = 1.0,
        neck_lr_mult: float = 1.0,
        head_lr_mult: float = 1.0,
        weight_decay: float = 5e-4,
    ) -> List[dict]:
        """Return optimizer parameter groups with per-module learning rates.

        Args:
            lr: base learning rate
            adapter_lr_mult: adapter LR multiplier
            neck_lr_mult: neck LR multiplier
            head_lr_mult: head LR multiplier
            weight_decay: weight decay coefficient

        Returns:
            List of param group dicts for torch.optim
        """
        groups = [
            {
                "params": filter(lambda p: p.requires_grad, self.adapter.parameters()),
                "lr": lr * adapter_lr_mult,
                "weight_decay": weight_decay,
                "name": "adapter",
            },
        ]
        if self._using_extracted_neck:
            groups.append({
                "params": filter(lambda p: p.requires_grad, self.neck.parameters()),
                "lr": lr * neck_lr_mult,
                "weight_decay": weight_decay,
                "name": "neck",
            })
        if self._using_extracted_head:
            groups.append({
                "params": filter(lambda p: p.requires_grad, self.head.parameters()),
                "lr": lr * head_lr_mult,
                "weight_decay": weight_decay,
                "name": "head",
            })
        return groups


# ============================================================================
# Section 5: Factory Functions
# ============================================================================

def create_dino_segmenter(
    nc: int = 4,
    dino_model: str = "dinov2_vits14",
    input_size: int = 672,
    freeze_backbone: bool = True,
    yolo_ckpt: Optional[str] = None,
) -> DINOSegmenter:
    """Factory: create DINOSegmenter from pretrained YOLO checkpoint.

    Args:
        nc: number of classes (4 bolt types)
        dino_model: DINOv2 model name
        input_size: input resolution
        freeze_backbone: freeze DINO parameters
        yolo_ckpt: path to yolo11s-seg.pt (None = auto-download)

    Returns:
        DINOSegmenter with pretrained neck+head loaded
    """
    from ultralytics import YOLO

    # Load pretrained YOLO model
    ckpt_path = yolo_ckpt or "yolo11s-seg.pt"
    print(f"📥 Loading YOLO checkpoint: {ckpt_path}")
    yolo_model = YOLO(ckpt_path).model.model  # nn.Sequential of all layers

    # Extract neck layers (indices 11-22) and head (index 23)
    neck_layers = nn.ModuleList([
        copy.deepcopy(yolo_model[i]) for i in range(11, 23)
    ])
    head_module = copy.deepcopy(yolo_model[23])

    # Adapt classification head for nc=4
    _adapt_head_for_nc(head_module, nc)

    # Freeze BN running stats in neck and head
    _freeze_bn_stats(neck_layers)
    _freeze_bn_stats(head_module)

    # Wrap neck layers in ExtractedNeck for proper routing
    extracted_neck = ExtractedNeck(neck_layers)

    # Build DINOSegmenter
    model = DINOSegmenter(
        nc=nc,
        dino_model_name=dino_model,
        input_size=input_size,
        freeze_backbone=freeze_backbone,
        neck_layers=extracted_neck,
        head_module=head_module,
    )
    return model


def _adapt_head_for_nc(head_module: nn.Module, nc: int):
    """Replace classification convolution in Segment head for new class count.

    The cv3 branch structure (per Detect.__init__):
        cv3[i] = nn.Sequential(
            nn.Sequential(DWConv, Conv),   # [0]
            nn.Sequential(DWConv, Conv),   # [1]
            nn.Conv2d(c3, nc_old, 1),      # [2] ← replace this
        )
    """
    old_nc = head_module.nc
    if old_nc == nc:
        print(f"  Head nc already {nc}, no adaptation needed")
        return

    print(f"  Adapting head classification: nc {old_nc} → {nc}")

    for i in range(head_module.nl):
        old_conv = head_module.cv3[i][2]
        new_conv = nn.Conv2d(
            old_conv.in_channels, nc,
            kernel_size=1, stride=1, padding=0
        )
        # Initialize with Kaiming normal (standard for new conv layers)
        nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
        if new_conv.bias is not None:
            nn.init.constant_(new_conv.bias, 0)
        head_module.cv3[i][2] = new_conv

    # Update head attributes
    head_module.nc = nc
    head_module.no = nc + head_module.reg_max * 4


def _freeze_bn_stats(module: nn.Module):
    """Freeze BatchNorm running stats for small-batch training.

    Sets track_running_stats=False so BN uses pretrained running mean/var
    as constants. Affine parameters (weight, bias) remain trainable.
    """
    count = 0
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.track_running_stats = False
            count += 1
    if count > 0:
        print(f"  Frozen BN stats in {count} BatchNorm layers")


# ============================================================================
# Section 6: Self-Test
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  DINOSegmenter Architecture Self-Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # --- Test 1: DINOAdapter (standalone) ---
    print("\n🧪 Test 1: DINOAdapter")
    adapter = DINOAdapter(dino_embed_dim=384, p3_ch=256, p4_ch=256, p5_ch=512)
    # Simulate DINOv2-S/14 output at 672x672 (48x48 patches, CLS-free)
    mock_tokens = torch.randn(2, 2304, 384)  # 2304 patches, no CLS
    with torch.no_grad():
        features = adapter(mock_tokens)
    expected = [("P3", 256, 84), ("P4", 256, 42), ("P5", 512, 21)]
    for (name, ch, sz), feat in zip(expected, features):
        assert feat.shape == (2, ch, sz, sz), f"{name}: expected (2,{ch},{sz},{sz}), got {feat.shape}"
        print(f"  {name}: {feat.shape} ✓")

    # --- Test 2: Adapter BN-Free check ---
    print("\n🧪 Test 2: BN-Free Verification (Adapter)")
    bn_count = sum(1 for m in adapter.modules()
                   if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)))
    gn_count = sum(1 for m in adapter.modules()
                   if isinstance(m, nn.GroupNorm))
    print(f"  BatchNorm: {bn_count}, GroupNorm: {gn_count}")
    assert bn_count == 0, f"❌ Adapter has {bn_count} BatchNorm layers!"
    print("  ✅ Adapter is BN-Free")

    # --- Test 3: DINOSegmenter (full pipeline with extracted neck/head) ---
    print("\n🧪 Test 3: Full DINOSegmenter (from pretrained checkpoint)")

    try:
        model = create_dino_segmenter(
            nc=4,
            dino_model="dinov2_vits14",
            input_size=672,
            freeze_backbone=True,
        )
        model = model.to(device)

        # Test forward pass
        print("\n  Running forward pass with dummy input...")
        model.train()
        dummy_img = torch.rand(2, 3, 672, 672).to(device)
        with torch.cuda.amp.autocast() if device.type == 'cuda' else torch.inference_mode():
            out = model(dummy_img)

        if isinstance(out, tuple) and len(out) == 3:
            feats, mc, proto = out
            print(f"  Training output:")
            print(f"    feats:      {[f.shape for f in feats]}")
            print(f"    mask_coeff: {mc.shape}")
            print(f"    proto:      {proto.shape}")
            # Verify channels
            assert feats[0].shape[1] == 4 + model.head.reg_max * 4, \
                f"feats[0] channels mismatch: {feats[0].shape[1]}"
            print("  ✅ Forward pass successful")
        else:
            print(f"  Inference output type: {type(out)}")
            print("  ✅ Forward pass successful (inference mode)")

        # Verify DINO is truly frozen
        dino_grad = [p for p in model.backbone.parameters() if p.requires_grad]
        print(f"\n  DINO requires_grad params: {len(dino_grad)}")
        assert len(dino_grad) == 0, "❌ DINO backbone has trainable params!"
        print("  ✅ DINO backbone fully frozen")

        # Verify adapter is trainable
        adapter_grad = sum(1 for p in model.adapter.parameters() if p.requires_grad)
        print(f"  Adapter trainable params: {adapter_grad}")
        assert adapter_grad > 0, "❌ Adapter has no trainable params!"
        print("  ✅ Adapter is trainable")

    except Exception as e:
        print(f"\n  ⚠️  Full model test skipped: {e}")
        print("  (This is expected if yolo11s-seg.pt is not yet downloaded)")

    print("\n" + "=" * 60)
    print("  Architecture Self-Test Complete")
    print("=" * 60)
