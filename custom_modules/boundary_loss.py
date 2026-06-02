"""
BoundaryLoss Module — Mask edge sharpening via Sobel edge extraction + Edge IoU loss.

Core design:
  1. SobelEdgeExtractor: uses F.conv2d with predefined Sobel kernels (X/Y) to extract
     edges from predicted and ground-truth masks. No third-party image libs.
  2. BoundaryLoss: computes 1 - edge_IoU between predicted and GT edge maps.
  3. apply_boundary_patch(): monkey-patches v8SegmentationLoss.calculate_segmentation_loss
     to inject boundary loss. Does NOT modify any original library file.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Sobel Edge Extractor ──────────────────────────────────────────────────────

class SobelEdgeExtractor(nn.Module):
    """Extract edge magnitude from masks using Sobel kernels via F.conv2d.

    Edge detection is fully differentiable — the conv2d operates within the
    autograd graph so boundary loss gradients propagate back through the mask
    prediction heads.
    """

    def __init__(self):
        super().__init__()
        # Sobel kernels: X (horizontal edges) and Y (vertical edges)
        kx = torch.tensor([[-1., 0., 1.],
                           [-2., 0., 2.],
                           [-1., 0., 1.]], dtype=torch.float32)
        ky = torch.tensor([[-1., -2., -1.],
                           [ 0.,  0.,  0.],
                           [ 1.,  2.,  1.]], dtype=torch.float32)
        # Register as buffers so they move to the correct device with .to(device)
        self.register_buffer('sobel_x', kx.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', ky.view(1, 1, 3, 3))

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        """Extract edge magnitude.

        Args:
            masks: (N, H, W) float tensor, values in [0, 1]

        Returns:
            edge_magnitude: (N, H, W) float tensor
        """
        n, h, w = masks.shape
        masks_4d = masks.view(n, 1, h, w)
        gx = F.conv2d(masks_4d, self.sobel_x, padding=1)
        gy = F.conv2d(masks_4d, self.sobel_y, padding=1)
        # sqrt(gx^2 + gy^2 + eps) for edge magnitude
        return torch.sqrt(gx.pow(2).squeeze(1) + gy.pow(2).squeeze(1) + 1e-7)


# ── Boundary Loss ─────────────────────────────────────────────────────────────

def compute_boundary_loss(
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    lambda_boundary: float = 0.5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute boundary Dice loss between predicted and GT mask edges.

    Formula:
        edge_pred = normalize(|sobel(pred_mask.sigmoid())|)
        edge_gt   = normalize(|sobel(gt_mask)|)
        dice      = 2 * intersection / (sum(edge_pred) + sum(edge_gt))
        loss      = 1 - dice

    Edge magnitudes are normalized by sqrt(32) (max possible Sobel response
    for [0,1] input) to keep values in [0,1] for numerically stable Dice.

    Args:
        pred_mask: (N, H, W) logits from mask prediction head
        gt_mask:   (N, H, W) binary ground-truth mask
        lambda_boundary: unused (kept for API compatibility)
        eps: numerical stability constant (default 1e-7)

    Returns:
        scalar loss value (NOT multiplied by lambda)
    """
    extractor = SobelEdgeExtractor().to(pred_mask.device)

    # Convert pred_mask logits → probabilities, cast to FP32 for Sobel conv
    pred_prob = pred_mask.sigmoid().float()
    gt_mask = gt_mask.float()
    edge_pred = extractor(pred_prob)
    edge_gt = extractor(gt_mask)

    # Normalize edge magnitudes to [0, 1]: max Sobel response is sqrt(32)
    edge_pred = edge_pred / 5.657
    edge_gt = edge_gt / 5.657

    # Edge Dice loss (well-defined for values in [0, 1])
    intersection = (edge_pred * edge_gt).sum(dim=(1, 2))
    dice = (2.0 * intersection + eps) / (edge_pred.sum(dim=(1, 2)) + edge_gt.sum(dim=(1, 2)) + eps)
    return (1.0 - dice).mean()


# ── Monkey-Patching Injection ─────────────────────────────────────────────────

def apply_boundary_patch(lambda_boundary: float = 0.5):
    """Monkey-patch v8SegmentationLoss to inject Boundary Loss.

    This function replaces v8SegmentationLoss.calculate_segmentation_loss with a
    wrapped version that computes Boundary Loss on mask edges and adds it to the
    BCE segmentation loss.

    Original library files are NOT modified — the patch is applied in-memory
    at runtime via dynamic attribute replacement.

    The final segmentation loss becomes:
        loss_seg = loss_bce + lambda_boundary * loss_boundary

    Args:
        lambda_boundary: weight for boundary loss term (default 0.5)
    """
    from ultralytics.utils.loss import v8SegmentationLoss

    # Preserve reference to original method
    _original_calculate_segmentation_loss = v8SegmentationLoss.calculate_segmentation_loss

    def patched_calculate_segmentation_loss(
        self,
        fg_mask,
        masks,
        target_gt_idx,
        target_bboxes,
        batch_idx,
        proto,
        pred_masks,
        imgsz,
        overlap,
    ):
        # 1. Compute original BCE segmentation loss
        seg_loss = _original_calculate_segmentation_loss(
            self, fg_mask, masks, target_gt_idx, target_bboxes,
            batch_idx, proto, pred_masks, imgsz, overlap,
        )

        # 2. Compute Boundary Loss on the same mask data
        _, _, mask_h, mask_w = proto.shape
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]
        mxyxy = target_bboxes_normalized * torch.tensor(
            [mask_w, mask_h, mask_w, mask_h], device=proto.device
        )

        boundary_loss_total = 0.0
        n_items = 0

        for i, single_i in enumerate(zip(
            fg_mask, target_gt_idx, pred_masks, proto, mxyxy, masks
        )):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, masks_i = single_i
            if not fg_mask_i.any():
                continue

            mask_idx = target_gt_idx_i[fg_mask_i]

            # Reconstruct GT masks (mirrors original logic)
            if overlap:
                gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                gt_mask = gt_mask.float()
            else:
                gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

            # Reconstruct predicted masks (logits)
            pred_mask = torch.einsum(
                "in,nhw->ihw", pred_masks_i[fg_mask_i], proto_i
            )

            boundary_loss_total += compute_boundary_loss(
                pred_mask, gt_mask, lambda_boundary
            )
            n_items += 1

        if n_items > 0:
            boundary_loss_total = boundary_loss_total / n_items

        # 3. Combined loss: BCE + λ * Boundary
        return seg_loss + lambda_boundary * boundary_loss_total

    # Apply the patch
    v8SegmentationLoss.calculate_segmentation_loss = patched_calculate_segmentation_loss
    print(f"[BoundaryLoss] Patch applied: loss_seg = loss_bce + {lambda_boundary} * loss_boundary")
