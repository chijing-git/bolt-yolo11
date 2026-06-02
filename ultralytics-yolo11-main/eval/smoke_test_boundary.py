"""
Smoke test for BoundaryLoss module.

Validates:
  1. SobelEdgeExtractor outputs correct shape and non-NaN values
  2. BoundaryLoss returns a finite scalar on random mask tensors
  3. Gradient flow: gradients propagate back through pred_mask
  4. apply_boundary_patch successfully monkey-patches v8SegmentationLoss

Run:
  cd F:\bolt_detection_project\bolt_training_pack
  python scripts/smoke_test_boundary.py
"""
import sys
import os
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

import torch
import warnings
warnings.filterwarnings('ignore')

from custom_modules import SobelEdgeExtractor, compute_boundary_loss, apply_boundary_patch


def test_sobel_extractor():
    """Test SobelEdgeExtractor shape, value range, and gradient flow."""
    print("=" * 60)
    print("Test 1: SobelEdgeExtractor")
    print("=" * 60)

    extractor = SobelEdgeExtractor()
    # Random masks with a clear edge in the middle
    masks = torch.zeros(4, 80, 80)
    masks[:, :, :40] = 1.0  # left half = 1, right half = 0 → vertical edge

    edges = extractor(masks)
    print(f"  Input  shape: {masks.shape}")
    print(f"  Output shape: {edges.shape}")
    print(f"  Edge range:   [{edges.min().item():.4f}, {edges.max().item():.4f}]")
    print(f"  Any NaN:      {torch.isnan(edges).any().item()}")
    print(f"  Edge mean:    {edges.mean().item():.4f}")

    # Verify edge detected at the boundary (column 39→40)
    edge_strength_near_boundary = edges[:, :, 38:42].mean().item()
    edge_strength_far = edges[:, :, 20:25].mean().item()
    print(f"  Edge at boundary (col 38-42): {edge_strength_near_boundary:.4f}")
    print(f"  Edge far from boundary:       {edge_strength_far:.4f}")
    assert edge_strength_near_boundary > edge_strength_far * 2, \
        "Edge should be stronger near the boundary!"

    # Test gradient flow
    masks_grad_data = torch.zeros(4, 80, 80)
    masks_grad_data[:, :, :40] = 1.0
    masks_grad = masks_grad_data.clone().detach().requires_grad_(True)
    edges_grad = extractor(masks_grad)
    loss = edges_grad.mean()
    loss.backward()
    print(f"  Grad exists:  {masks_grad.grad is not None}")
    print(f"  Grad NaN:     {torch.isnan(masks_grad.grad).any().item()}")
    assert masks_grad.grad is not None, "Gradient should flow back!"
    assert not torch.isnan(masks_grad.grad).any(), "Gradient should not contain NaN!"

    print("  Test 1 PASSED\n")


def test_boundary_loss():
    """Test BoundaryLoss on random mask tensors."""
    print("=" * 60)
    print("Test 2: BoundaryLoss value and gradient")
    print("=" * 60)

    torch.manual_seed(42)
    n, h, w = 8, 80, 80

    # Random logits for predicted masks
    pred_logits = torch.randn(n, h, w, requires_grad=True)
    # Random binary GT masks
    gt_masks = (torch.rand(n, h, w) > 0.5).float()

    loss = compute_boundary_loss(pred_logits, gt_masks, lambda_boundary=0.5)

    print(f"  Pred logits shape: {pred_logits.shape}")
    print(f"  GT masks shape:    {gt_masks.shape}")
    print(f"  Boundary loss:     {loss.item():.6f}")
    print(f"  Is NaN:            {torch.isnan(loss).item()}")
    print(f"  Is finite:         {torch.isfinite(loss).item()}")

    assert not torch.isnan(loss), "Loss should not be NaN!"
    assert torch.isfinite(loss), "Loss should be finite!"
    assert loss.item() > 0, "Loss should be positive!"

    # Test gradient backpropagation
    loss.backward()
    print(f"  Grad exists:       {pred_logits.grad is not None}")
    print(f"  Grad NaN:          {torch.isnan(pred_logits.grad).any().item()}")
    print(f"  Grad norm:         {pred_logits.grad.norm().item():.6f}")
    assert pred_logits.grad is not None, "Gradient should flow back!"
    assert not torch.isnan(pred_logits.grad).any(), "Gradient should not contain NaN!"

    # Test perfect match → loss ≈ 0
    gt_perfect = (torch.rand(2, h, w) > 0.5).float()
    pred_perfect = (gt_perfect * 2 - 1) * 10.0  # strong logits matching GT
    loss_perfect = compute_boundary_loss(pred_perfect, gt_perfect)
    print(f"  Loss (perfect match): {loss_perfect.item():.6f}")

    print("  Test 2 PASSED\n")


def test_monkey_patch():
    """Test that apply_boundary_patch works without error."""
    print("=" * 60)
    print("Test 3: Monkey-patch injection")
    print("=" * 60)

    from ultralytics.utils.loss import v8SegmentationLoss

    # Save original
    original = v8SegmentationLoss.calculate_segmentation_loss

    # Apply patch
    apply_boundary_patch(lambda_boundary=0.5)

    # Verify patch was applied
    patched = v8SegmentationLoss.calculate_segmentation_loss
    print(f"  Original method:  {original}")
    print(f"  Patched method:   {patched}")
    print(f"  Patch applied:    {original is not patched}")

    assert original is not patched, "Patch should replace the method!"

    # Restore original (clean up)
    v8SegmentationLoss.calculate_segmentation_loss = original
    print("  Cleanup: original method restored")
    print("  Test 3 PASSED\n")


def test_sigmoid_vs_binary_edge():
    """Test that edge extraction works on both sigmoid and binary inputs."""
    print("=" * 60)
    print("Test 4: Edge extraction on different input types")
    print("=" * 60)

    extractor = SobelEdgeExtractor()

    # Binary mask
    binary = torch.zeros(2, 64, 64)
    binary[:, 20:44, 20:44] = 1.0  # square in center
    edge_bin = extractor(binary)
    print(f"  Binary mask - edge mean: {edge_bin.mean().item():.4f}")
    print(f"  Binary mask - edge max:  {edge_bin.max().item():.4f}")

    # Probability-like mask (simulating sigmoid output)
    prob = torch.zeros(2, 64, 64)
    prob[:, 20:44, 20:44] = 0.9
    prob[:, 22:42, 22:42] = 0.95
    edge_prob = extractor(prob)
    print(f"  Prob mask - edge mean:   {edge_prob.mean().item():.4f}")
    print(f"  Prob mask - edge max:    {edge_prob.max().item():.4f}")

    assert not torch.isnan(edge_bin).any()
    assert not torch.isnan(edge_prob).any()

    print("  Test 4 PASSED\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  BoundaryLoss Smoke Test Suite")
    print("=" * 60 + "\n")

    test_sobel_extractor()
    test_boundary_loss()
    test_monkey_patch()
    test_sigmoid_vs_binary_edge()

    print("=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)
