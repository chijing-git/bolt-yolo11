"""Quick smoke test for RT-DETR-seg training pipeline."""
import warnings, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
warnings.filterwarnings("ignore")

import torch
from ultralytics import RTDETR

print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0)}")

print("Building model...")
model = RTDETR("ultralytics/cfg/models/rtdetr/rtdetr-l-seg.yaml")

bs = 2
num_gts_per_img = [3, 4]
total_gts = sum(num_gts_per_img)

gt_cls = torch.randint(0, 4, (total_gts,), device=model.device)
gt_bboxes = torch.rand(total_gts, 4, device=model.device)
gt_bboxes[:, 2:4] = gt_bboxes[:, 2:4] * 0.3 + 0.05
gt_groups = num_gts_per_img
imgs = torch.randn(bs, 3, 640, 640, device=model.device)

batch = {
    "im_file": ["fake.jpg"] * bs,
    "img": imgs,
    "cls": gt_cls,
    "bboxes": gt_bboxes,
    "gt_groups": gt_groups,
    "batch_idx": torch.cat([torch.full((n,), i) for i, n in enumerate(num_gts_per_img)]).to(model.device),
    "ori_shape": [(640, 640)] * bs,
    "resized_shape": [(640, 640)] * bs,
    "ratio_pad": [(1.0, 1.0)] * bs,
}

model.model = model.model.to(model.device)
model.model.train()

print("Forward pass...")
with torch.cuda.amp.autocast(enabled=False):
    loss, loss_items = model.model.loss(batch)

print(f"Total loss: {loss:.4f}")
loss_names = ["loss_giou", "loss_class", "loss_bbox", "loss_mask", "loss_dice"]
for name, val in zip(loss_names, loss_items):
    print(f"  {name}: {val:.4f}")
print("SMOKE TEST PASSED!")
