"""Validate 3 models and compare."""
import sys, os, warnings, logging
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.ERROR)
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')
import builtins
_orig_print = builtins.print
def _quiet(*a, **k): pass

from ultralytics import YOLO

models = {
    'CIoU (baseline)':     r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_baseline_aug_640\weights\best.pt',
    'WIoU v3':             r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_aug_640\weights\best.pt',
    'WIoU+Boundary 0.1':   r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_boundary_lambda0.1_aug_640\weights\best.pt',
}

results = {}
for name, path in models.items():
    model = YOLO(path)
    r = model.val(
        data=r'F:\bolt_detection_project\bolt_training_pack\yaml_configs\dataset_seg_path_aug.yaml',
        task='segment', split='val', verbose=False, plots=False
    )
    results[name] = r

builtins.print = _orig_print
print("\n" + "=" * 80)
print("  Three-way Validation Comparison (Best Epoch per Model)")
print("=" * 80)
print(f"{'Model':<25s} | {'Box mAP50':>10s} {'Box mAP50-95':>12s} | {'Mask mAP50':>10s} {'Mask mAP50-95':>12s}")
print("-" * 80)
for name, r in results.items():
    bx, mk = r.box, r.mask
    print(f"{name:<25s} | {bx.map50:>10.4f} {bx.map:>12.4f} | {mk.map50:>10.4f} {mk.map:>12.4f}")
print("=" * 80)

# Delta vs CIoU baseline
base = results['CIoU (baseline)']
for name, r in results.items():
    if name == 'CIoU (baseline)':
        continue
    d_box = r.box.map50 - base.box.map50
    d_mask = r.mask.map50 - base.mask.map50
    print(f"  {name} vs CIoU: Box mAP50 {d_box:+.4f}, Mask mAP50 {d_mask:+.4f}")
print()
