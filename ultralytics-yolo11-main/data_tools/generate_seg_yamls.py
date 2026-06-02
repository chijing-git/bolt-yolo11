#!/usr/bin/env python3
"""
Generate -seg variants for selected novel YOLO11 model YAMLs.
Converts: description line, last line Detect -> Segment
"""
import os
import shutil

MODEL_DIR = os.path.join(os.path.dirname(__file__), "ultralytics", "cfg", "models", "11")

# Target source files to convert
TARGETS = [
    # Mamba/SSM series
    "yolo11-C3k2-MambaOut.yaml",
    "yolo11-C3k2-MambaVision.yaml",
    "yolo11-C3k2-GroupMamba.yaml",
    "yolo11-C3k2-GroupMambaBlock.yaml",
    "yolo11-C3k2-MobileMamba.yaml",
    "yolo11-C3k2-EfficientVIM.yaml",
    "yolo11-C3k2-EfficientVIM-CGLU.yaml",
    # DCN series
    "yolo11-C3k2-DCNV4.yaml",
    "yolo11-C3k2-DCNV3.yaml",
    # KAN series
    "yolo11-C3k2-KAN.yaml",
    "yolo11-C3k2-DIMB-KAN.yaml",
    # Dynamic conv
    "yolo11-C3k2-DynamicConv.yaml",
    "yolo11-C3k2-DynamicFilter.yaml",
    "yolo11-C3k2-AKConv.yaml",
    # iRMB series
    "yolo11-C3k2-iRMB.yaml",
    "yolo11-C3k2-iRMB-Cascaded.yaml",
    "yolo11-C3k2-iRMB-DRB.yaml",
    "yolo11-C3k2-iRMB-SWC.yaml",
    # Others
    "yolo11-C2PSA-Mona.yaml",
    "yolo11-C3k2-PConv.yaml",
    "yolo11-C3k2-DySnakeConv.yaml",
    "yolo11-C3k2-fadc.yaml",
]

def convert_detect_to_seg(src_path: str, dst_path: str) -> bool:
    """Convert a detect YAML to seg variant."""
    if not os.path.exists(src_path):
        print(f"  [SKIP] Source not found: {src_path}")
        return False

    with open(src_path, "r", encoding="utf-8") as f:
        content = f.read()

    if "Segment" in content and "seg" in os.path.basename(src_path).lower():
        print(f"  [SKIP] Already a seg file: {src_path}")
        return False

    # Replace description line
    content = content.replace(
        "object detection model",
        "instance segmentation model"
    )

    # Replace last occurrence of Detect head with Segment head
    # Handle various formats:
    #   - [[16, 19, 22], 1, Detect, [nc]]  # standard
    #   - [[22, 25, 28], 1, Detect, [nc]]  # bifpn-style
    lines = content.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if "Detect" in line and "[nc]" in line and not line.strip().startswith("#"):
            # Replace Detect -> Segment and add seg args
            lines[i] = line.replace("Detect, [nc]", "Segment, [nc, 32, 256]")
            break
    content = "\n".join(lines)

    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  [OK] Generated: {dst_path}")
    return True


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    generated = 0
    skipped = 0

    for fname in TARGETS:
        src = os.path.join(MODEL_DIR, fname)
        # Output: yolo11-seg-{rest}.yaml
        # e.g. yolo11-C3k2-DCNV4.yaml -> yolo11-seg-C3k2-DCNV4.yaml
        stem = fname.replace("yolo11-", "")
        dst_name = f"yolo11-seg-{stem}"
        dst = os.path.join(MODEL_DIR, dst_name)

        if convert_detect_to_seg(src, dst):
            generated += 1
        else:
            skipped += 1

    print(f"\nDone. Generated: {generated}, Skipped: {skipped}")


if __name__ == "__main__":
    main()