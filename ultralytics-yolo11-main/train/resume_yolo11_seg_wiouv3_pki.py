"""
 resume_yolo11_seg_wiouv3_pki.py — Resume PKI training from last.pt
"""
import sys, os, warnings
sys.path.insert(0, r'F:\bolt_detection_project\bolt_training_pack')

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    last_pt = r'F:\bolt_detection_project\bolt_training_pack\runs\train\bolt_yolo11s_seg_wiouv3_pki_aug_6402\weights\last.pt'

    model = YOLO(last_pt)
    model.train(resume=True)
