import torch
import torch.nn as nn
from ultralytics.utils.metrics import bbox_iou

class CustomBboxLoss(nn.Module):
    def __init__(self, reg_max=16, use_wiou_v3=True):
        super().__init__()
        self.use_wiou_v3 = use_wiou_v3
        self.iou_mean = 1.0  # 状态变量

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, mpdiou_hw=None):
        if self.use_wiou_v3:
            # 实现 WIoU v3 计算
            wiou_loss, iou, self.iou_mean = self.wiou_v3_calc(pred_bboxes[fg_mask], target_bboxes[fg_mask], self.iou_mean)
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            loss_iou = (wiou_loss * weight).sum() / target_scores_sum
            return loss_iou, torch.tensor(0.0).to(pred_bboxes.device) # 返回 loss_iou, loss_dfl
        else:
            # 默认 CIoU 计算逻辑 (保持原样)
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
            return loss_iou, torch.tensor(0.0).to(pred_bboxes.device)

    @staticmethod
    def wiou_v3_calc(pred, target, iou_mean, momentum=0.99, alpha=1.9, delta=3.0):
        # 核心数学逻辑实现
        iou = bbox_iou(pred, target, xywh=False, CIoU=False).clamp(min=1e-7)
        L_IoU = 1.0 - iou
        # 计算 WIoU 的 R项
        pred_cx, pred_cy = (pred[..., 0] + pred[..., 2]) / 2, (pred[..., 1] + pred[..., 3]) / 2
        target_cx, target_cy = (target[..., 0] + target[..., 2]) / 2, (target[..., 1] + target[..., 3]) / 2
        target_w, target_h = target[..., 2] - target[..., 0], target[..., 3] - target[..., 1]
        dist_sq = (pred_cx - target_cx)**2 + (pred_cy - target_cy)**2
        norm = target_w**2 + target_h**2 + 1e-7
        R_WIoU = torch.exp(dist_sq / norm)
        
        with torch.no_grad():
            new_iou_mean = momentum * iou_mean + (1.0 - momentum) * L_IoU.mean().item()
            beta = L_IoU / max(new_iou_mean, 1e-7)
            r = beta / (delta * torch.pow(alpha, beta - delta))
        return (r.detach() * R_WIoU * L_IoU), iou, new_iou_mean