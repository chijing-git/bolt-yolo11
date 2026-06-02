# Ultralytics YOLO 🚀, AGPL-3.0 license

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.models.rtdetr.val import RTDETRDataset, RTDETRValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.metrics import SegmentMetrics, box_iou, mask_iou
from ultralytics.utils.plotting import output_to_target, plot_images


class RTDETRSegmentationValidator(RTDETRValidator):
    """RT-DETR instance segmentation validator."""

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        super().__init__(dataloader, save_dir, pbar, args, _callbacks)
        self.args.task = "segment"
        self.metrics = SegmentMetrics(save_dir=self.save_dir, on_plot=self.on_plot)
        self.plot_masks = None
        self.process = None

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        batch["masks"] = batch["masks"].to(self.device).float()
        return batch

    def init_metrics(self, model):
        super().init_metrics(model)
        self.plot_masks = []
        self.process = ops.process_mask
        self.stats = dict(
            tp_m=[], tp=[], conf=[], pred_cls=[], target_cls=[], target_img=[]
        )

    def postprocess(self, preds):
        """Post-process RT-DETR-seg predictions: split boxes/scores/masks, return with proto."""
        if not isinstance(preds, (list, tuple)):
            preds = [preds, None]

        bs, _, nd = preds[0].shape
        nc = self.nc
        nm = nd - 4 - nc  # mask coefficients = total dims - 4 (bbox) - nc (scores)
        bboxes, scores, mask_coeffs = preds[0].split((4, nc, nm), dim=-1)
        bboxes *= self.args.imgsz
        proto = preds[1][5] if len(preds[1]) >= 6 and preds[1][5] is not None else None

        outputs = [torch.zeros((0, 6 + nm), device=bboxes.device)] * bs
        for i, bbox in enumerate(bboxes):
            bbox = ops.xywh2xyxy(bbox)
            score, cls = scores[i].max(-1)
            mc = mask_coeffs[i]  # (300, nm)
            pred = torch.cat([bbox, score[..., None], cls[..., None], mc], dim=-1)
            pred = pred[score.argsort(descending=True)]
            outputs[i] = pred

        return outputs, proto

    def _prepare_batch(self, si, batch):
        prepared_batch = super()._prepare_batch(si, batch)
        midx = [si] if self.args.overlap_mask else batch["batch_idx"] == si
        prepared_batch["masks"] = batch["masks"][midx]
        return prepared_batch

    def _prepare_pred(self, pred, pbatch, proto):
        predn = super()._prepare_pred(pred[:, :6], pbatch)
        if proto is not None and pred.shape[1] > 6:
            mask_coeffs = pred[:, 6:]  # (n, nm)
            nm = mask_coeffs.shape[1]
            # mask = sigmoid(mask_coeffs @ proto)
            pred_masks = torch.einsum("qn,nhw->qhw", mask_coeffs, proto)
            pred_masks = self.process(proto, pred_masks.unsqueeze(1), predn[:, :4], shape=pbatch["imgsz"])[:, 0]
        else:
            pred_masks = torch.zeros((len(predn), pbatch["imgsz"][0], pbatch["imgsz"][1]),
                                     device=predn.device)
        return predn, pred_masks

    def update_metrics(self, preds, batch):
        """Update metrics with segmentation results."""
        for si, pred in enumerate(preds[0]):
            self.seen += 1
            npr = len(pred)
            stat = dict(
                conf=torch.zeros(0, device=self.device),
                pred_cls=torch.zeros(0, device=self.device),
                tp=torch.zeros(npr, self.niou, dtype=torch.bool, device=self.device),
                tp_m=torch.zeros(npr, self.niou, dtype=torch.bool, device=self.device),
            )
            pbatch = self._prepare_batch(si, batch)
            cls, bbox = pbatch.pop("cls"), pbatch.pop("bbox")
            nl = len(cls)
            stat["target_cls"] = cls
            stat["target_img"] = cls.unique()
            if npr == 0:
                if nl:
                    for k in self.stats.keys():
                        self.stats[k].append(stat[k])
                continue

            gt_masks = pbatch.pop("masks")
            proto = preds[1][si] if isinstance(preds[1], list) else preds[1]
            if self.args.single_cls:
                pred[:, 5] = 0
            predn, pred_masks = self._prepare_pred(pred, pbatch, proto)
            stat["conf"] = predn[:, 4]
            stat["pred_cls"] = predn[:, 5]

            if nl:
                stat["tp"] = self._process_batch(predn, bbox, cls)
                stat["tp_m"] = self._process_batch(
                    predn, bbox, cls, pred_masks, gt_masks, self.args.overlap_mask, masks=True
                )

            for k in self.stats.keys():
                self.stats[k].append(stat[k])

            pred_masks = torch.as_tensor(pred_masks, dtype=torch.uint8)
            if self.args.plots and self.batch_i < 3:
                self.plot_masks.append(pred_masks[:15].cpu())

    def _process_batch(self, detections, gt_bboxes, gt_cls, pred_masks=None, gt_masks=None, overlap=False, masks=False):
        if masks:
            if overlap:
                nl = len(gt_cls)
                index = torch.arange(nl, device=gt_masks.device).view(nl, 1, 1) + 1
                gt_masks = gt_masks.repeat(nl, 1, 1)
                gt_masks = torch.where(gt_masks == index, 1.0, 0.0)
            if gt_masks.shape[1:] != pred_masks.shape[1:]:
                gt_masks = F.interpolate(gt_masks[None], pred_masks.shape[1:], mode="bilinear", align_corners=False)[0]
                gt_masks = gt_masks.gt_(0.5)
            iou = mask_iou(gt_masks.view(gt_masks.shape[0], -1), pred_masks.view(pred_masks.shape[0], -1))
        else:
            iou = box_iou(gt_bboxes, detections[:, :4])

        return self.match_predictions(detections[:, 5], gt_cls, iou)

    def get_desc(self):
        headers = self._display_headers()
        return ("%22s" + "%11s" * (2 + len(headers))) % ("Class", "Images", "Instances", *headers)

    def _display_headers(self):
        return (
            "Box(P", "R", "mAP50", "mAP75", "mAP50-95)",
            "Mask(P", "R", "mAP50", "mAP75", "mAP50-95)",
        )

    def _display_mean_results(self):
        return (
            self.metrics.box.mp, self.metrics.box.mr,
            self.metrics.box.map50, self.metrics.box.map75, self.metrics.box.map,
            self.metrics.seg.mp, self.metrics.seg.mr,
            self.metrics.seg.map50, self.metrics.seg.map75, self.metrics.seg.map,
        )

    def _display_class_result(self, i):
        box_p, box_r, box_ap50, box_ap50_95 = self.metrics.box.class_result(i)
        mask_p, mask_r, mask_ap50, mask_ap50_95 = self.metrics.seg.class_result(i)
        return (
            box_p, box_r, box_ap50, self.metrics.box.all_ap[i, 5], box_ap50_95,
            mask_p, mask_r, mask_ap50, self.metrics.seg.all_ap[i, 5], mask_ap50_95,
        )

    def finalize_metrics(self, *args, **kwargs):
        self.metrics.speed = self.speed
        self.metrics.confusion_matrix = self.confusion_matrix

    def plot_val_samples(self, batch, ni):
        plot_images(
            batch["img"], batch["batch_idx"], batch["cls"].squeeze(-1), batch["bboxes"],
            masks=batch["masks"], paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_labels.jpg",
            names=self.names, on_plot=self.on_plot,
        )

    def plot_predictions(self, batch, preds, ni):
        plot_images(
            batch["img"],
            *output_to_target(preds[0], max_det=15),
            torch.cat(self.plot_masks, dim=0) if len(self.plot_masks) else self.plot_masks,
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_pred.jpg",
            names=self.names, on_plot=self.on_plot,
        )
        self.plot_masks.clear()

    def eval_json(self, stats):
        if self.args.save_json and self.is_coco and len(self.jdict):
            anno_json = self.data["path"] / "annotations/instances_val2017.json"
            pred_json = self.save_dir / "predictions.json"
            LOGGER.info(f"\nEvaluating pycocotools mAP using {pred_json} and {anno_json}...")
            try:
                from ultralytics.utils.checks import check_requirements
                check_requirements("pycocotools>=2.0.6")
                from pycocotools.coco import COCO
                from pycocotools.cocoeval import COCOeval

                for x in anno_json, pred_json:
                    assert x.is_file(), f"{x} file not found"
                anno = COCO(str(anno_json))
                pred = anno.loadRes(str(pred_json))
                for i, eval in enumerate([COCOeval(anno, pred, "bbox"), COCOeval(anno, pred, "segm")]):
                    if self.is_coco:
                        eval.params.imgIds = [int(Path(x).stem) for x in self.dataloader.dataset.im_files]
                    eval.evaluate()
                    eval.accumulate()
                    eval.summarize()
                    idx = i * 4 + 2
                    stats[self.metrics.keys[idx + 1]], stats[self.metrics.keys[idx]] = eval.stats[:2]
            except Exception as e:
                LOGGER.warning(f"pycocotools unable to run: {e}")
        return stats
