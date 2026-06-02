# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch

from ultralytics.models.rtdetr.predict import RTDETRPredictor
from ultralytics.utils import ops


class RTDETRSegmentationPredictor(RTDETRPredictor):
    """RT-DETR instance segmentation predictor."""

    def postprocess(self, preds, img, orig_imgs):
        """Post-process RT-DETR-seg predictions with mask generation."""
        nd = preds[0].shape[-1]
        nc = self.model.model[-1].nc
        nm = nd - 4 - nc

        bboxes, scores, mask_coeffs = preds[0].split((4, nc, nm), dim=-1)
        bboxes = ops.xywh2xyxy(bboxes)
        proto = preds[1][5] if len(preds[1]) >= 6 else None

        results = []
        for i, (bbox, score, mc) in enumerate(zip(bboxes, scores, mask_coeffs)):
            score, cls = score.max(-1)
            conf_mask = score > self.args.conf
            bbox = bbox[conf_mask]
            score = score[conf_mask]
            cls = cls[conf_mask]
            mc = mc[conf_mask]

            idx = score.argsort(descending=True)
            bbox = bbox[idx]
            score = score[idx]
            cls = cls[idx]
            mc = mc[idx]

            if proto is not None and mc.shape[0] > 0:
                img_proto = proto[i] if proto.dim() == 4 else proto
                masks = torch.einsum("qn,nhw->qhw", mc, img_proto).sigmoid()
                masks = ops.process_mask(img_proto, masks[:, None],
                                         bbox * self.args.imgsz / max(orig_imgs[i].shape),
                                         shape=orig_imgs[i].shape[:2])[:, 0]
            else:
                masks = None

            results.append(
                self._wrap_result(img[i] if isinstance(img, torch.Tensor) else img,
                                  orig_imgs[i], bbox, score, cls, masks)
            )

        return results

    def _wrap_result(self, img, orig_img, bboxes, scores, classes, masks):
        """Wrap results in a dict-compatible format."""
        import numpy as np
        from ultralytics.engine.results import Results

        results = Results(
            orig_img=orig_img.cpu().numpy() if isinstance(orig_img, torch.Tensor) else np.array(orig_img),
            path=None,
            names=self.model.names,
            boxes=torch.cat([bboxes, scores[..., None], classes[..., None].float()], dim=-1)
            if len(bboxes) else torch.zeros((0, 6)),
            masks=masks,
        )
        return results
