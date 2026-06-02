# Ultralytics YOLO 🚀, AGPL-3.0 license

from copy import copy

import torch

from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRSegmentationModel
from ultralytics.utils import RANK, colorstr
from ultralytics.utils.plotting import plot_images

from .val import RTDETRSegmentationValidator


class RTDETRSegmentationTrainer(RTDETRTrainer):
    """RT-DETR instance segmentation trainer."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RTDETRSegmentationModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = "giou_loss", "cls_loss", "l1_loss", "mask_loss", "dice_loss"
        return RTDETRSegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args)
        )

    def plot_training_samples(self, batch, ni):
        plot_images(
            batch["img"],
            batch["batch_idx"],
            batch["cls"].squeeze(-1),
            batch["bboxes"],
            masks=batch.get("masks"),
            paths=batch["im_file"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )
