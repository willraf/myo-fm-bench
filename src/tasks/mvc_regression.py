""" Module finetune_regression_task.py

Task for finetuning a foundation model on a regression task

Usage:


Authors:
    Will Raftery

Date:
    18/06/2026
"""
""" finetune_regression_task.py """

from src.tasks.base_finetune import BaseFinetuneTask
from src.utils.metrics import RegressionMetrics
import torch
import logging
import torch.nn.functional as F


class MVCRegressionTask(BaseFinetuneTask):

    def __init__(self, cfg, device, distributed=False, is_main=False):
        super().__init__(cfg, device, distributed, is_main)

        self.target_field = cfg.task.target_field
        if self.target_field != "force":
            logging.warning(
                f"MVCRegressionTask expects target_field='force', but got '{self.target_field}'. Ensure the dataset returns force values under this key."
            )
        self.loss_fn = torch.nn.MSELoss()

        self.train_metrics = RegressionMetrics(device, distributed, is_main)
        self.val_metrics   = RegressionMetrics(device, distributed, is_main)
        self.test_metrics  = RegressionMetrics(device, distributed, is_main)


    def set_dataset_meta(self, dataset_meta: dict) -> None:
        # MVC regression uses forcecal data rather than training statistics to noralise
        return

    def _normalise_targets(self, targets: torch.Tensor, forcecal_min: torch.Tensor, forcecal_max: torch.Tensor) -> torch.Tensor:
        """
        Normalise targets to [0, 1] using dataset-level min and max.

        Args:
            targets (torch.Tensor): Shape (B, T, J) The target force values 
            forcecal_min (torch.Tensor): Shape (B, J) The minimum force values for each joint
            forcecal_max (torch.Tensor): Shape (B, J) The maximum force values for
        """
        forcecal_min = forcecal_min.unsqueeze(1)  # (B, 1, J)
        forcecal_max = forcecal_max.unsqueeze(1)  # (B, 1, J)
        return (targets - forcecal_min) / (forcecal_max - forcecal_min + 1e-6)

    def _prepare_targets(self, batch) -> torch.Tensor:
        """
        Prepare targets for training.
        Per-window prediction of joint angles. Takes the final frame of the window as the target label for the whole window.
        """
        force = batch[self.target_field].to(self.device)  # (B, T, J)
        forcecal_min = batch['forcecal_min'].to(self.device)  # (B, J)
        forcecal_max = batch['forcecal_max'].to(self.device)  # (B, J)

        norm_force = self._normalise_targets(force, forcecal_min, forcecal_max)  # (B, T, J)
        return norm_force.mean(dim=1)      # Just return the mean force value across the window

    def _compute_loss(self, preds, targets):
        return self.loss_fn(preds, targets)