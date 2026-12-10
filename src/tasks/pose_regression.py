""" Module pose_regression_task.py

Task for finetuning a foundation model on a pose regression task

Usage:


Authors:
    Will Raftery

Date:
    18/06/2026
"""

from src.tasks.base_finetune import BaseFinetuneTask
from src.utils.metrics import RegressionMetrics
import torch
import logging
import torch.nn.functional as F


class PoseRegressionTask(BaseFinetuneTask):

    def __init__(self, cfg, device, distributed=False, is_main=False):
        super().__init__(cfg, device, distributed, is_main)

        self.target_field = cfg.task.target_field
        if self.target_field != "jntang":
            logging.warning(
                f"PoseRegressionTask expects target_field='jntang', but got '{self.target_field}'. Ensure the dataset returns joint angles under this key."
            )

        self.loss_fn = torch.nn.MSELoss()

        self.train_metrics = RegressionMetrics(device, distributed, is_main)
        self.val_metrics   = RegressionMetrics(device, distributed, is_main)
        self.test_metrics  = RegressionMetrics(device, distributed, is_main)

    def set_dataset_meta(self, dataset_meta: dict) -> None:
        super().set_dataset_meta(dataset_meta)

        stats = dataset_meta.get('modality_stats', {}).get('jntang')
        if stats is None:
            raise KeyError(
                "PoseRegressionTask requires 'jntang' modality stats in dataset_meta. "
                "Ensure the HDF5 file has a stats/jntang group with train_min and train_max."
            )

        self.target_min = stats['train_min'].to(self.device)  # (J,)
        self.target_max = stats['train_max'].to(self.device)  # (J,)
        logging.info(
            f"PoseRegressionTask: loaded joint angle normalisation stats from dataset_meta"
        )

    def _normalise_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """
        Normalise targets to [0, 1] using dataset-level min and max.
        """
        return (targets - self.target_min) / (self.target_max - self.target_min + 1e-6)

    
    def _prepare_targets(self, batch) -> torch.Tensor:
        """
        Per-window prediction of joint angles. Takes the final frame of the window as the target label for the whole window.
        """
        raw = batch[self.target_field].to(self.device)  # (B, T, J)
        normalised = self._normalise_targets(raw)  # (B, T, J)
        return normalised[:, -1, :]  # (B, J) — final frame of window


    def _compute_loss(self, preds, targets):
        return self.loss_fn(preds, targets)

    
    # def _resample_labels(self, labels: torch.Tensor, target_length: int) -> torch.Tensor:
    #     """
    #     Resample joint angle labels to match resampled EMG length.
    #     Uses linear interpolation — appropriate for smooth kinematic signals.

    #     Args:
    #         labels:        (T, J) or (B, T, J)
    #         target_length: target number of time samples

    #     Returns:
    #         resampled labels at target_length
    #     """
    #     if labels.ndim == 2:
    #         # (T, J) -> (1, J, T) for F.interpolate
    #         x = labels.T.unsqueeze(0)           # (1, J, T)
    #         x = F.interpolate(x, size=target_length, mode='linear', align_corners=False)
    #         return x.squeeze(0).T               # (target_length, J)

    #     elif labels.ndim == 3:
    #         # (B, T, J) -> (B, J, T) for F.interpolate
    #         x = labels.permute(0, 2, 1)         # (B, J, T)
    #         x = F.interpolate(x, size=target_length, mode='linear', align_corners=False)
    #         return x.permute(0, 2, 1)           # (B, target_length, J)

    #     else:
    #         raise ValueError(f"Expected 2D or 3D tensor, got {labels.ndim}D")




    # def _prepare_targets(self, batch) -> torch.Tensor:
    #     """
    #     Per-patch prediction of joint angles. Averages joint angles over each patch (in time) to produce a single label per patch.
    #     """
    #     raw = batch[self.target_field].to(self.device)  # (B, T, J)

    #     assert raw.ndim == 3, (
    #         f"Expected (B, T, J), got {raw.shape}. "
    #         f"Check '{self.target_field}' is returned as (B, T, J) by the dataset."
    #     )
    
    #     # Resample to match EMG length if necessary
    #     emg = batch["emg"].to(self.device)              # (B, C, T_emg)
    #     T_emg = emg.shape[2]
    #     T_label = raw.shape[1]

    #     # Resample timeseries labels to match EMG length if necessary
    #     if T_label != T_emg:
    #         raw = self._resample_labels(raw, target_length=T_emg)  # (B, T_emg, J)

    #     B, T, J = raw.shape
    #     patch_len = self.cfg.model.wrapper.patch_size
    #     N = T // patch_len

    #     assert N > 0, (
    #         f"patch_len ({patch_len}) > sequence length ({T}). "
    #         f"Check patch_size config."
    #     )

    #     raw = raw[:, :N * patch_len, :]
    #     # raw = raw.mean(dim=1).reshape(B, N, J)  # (B, J)
    #     raw = raw.reshape(B, N, patch_len, J).mean(dim=2)  # (B, N, J)
    #     return raw
    
