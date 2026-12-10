"""metrics.py

Efficient incremental metrics for classification and regression tasks.

Design principles
-----------------
- No per-batch GPU→CPU transfers of full prediction arrays.
  Running statistics are accumulated as GPU tensors and only transferred
  to CPU once at compute() time.
- loss scalars are extracted with .item() at update() time so the Python
  float accumulation never causes implicit device syncs.
- Distributed gathering uses dist.all_reduce on compact statistic tensors
  rather than all_gather_object (which pickle-serialises full pred arrays).
- sklearn is only used for the confusion matrix (classification) and for
  nothing in regression — all other metrics are computed from running sums.

Authors:
    Will Raftery

Date:
    21/09/2026
"""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist
from sklearn import metrics as skmetrics


# --------------------------------------------------------------------------- #
# Base
# --------------------------------------------------------------------------- #

class Metrics:
    """
    Base metrics class.

    Subclasses must implement:
        update(preds, targets, ...)  — accumulate per-batch statistics
        compute()                    — finalise and return a metrics dict
        reset()                      — clear all accumulators
    """

    def __init__(self, device, distributed: bool = False, is_main: bool = False):
        self.device      = device
        self.distributed = distributed
        self.is_main     = is_main
        self.reset()

    def _reduce_scalar(self, value: float) -> float:
        """
        All-reduce a single scalar across distributed processes.
        Returns the summed value on all ranks.
        """
        t = torch.tensor(value, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t.item()

    def _reduce_tensor(self, t: torch.Tensor) -> torch.Tensor:
        """
        All-reduce a tensor in-place across distributed processes.
        Returns the summed tensor (all ranks receive the result).
        """
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t

    def update(self, *args, **kwargs):
        raise NotImplementedError

    def compute(self):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

class ClassificationMetrics(Metrics):
    """
    Incremental classification metrics.

    Accumulates per-class TP, FP, FN counts on GPU as integer tensors.
    No per-batch CPU transfers of prediction arrays.

    Expects:
        preds:   (B, K) raw logits  or  (B,) class indices
        targets: (B,)   class indices
    """

    def __init__(self, device, distributed: bool = False, is_main: bool = False,
                 num_classes: int | None = None):
        self.num_classes = num_classes
        super().__init__(device, distributed, is_main)

    def reset(self):
        self.total_loss    = 0.0   # plain Python float — no GPU sync risk
        self.total_samples = 0

        # Lazily initialised once num_classes is known
        self._tp: torch.Tensor | None = None
        self._fp: torch.Tensor | None = None
        self._fn: torch.Tensor | None = None

        # Kept only for confusion matrix (small, end-of-epoch only)
        self._all_preds:   list[torch.Tensor] = []
        self._all_targets: list[torch.Tensor] = []

    def _init_counters(self, num_classes: int):
        self.num_classes = num_classes
        self._tp = torch.zeros(num_classes, dtype=torch.long, device=self.device)
        self._fp = torch.zeros(num_classes, dtype=torch.long, device=self.device)
        self._fn = torch.zeros(num_classes, dtype=torch.long, device=self.device)

    def update(self, preds: torch.Tensor, targets: torch.Tensor,
               loss=None, num_samples=None):
        """
        Args:
            preds:   (B, K) logits or (B,) class indices
            targets: (B,) class indices
            loss:    scalar tensor or float — extracted with .item() immediately
        """
        # Resolve class predictions — stays on GPU
        class_preds = preds.argmax(dim=1) if preds.dim() == 2 else preds
        class_preds = class_preds.long()
        targets     = targets.long()

        B = targets.size(0)
        K = preds.size(1) if preds.dim() == 2 else (self.num_classes or int(targets.max().item()) + 1)

        if self._tp is None:
            self._init_counters(K)

        # Per-class TP, FP, FN — all on GPU, no transfer
        for c in range(self.num_classes):
            pred_c   = class_preds == c
            target_c = targets     == c
            self._tp[c] += (pred_c & target_c).sum()
            self._fp[c] += (pred_c & ~target_c).sum()
            self._fn[c] += (~pred_c & target_c).sum()

        # Loss: .item() here — one intentional sync per batch, stores as float
        if loss is not None:
            samples = num_samples if num_samples is not None else B
            self.total_loss    += (loss.item() if isinstance(loss, torch.Tensor) else loss) * samples
            self.total_samples += samples

        # Accumulate class indices for confusion matrix only (cheap — int tensors)
        self._all_preds.append(class_preds.cpu())
        self._all_targets.append(targets.cpu())


    def compute(self) -> dict | None:
        tp = self._tp.clone()
        fp = self._fp.clone()
        fn = self._fn.clone()
        loss_sum    = self.total_loss
        sample_sum  = self.total_samples

        if self.distributed:
            tp = self._reduce_tensor(tp)
            fp = self._reduce_tensor(fp)
            fn = self._reduce_tensor(fn)
            loss_sum   = self._reduce_scalar(loss_sum)
            sample_sum = self._reduce_scalar(sample_sum)
            if not self.is_main:
                return None

        tp_np = tp.cpu().numpy()
        fp_np = fp.cpu().numpy()
        fn_np = fn.cpu().numpy()

        # Safely compute macro metrics using np.divide's where kwarg
        denom_prec = tp_np + fp_np
        prec_per_class = np.divide(
            tp_np, denom_prec, out=np.zeros_like(tp_np, dtype=float), where=denom_prec > 0
        )

        denom_rec = tp_np + fn_np
        recall_per_class = np.divide(
            tp_np, denom_rec, out=np.zeros_like(tp_np, dtype=float), where=denom_rec > 0
        )

        denom_f1 = prec_per_class + recall_per_class
        f1_per_class = np.divide(
            2 * prec_per_class * recall_per_class,
            denom_f1,
            out=np.zeros_like(prec_per_class, dtype=float),
            where=denom_f1 > 0,
        )

        # Macro precision, recall, F1 from aggregated counts
        # prec_per_class   = np.where(tp_np + fp_np > 0, tp_np / (tp_np + fp_np), 0.0)
        # recall_per_class = np.where(tp_np + fn_np > 0, tp_np / (tp_np + fn_np), 0.0)
        # f1_per_class     = np.where(
        #     prec_per_class + recall_per_class > 0,
        #     2 * prec_per_class * recall_per_class / (prec_per_class + recall_per_class),
        #     0.0,
        # )

        acc      = float(tp_np.sum()) / max(sample_sum, 1)
        prec     = float(prec_per_class.mean())
        recall   = float(recall_per_class.mean())
        f1       = float(f1_per_class.mean())
        avg_loss = loss_sum / sample_sum if sample_sum > 0 else 0.0

        # Confusion matrix — only computed at end of epoch on CPU
        all_preds   = torch.cat(self._all_preds).numpy()
        all_targets = torch.cat(self._all_targets).numpy()
        cm = skmetrics.confusion_matrix(all_targets, all_preds,
                                        labels=list(range(self.num_classes)))

        return {
            "loss":             avg_loss,
            "acc":              acc,
            "f1":               f1,
            "precision":        prec,
            "recall":           recall,
            "confusion_matrix": cm,
        }
    

# --------------------------------------------------------------------------- #
# Adversarial (classification + discriminator)
# --------------------------------------------------------------------------- #

class AdversarialMetrics(Metrics):
    """
    Incremental metrics for subject-adversarial classification tasks.

    Tracks two ClassificationMetrics instances internally:
        - task metrics  (gesture classification)
        - disc metrics  (subject discriminator)

    Expects update() to receive:
        preds:        (B, K_gesture) logits
        targets:      (B,)           gesture class indices
        disc_preds:   (B, K_subject) logits   (optional)
        disc_targets: (B,)           subject class indices (optional)
        loss:         combined scalar loss
        task_loss:    task scalar loss
        disc_loss:    discriminator scalar loss
    """

    def __init__(self, device, distributed: bool = False, is_main: bool = False,
                 num_classes: int | None = None, num_subjects: int | None = None):
        self.num_classes  = num_classes
        self.num_subjects = num_subjects
        super().__init__(device, distributed, is_main)

    def reset(self):
        self._task = ClassificationMetrics(self.device, self.distributed, self.is_main,
                                           num_classes=self.num_classes)
        self._disc = ClassificationMetrics(self.device, self.distributed, self.is_main,
                                           num_classes=self.num_subjects)

        self.total_loss      = 0.0
        self.total_task_loss = 0.0
        self.total_disc_loss = 0.0
        self.total_samples   = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor,
               disc_preds: torch.Tensor | None = None,
               disc_targets: torch.Tensor | None = None,
               loss=None, task_loss=None, disc_loss=None,
               num_samples=None):

        B = targets.size(0)
        samples = num_samples if num_samples is not None else B

        # Delegate to sub-trackers (they handle argmax internally)
        self._task.update(preds, targets, loss=None, num_samples=None)
        if disc_preds is not None and disc_targets is not None:
            self._disc.update(disc_preds, disc_targets, loss=None, num_samples=None)

        # Accumulate losses as plain floats — no GPU sync risk
        def _to_float(x):
            return x.item() if isinstance(x, torch.Tensor) else (x or 0.0)

        if loss is not None:
            self.total_loss      += _to_float(loss)      * samples
        if task_loss is not None:
            self.total_task_loss += _to_float(task_loss) * samples
        if disc_loss is not None:
            self.total_disc_loss += _to_float(disc_loss) * samples
        self.total_samples += samples

    def compute(self) -> dict | None:
        task_result = self._task.compute()
        disc_result = self._disc.compute()

        loss_sum    = self.total_loss
        task_sum    = self.total_task_loss
        disc_sum    = self.total_disc_loss
        sample_sum  = self.total_samples

        if self.distributed:
            loss_sum   = self._reduce_scalar(loss_sum)
            task_sum   = self._reduce_scalar(task_sum)
            disc_sum   = self._reduce_scalar(disc_sum)
            sample_sum = self._reduce_scalar(sample_sum)
            if not self.is_main:
                return None

        avg_loss      = loss_sum   / sample_sum if sample_sum > 0 else 0.0
        avg_task_loss = task_sum   / sample_sum if sample_sum > 0 else 0.0
        avg_disc_loss = disc_sum   / sample_sum if sample_sum > 0 else 0.0

        result = {
            "loss":             avg_loss,
            "task_loss":        avg_task_loss,
            "disc_loss":        avg_disc_loss,
            "acc":              task_result["acc"]       if task_result else None,
            "f1":               task_result["f1"]        if task_result else None,
            "precision":        task_result["precision"] if task_result else None,
            "recall":           task_result["recall"]    if task_result else None,
            "confusion_matrix": task_result["confusion_matrix"] if task_result else None,
            "disc_acc":         disc_result["acc"] if disc_result else None,
            "disc_f1":          disc_result["f1"]  if disc_result else None,
        }
        return result


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #

class RegressionMetrics(Metrics):
    """
    Incremental regression metrics for per-patch or per-window predictions.

    Accumulates the sufficient statistics for RMSE, MAE, Pearson r and R²
    as GPU tensors. No per-batch CPU transfers of prediction arrays.

    Expects:
        preds:   (B, N, J) or (B, J)
        targets: (B, N, J) or (B, J)
            B = batch, N = patches, J = output dims (joints / force channels)

    Reports:
        loss, rmse, mae, pearson_r, r2  (scalars, mean across joints)
        rmse_per_joint, mae_per_joint, pearson_r_per_joint, r2_per_joint  (J,)
    """

    def reset(self):
        self.total_loss    = 0.0
        self.total_samples = 0
        self._J: int | None = None

        # Sufficient statistics — all (J,) GPU tensors, lazily initialised
        self._n:      torch.Tensor | None = None   # sample count per joint
        self._sum_se: torch.Tensor | None = None   # Σ (pred - target)²  for RMSE
        self._sum_ae: torch.Tensor | None = None   # Σ |pred - target|   for MAE
        # Pearson r / R² running sums (Welford-style, single-pass)
        self._sum_t:  torch.Tensor | None = None   # Σ target
        self._sum_p:  torch.Tensor | None = None   # Σ pred
        self._sum_tt: torch.Tensor | None = None   # Σ target²
        self._sum_pp: torch.Tensor | None = None   # Σ pred²
        self._sum_tp: torch.Tensor | None = None   # Σ target * pred

    def _init_stats(self, J: int):
        self._J      = J
        zeros        = lambda: torch.zeros(J, dtype=torch.float64, device=self.device)
        self._n      = zeros()
        self._sum_se = zeros()
        self._sum_ae = zeros()
        self._sum_t  = zeros()
        self._sum_p  = zeros()
        self._sum_tt = zeros()
        self._sum_pp = zeros()
        self._sum_tp = zeros()

    def update(self, preds: torch.Tensor, targets: torch.Tensor,
               loss=None, num_samples=None):
        """
        Accumulate sufficient statistics on GPU. No CPU transfer.

        Args:
            preds:   (B, N, J) or (B, J)
            targets: (B, N, J) or (B, J)
            loss:    scalar tensor or float
        """
        # Flatten to (M, J) — stays on GPU
        if preds.dim() == 3:
            J = preds.size(2)
        else:
            J = preds.size(1)

        if self._J is None:
            self._init_stats(J)

        p = preds.reshape(-1, J).double()    # (M, J)
        t = targets.reshape(-1, J).double()  # (M, J)
        M = p.size(0)

        self._n      += M
        self._sum_se += ((p - t) ** 2).sum(dim=0)
        self._sum_ae += (p - t).abs().sum(dim=0)
        self._sum_t  += t.sum(dim=0)
        self._sum_p  += p.sum(dim=0)
        self._sum_tt += (t * t).sum(dim=0)
        self._sum_pp += (p * p).sum(dim=0)
        self._sum_tp += (t * p).sum(dim=0)

        B = targets.size(0)
        if loss is not None:
            samples = num_samples if num_samples is not None else B
            self.total_loss    += (loss.item() if isinstance(loss, torch.Tensor) else loss) * samples
            self.total_samples += samples

    def compute(self) -> dict | None:
        # Clone before reducing so we don't mutate accumulators
        stats = [self._n, self._sum_se, self._sum_ae,
                 self._sum_t, self._sum_p,
                 self._sum_tt, self._sum_pp, self._sum_tp]

        stats = [s.clone() for s in stats]
        n, sum_se, sum_ae, sum_t, sum_p, sum_tt, sum_pp, sum_tp = stats

        loss_sum   = self.total_loss
        sample_sum = self.total_samples

        if self.distributed:
            all_stats  = torch.stack(stats)           # (8, J)
            dist.all_reduce(all_stats, op=dist.ReduceOp.SUM)
            n, sum_se, sum_ae, sum_t, sum_p, sum_tt, sum_pp, sum_tp = all_stats

            loss_sum   = self._reduce_scalar(loss_sum)
            sample_sum = self._reduce_scalar(sample_sum)

            if not self.is_main:
                return None

        # Move to CPU numpy for final arithmetic
        n      = n.cpu().numpy()
        sum_se = sum_se.cpu().numpy()
        sum_ae = sum_ae.cpu().numpy()
        sum_t  = sum_t.cpu().numpy()
        sum_p  = sum_p.cpu().numpy()
        sum_tt = sum_tt.cpu().numpy()
        sum_pp = sum_pp.cpu().numpy()
        sum_tp = sum_tp.cpu().numpy()

        mean_t = sum_t / n
        mean_p = sum_p / n

        # RMSE
        rmse_per_joint = np.sqrt(sum_se / n)

        # MAE
        mae_per_joint = sum_ae / n

        # Pearson r  (single-pass formula)
        cov_tp  = sum_tp - n * mean_t * mean_p
        var_t   = sum_tt - n * mean_t ** 2
        var_p   = sum_pp - n * mean_p ** 2
        denom   = np.sqrt(np.maximum(var_t * var_p, 0.0))
        pearson_r_per_joint = np.where(denom > 1e-8, cov_tp / denom, 0.0)
        pearson_r_per_joint = np.clip(pearson_r_per_joint, -1.0, 1.0)

        # R²
        ss_res = sum_se                        # Σ (pred - target)²
        ss_tot = sum_tt - n * mean_t ** 2     # Σ (target - mean_target)²  =  var_t
        r2_per_joint = np.where(ss_tot > 1e-8, 1.0 - ss_res / ss_tot, 0.0)

        avg_loss = loss_sum / sample_sum if sample_sum > 0 else 0.0

        return {
            "loss":                  avg_loss,
            "rmse":                  float(rmse_per_joint.mean()),
            "mae":                   float(mae_per_joint.mean()),
            "pearson_r":             float(pearson_r_per_joint.mean()),
            "r2":                    float(r2_per_joint.mean()),
            "rmse_per_joint":        rmse_per_joint,
            "mae_per_joint":         mae_per_joint,
            "pearson_r_per_joint":   pearson_r_per_joint,
            "r2_per_joint":          r2_per_joint,
        }
