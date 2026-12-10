""" Module participant_classification.py

Task for finetuning a foundation model on a participant classification task

Usage:


Authors:
    Will Raftery

Date:
    08/10/2026
"""

import logging

from src.tasks.base_finetune import BaseFinetuneTask
from src.utils.metrics import ClassificationMetrics
import torch



class ParticipantClassificationTask(BaseFinetuneTask):

    def __init__(self, cfg, device, distributed=False, is_main=False):
        super().__init__(cfg, device, distributed, is_main)

        self.loss_fn = torch.nn.CrossEntropyLoss()

        self.train_metrics = ClassificationMetrics(device, distributed, is_main)
        self.val_metrics   = ClassificationMetrics(device, distributed, is_main)
        self.test_metrics  = ClassificationMetrics(device, distributed, is_main)

        self.target_field = cfg.task.target_field
        if self.target_field != "participant_id":
            logging.warning(
                f"ParticipantClassificationTask expects target_field to be 'participant_id', "
                f"but got '{self.target_field}'. Ensure this is intentional."
            )


    def _prepare_targets(self, batch) -> torch.Tensor:
        targets = batch[self.target_field].to(self.device)  # (B,)
        targets = self.subject_id_mapping.get(targets.item(), -1)
        return torch.tensor(targets, dtype=torch.long, device=self.device)  # (B,)

    def _compute_loss(self, preds, targets):
        return self.loss_fn(preds, targets)


    def set_dataset_meta(self, dataset_meta: dict) -> None:
        super().set_dataset_meta(dataset_meta)

        train_subject_ids = dataset_meta.get('train_subject_ids')
        if not train_subject_ids:
            raise KeyError(
                "ParticipantClassificationTask requires 'train_subject_ids' in "
                "dataset_meta. Ensure the dataset provides this list."
            )

        val_subject_ids = dataset_meta.get('val_subject_ids', [])
        test_subject_ids = dataset_meta.get('test_subject_ids', [])

        # get subject in test set but not in train set
        unseen_subjects = set(val_subject_ids + test_subject_ids) - set(train_subject_ids)
        if unseen_subjects:
            logging.warning(f"The following subjects are in the test or validation sets but not in the training set: {unseen_subjects}")    

        # Convert string id's to integers if necessary
        train_subject_ids = [int(sid.replace("sub-", "")) for sid in train_subject_ids]


        sorted_ids = sorted(train_subject_ids)
        self.subject_id_mapping = {subj: idx for idx, subj in enumerate(sorted_ids)}
        self.num_subjects = len(sorted_ids)

        logging.info(
            f"Subject reindex map built from dataset_meta: "
            f"{self.subject_id_mapping}  ({self.num_subjects} subjects)"
        )