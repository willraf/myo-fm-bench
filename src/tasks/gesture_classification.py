""" Module gesture_classification.py

Task for finetuning a foundation model on a gesture classification task

Usage:


Authors:
    Will Raftery

Date:
    03/11/2026
"""

from src.tasks.finetune_classification import FinetuneClassificationTask

class GestureClassificationTask(FinetuneClassificationTask):
    
    def __init__(self, cfg, device, distributed=False, is_main=False):
        super().__init__(cfg, device, distributed, is_main)

        assert self.target_field == "gesture_id"