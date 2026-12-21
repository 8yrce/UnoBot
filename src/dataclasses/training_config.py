"""
training_config.py
    Settings for training an RT-DETR model on the Uno dataset
Author: 8yrce
Created: 12/9/26
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # Folder with train / valid / test subfolders, each holding images + a COCO json
    data_directory: str = "data/uno.v1i.coco"
    annotation_file_name: str = "_annotations.coco.json"
    # Where the best model (by validation loss) is saved
    output_directory: str = "src/training/models/rtdetr_v2_r18_uno_1"
    pretrained_model_name: str = "PekingU/rtdetr_v2_r18vd"

    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    maximum_epochs: int = 100
    # Stop once validation loss hasn't improved for this many epochs
    early_stopping_patience: int = 10
    dataloader_worker_count: int = 4
