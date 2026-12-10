"""
run_config.py
    Settings for running inference with our RT-DETR model on input Uno images
Author: 8yrce
Created: 12/9/26
"""

from dataclasses import dataclass

@dataclass
class RunConfig:
    # Where the best model (by validation loss) is saved
    model_directory: str = "src/ai/models/rtdetr_v2_r18_uno_0"
