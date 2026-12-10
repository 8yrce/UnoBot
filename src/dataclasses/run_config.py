"""
run_config.py
    Settings for running inference with our RT-DETR model on input Uno images
Author: 8yrce
Created: 12/9/26
"""

from dataclasses import dataclass
from src.ai.model_output_to_name import model_output_to_name

@dataclass
class RunConfig:
    # Where the best model (by validation loss) is saved
    output_directory: str = "src/ai/models/rtdetr_v2_r18_uno"
    pretrained_model_name: str = "PekingU/rtdetr_v2_r18vd"

    # Ouput decoder
    output_decoder: dict = model_output_to_name