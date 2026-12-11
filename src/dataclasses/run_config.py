"""
run_config.py
    Settings for running inference with our RT-DETR model on input Uno images
Author: 8yrce
Created: 12/9/26
"""

class RunConfig:
    # Where the best model (by validation loss) is saved
    model_directory: str = "src/ai/models/rtdetr_v2_r18_uno_0"

    example_image_path: str = "data/uno.v1i.coco/test/600341902_jpg.rf.ea839ba9f658438a8bd7b815df948fcf.jpg"
    example_image_card_and_color: list = [('5', 'yellow'), ('wild', 'wild'), ('skip', 'blue')]