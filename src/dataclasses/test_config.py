"""
test_config.py
    Settings for testing input Uno images
Author: 8yrce
Created: 12/9/26
"""

class TestConfig:
    # Where the best model (by validation loss) is saved
    model_directory: str = "src/training/models/rtdetr_v2_r18_uno_0"

    test_image_index_to_paths: dict = {
        0: "data/uno.v1i.coco/test/600341902_jpg.rf.ea839ba9f658438a8bd7b815df948fcf.jpg", # image_index: ""
        1: "data/uno.v1i.coco/test/243892032_jpg.rf.f95b8f68efc211f43b5fd6a28266296f.jpg",
        2: "data/test_play_images/test_play_image_0.png",
        3: "data/test_play_images/test_play_image_1.png",
    }
    test_image_index_to_card_to_color: dict = {
        0: {'5': ['yellow'], 'wild': ['wild'], 'skip': ['blue']}, # image_index: { card_name: ['<observed_colors>'], ... }
        1: {'wild': ['wild'], '9': ['yellow'], '0': ['green']},
        2: {'2': ['red'], '7': ['red'], 'reverse': ['blue'], 'wild_draw_4': ['wild']},
        3: {'7': ['red'], 'reverse': ['blue'], 'wild_draw_4': ['wild'], '2': ['green'], '9': ['blue']},
        }