"""
card_detection.py
    One card found by the detection model
Author: 8yrce
Created: 12/9/26
"""

from dataclasses import dataclass


@dataclass
class CardDetection:
    card_name: str  # human readable name, e.g. "skip" or "7"
    category_id: int  # raw model class id, matches the COCO category id
    confidence: float  # 0-1 score from the model
    bounding_box_xyxy: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels of the original image
    card_color: str # color of the card