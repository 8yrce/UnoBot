"""
sorted_card_detections.py
    Card detections from one frame, split by where they are on the table
Author: 8yrce
Created: 12/17/26
"""

from dataclasses import dataclass, field

import numpy as np

from src.dataclasses.card_detection import CardDetection


@dataclass
class SortedCardDetections:
    pile_card_detections: list[CardDetection] = field(default_factory=list)  # the played / discard pile
    hand_card_detections: list[CardDetection] = field(default_factory=list)  # Uno Bot's own hand
    other_card_detections: list[CardDetection] = field(default_factory=list)  # other players' cards, or not on any card region
    # Four (x, y) corners of the pile card outline, or None if no pile was found.
    # Handy for a perspective warp when the model misses the pile card.
    pile_card_corners: np.ndarray | None = None
