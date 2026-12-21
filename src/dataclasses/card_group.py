"""
card_group.py
    One group of cards on the table ( a hand, the pile, another player's cards ) found by CardRegionFinder
Author: 8yrce
Created: 12/17/26
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.dataclasses.card_detection import CardDetection


@dataclass
class CardGroup:
    bounding_box_xyxy: tuple[int, int, int, int]  # (x1, y1, x2, y2) around the whole group, in frame pixels
    contour: np.ndarray | None = None  # outline from the play surface mask, None when grouped from detections only
    card_detections: list[CardDetection] = field(default_factory=list)

    @property
    def area(self) -> float:
        if self.contour is not None:
            return cv2.contourArea(self.contour)
        x1, y1, x2, y2 = self.bounding_box_xyxy
        return float((x2 - x1) * (y2 - y1))
