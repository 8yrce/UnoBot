"""
card_region_finder.py
    Splits a frame of the table into the pile, Uno Bot's hand, and other players' cards using traditional CV
Author: 8yrce
Created: 12/17/26
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# Update python path so this can import normally when run directly
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from src.dataclasses.card_detection import CardDetection
from src.dataclasses.sorted_card_detections import SortedCardDetections


class CardRegionFinder:
    """
    Finds card regions as bright blobs on a dark play surface, then labels each one by where it sits in the frame:
        hand  = touches the bottom edge (cards held / laid in front of the camera)
        pile  = touches no edge (the largest such blob, the card(s) in the middle of the table)
        other = touches the top / left / right edge (other players' cards at the edge of view)

    Assumes a dark play surface and a camera looking out over Uno Bot's hand toward the pile.
    """

    def __init__(self,
                 surface_maximum_value: int = 90,
                 minimum_region_area_fraction: float = 0.005,
                 edge_margin_pixels: int = 5):
        """
        PARAMS:
            surface_maximum_value: int = HSV brightness (0-255) at or below which a pixel counts as the play surface
            minimum_region_area_fraction: float = blobs smaller than this fraction of the frame are ignored as noise
            edge_margin_pixels: int = how close to a frame edge a blob must be to count as touching it
        """
        self.surface_maximum_value = surface_maximum_value
        self.minimum_region_area_fraction = minimum_region_area_fraction
        self.edge_margin_pixels = edge_margin_pixels

    def sort_card_detections(self, frame: np.ndarray, card_detections: list[CardDetection]) -> SortedCardDetections:
        """
        Sort one frame's detections into pile / hand / other by which card region each box center falls in.
        PARAMS:
            frame: np.ndarray = BGR frame the detections came from
            card_detections: list = CardDetection objects for this frame
        RETURNS:
            SortedCardDetections for this frame
        """
        pile_contour, hand_contours, other_contours = self._find_region_contours(frame)
        sorted_card_detections = SortedCardDetections(pile_card_corners=self._contour_corners(pile_contour))

        for card_detection in card_detections:
            x1, y1, x2, y2 = card_detection.bounding_box_xyxy
            box_center = (float(x1 + x2) / 2, float(y1 + y2) / 2)

            if pile_contour is not None and self._contour_contains_point(pile_contour, box_center):
                sorted_card_detections.pile_card_detections.append(card_detection)
            elif any(self._contour_contains_point(hand_contour, box_center) for hand_contour in hand_contours):
                sorted_card_detections.hand_card_detections.append(card_detection)
            else:
                sorted_card_detections.other_card_detections.append(card_detection)

        return sorted_card_detections

    def _find_region_contours(self, frame: np.ndarray) -> tuple:
        """
        RETURNS:
            (pile_contour or None, list of hand contours, list of other contours)
        """
        frame_height, frame_width = frame.shape[:2]

        # Cards = anything brighter than the dark play surface
        brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
        card_mask = (brightness > self.surface_maximum_value).astype(np.uint8) * 255
        # Close small gaps inside cards (dark art / outlines), then drop specks of surface texture
        card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(card_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum_region_area = self.minimum_region_area_fraction * frame_height * frame_width

        pile_candidate_contours, hand_contours, other_contours = [], [], []
        for contour in contours:
            if cv2.contourArea(contour) < minimum_region_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            touches_bottom = y + height >= frame_height - self.edge_margin_pixels
            touches_other_edge = (
                y <= self.edge_margin_pixels
                or x <= self.edge_margin_pixels
                or x + width >= frame_width - self.edge_margin_pixels
            )

            if touches_bottom:
                hand_contours.append(contour)
            elif touches_other_edge:
                other_contours.append(contour)
            else:
                pile_candidate_contours.append(contour)

        # The pile is the largest free-standing region; any smaller ones are treated as other cards
        pile_contour = None
        if pile_candidate_contours:
            pile_candidate_contours.sort(key=cv2.contourArea, reverse=True)
            pile_contour = pile_candidate_contours[0]
            other_contours.extend(pile_candidate_contours[1:])

        return pile_contour, hand_contours, other_contours

    @staticmethod
    def _contour_contains_point(contour: np.ndarray, point: tuple[float, float]) -> bool:
        # pointPolygonTest returns > 0 inside, 0 on the edge, < 0 outside
        return cv2.pointPolygonTest(contour, point, measureDist=False) >= 0

    @staticmethod
    def _contour_corners(contour: np.ndarray | None) -> np.ndarray | None:
        """Four (x, y) corners of a card outline: the simplified polygon if it has 4 points, else its tightest rotated box."""
        if contour is None:
            return None
        simplified_contour = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(simplified_contour) == 4:
            return simplified_contour.reshape(4, 2).astype(np.float32)
        return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)


if __name__ == "__main__":
    # Quick check: python src/cv/card_region_finder.py <image path>
    frame = cv2.imread(sys.argv[1])
    pile_contour, hand_contours, other_contours = CardRegionFinder()._find_region_contours(frame)
    debug_frame = frame.copy()
    if pile_contour is not None:
        cv2.drawContours(debug_frame, [pile_contour], -1, (0, 255, 0), 2)  # green = pile
    cv2.drawContours(debug_frame, hand_contours, -1, (255, 0, 0), 2)  # blue = hand
    cv2.drawContours(debug_frame, other_contours, -1, (0, 0, 255), 2)  # red = other
    cv2.imshow("card regions (green pile, blue hand, red other)", debug_frame)
    cv2.waitKey(0)
