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
from src.dataclasses.card_group import CardGroup
from src.dataclasses.sorted_card_detections import SortedCardDetections


class CardRegionFinder:
    """
    Groups the cards in a frame, then decides which group is the hand, the pile, or someone else's.

    Grouping:
        1. Preferred: cards are bright blobs on a dark play surface, so each blob is one group (this also finds
           the pile when the model misses it).
        2. Fallback: if the surface isn't dark (the mask covers most of the frame, a blob spans 3+ frame edges, or a
           blob is ragged rather than card-shaped), group the model's detections by how close together they are.

    Roles:
        other = cut off by the top / left / right edge (and not the bottom), e.g. other players' cards
        hand  = of the remaining groups, the one reaching lowest in the frame (closest to Uno Bot's camera)
        pile  = the largest remaining group after the hand; any further groups are other
    A frame with a single group is treated as just the hand.
    """

    def __init__(self,
                 surface_maximum_value: int = 90,
                 minimum_region_area_fraction: float = 0.005,
                 edge_margin_pixels: int = 5,
                 maximum_card_area_fraction: float = 0.5,
                 minimum_group_solidity: float = 0.85,
                 detection_grouping_distance_factor: float = 4.0):
        """
        PARAMS:
            surface_maximum_value: int = HSV brightness (0-255) at or below which a pixel counts as the play surface
            minimum_region_area_fraction: float = blobs smaller than this fraction of the frame are ignored as noise
            edge_margin_pixels: int = how close to a frame edge a group must be to count as touching it
            maximum_card_area_fraction: float = if "card" pixels cover more of the frame than this, the surface isn't
                dark enough to trust and detections are grouped by distance instead
            minimum_group_solidity: float = if any blob is less solid than this ( area / convex hull area ), it's
                background texture, not cards, so the mask isn't trusted ( measured: play images >= 0.91 )
            detection_grouping_distance_factor: float = in the fallback, two detections are grouped when their centers
                are within this many box sizes of each other
        """
        self.surface_maximum_value = surface_maximum_value
        self.minimum_region_area_fraction = minimum_region_area_fraction
        self.edge_margin_pixels = edge_margin_pixels
        self.maximum_card_area_fraction = maximum_card_area_fraction
        self.minimum_group_solidity = minimum_group_solidity
        self.detection_grouping_distance_factor = detection_grouping_distance_factor

    def sort_card_detections(self, frame: np.ndarray, card_detections: list[CardDetection]) -> SortedCardDetections:
        """
        Sort one frame's detections into pile / hand / other.
        PARAMS:
            frame: np.ndarray = BGR frame the detections came from
            card_detections: list = CardDetection objects for this frame
        RETURNS:
            SortedCardDetections for this frame
        """
        card_groups = self._find_card_groups_from_surface(frame)

        detections_outside_groups = []
        if card_groups is None:
            card_groups = self._group_card_detections_by_distance(card_detections)
        else:
            for card_detection in card_detections:
                containing_group = self._find_group_containing_detection(card_groups, card_detection)
                if containing_group is None:
                    detections_outside_groups.append(card_detection)
                else:
                    containing_group.card_detections.append(card_detection)

        frame_height, frame_width = frame.shape[:2]
        return self._assign_group_roles(card_groups, detections_outside_groups, frame_width, frame_height)

    def find_card_groups(self, frame: np.ndarray, card_detections: list[CardDetection]) -> list[CardGroup]:
        """Card groups for a frame ( for debug drawing ), using the same surface-or-fallback logic as sorting."""
        card_groups = self._find_card_groups_from_surface(frame)
        return card_groups if card_groups is not None else self._group_card_detections_by_distance(card_detections)

    def _find_card_groups_from_surface(self, frame: np.ndarray) -> list[CardGroup] | None:
        """
        One CardGroup per bright blob on the dark play surface.
        RETURNS:
            list of CardGroup, or None if the surface isn't dark enough for the mask to be trusted
        """
        frame_height, frame_width = frame.shape[:2]

        # Cards = anything brighter than the dark play surface
        brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
        card_mask = (brightness > self.surface_maximum_value).astype(np.uint8) * 255
        # Close small gaps inside cards (dark art / outlines), then drop specks of surface texture
        card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        # A bright background makes most of the frame look like "card"
        if np.count_nonzero(card_mask) / card_mask.size > self.maximum_card_area_fraction:
            return None

        contours, _ = cv2.findContours(card_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum_region_area = self.minimum_region_area_fraction * frame_height * frame_width

        card_groups = []
        for contour in contours:
            if cv2.contourArea(contour) < minimum_region_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            card_group = CardGroup(bounding_box_xyxy=(x, y, x + width, y + height), contour=contour)

            # A real group of cards doesn't wrap around 3+ sides of the frame; background leaking into the mask does
            if sum(self._touched_frame_edges(card_group, frame_width, frame_height).values()) >= 3:
                return None
            # Cards and fans of cards are compact shapes; bright background texture leaking in is ragged
            if self._solidity(contour) < self.minimum_group_solidity:
                return None
            card_groups.append(card_group)

        return card_groups

    def _group_card_detections_by_distance(self, card_detections: list[CardDetection]) -> list[CardGroup]:
        """Fallback grouping: detections whose centers are close together ( relative to box size ) form one group."""
        detection_count = len(card_detections)
        box_centers = []
        box_sizes = []
        for card_detection in card_detections:
            x1, y1, x2, y2 = card_detection.bounding_box_xyxy
            box_centers.append(np.array([(x1 + x2) / 2, (y1 + y2) / 2]))
            box_sizes.append(max(x2 - x1, y2 - y1))

        # Union-find: every detection starts in its own group, close pairs get merged
        group_parent = list(range(detection_count))

        def find_group_root(index: int) -> int:
            while group_parent[index] != index:
                group_parent[index] = group_parent[group_parent[index]]
                index = group_parent[index]
            return index

        for first_index in range(detection_count):
            for second_index in range(first_index + 1, detection_count):
                grouping_distance = self.detection_grouping_distance_factor * max(box_sizes[first_index], box_sizes[second_index])
                if np.linalg.norm(box_centers[first_index] - box_centers[second_index]) <= grouping_distance:
                    group_parent[find_group_root(first_index)] = find_group_root(second_index)

        root_index_to_card_detections = {}
        for detection_index, card_detection in enumerate(card_detections):
            root_index_to_card_detections.setdefault(find_group_root(detection_index), []).append(card_detection)

        card_groups = []
        for grouped_detections in root_index_to_card_detections.values():
            boxes = np.array([card_detection.bounding_box_xyxy for card_detection in grouped_detections])
            group_box = (int(boxes[:, 0].min()), int(boxes[:, 1].min()), int(boxes[:, 2].max()), int(boxes[:, 3].max()))
            card_groups.append(CardGroup(bounding_box_xyxy=group_box, card_detections=grouped_detections))
        return card_groups

    def _assign_group_roles(self, card_groups: list[CardGroup], detections_outside_groups: list[CardDetection],
                            frame_width: int, frame_height: int) -> SortedCardDetections:
        sorted_card_detections = SortedCardDetections(other_card_detections=list(detections_outside_groups))

        # Groups cut off by the top / left / right edge ( but not the bottom ) belong to other players
        candidate_groups = []
        for card_group in card_groups:
            touched_frame_edges = self._touched_frame_edges(card_group, frame_width, frame_height)
            touches_side_or_top = touched_frame_edges["top"] or touched_frame_edges["left"] or touched_frame_edges["right"]
            if touches_side_or_top and not touched_frame_edges["bottom"]:
                sorted_card_detections.other_card_detections.extend(card_group.card_detections)
            else:
                candidate_groups.append(card_group)

        if not candidate_groups:
            return sorted_card_detections

        # Hand = reaches lowest in the frame ( closest to the camera )
        hand_group = max(candidate_groups, key=lambda card_group: card_group.bounding_box_xyxy[3])
        sorted_card_detections.hand_card_detections.extend(hand_group.card_detections)
        remaining_groups = [card_group for card_group in candidate_groups if card_group is not hand_group]

        # Pile = largest of the rest, anything else is other
        if remaining_groups:
            remaining_groups.sort(key=lambda card_group: card_group.area, reverse=True)
            pile_group = remaining_groups[0]
            sorted_card_detections.pile_card_detections.extend(pile_group.card_detections)
            sorted_card_detections.pile_card_corners = self._contour_corners(pile_group.contour)
            for other_group in remaining_groups[1:]:
                sorted_card_detections.other_card_detections.extend(other_group.card_detections)

        return sorted_card_detections

    def _touched_frame_edges(self, card_group: CardGroup, frame_width: int, frame_height: int) -> dict:
        x1, y1, x2, y2 = card_group.bounding_box_xyxy
        return {
            "top": y1 <= self.edge_margin_pixels,
            "bottom": y2 >= frame_height - self.edge_margin_pixels,
            "left": x1 <= self.edge_margin_pixels,
            "right": x2 >= frame_width - self.edge_margin_pixels,
        }

    @staticmethod
    def _solidity(contour: np.ndarray) -> float:
        """Area of the shape divided by the area of its convex hull: ~1 for compact shapes, lower for ragged ones."""
        convex_hull_area = cv2.contourArea(cv2.convexHull(contour))
        return cv2.contourArea(contour) / convex_hull_area if convex_hull_area > 0 else 0.0

    @staticmethod
    def _find_group_containing_detection(card_groups: list[CardGroup], card_detection: CardDetection) -> CardGroup | None:
        x1, y1, x2, y2 = card_detection.bounding_box_xyxy
        box_center = (float(x1 + x2) / 2, float(y1 + y2) / 2)
        for card_group in card_groups:
            # pointPolygonTest returns > 0 inside, 0 on the edge, < 0 outside
            if cv2.pointPolygonTest(card_group.contour, box_center, measureDist=False) >= 0:
                return card_group
        return None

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
    # Quick check of the surface-based groups: python src/cv/card_region_finder.py <image path>
    frame = cv2.imread(sys.argv[1])
    card_groups = CardRegionFinder()._find_card_groups_from_surface(frame)
    if card_groups is None:
        print("Play surface not dark enough, groups would come from detections instead")
    else:
        debug_frame = frame.copy()
        cv2.drawContours(debug_frame, [card_group.contour for card_group in card_groups], -1, (0, 255, 0), 2)
        cv2.imshow("card groups from play surface", debug_frame)
        cv2.waitKey(0)
