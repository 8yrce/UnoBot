"""
determine_primary_color.py
    Determines the primary color of a crop using traditional CV
Author: 8yrce
Created: 12/9/26
"""

import cv2
import numpy as np

# HSV thresholds (OpenCV scale, 0-255) used to sort crop pixels
# Colored = saturated and not dark; everything else (white, gray shading, black outlines) is left out of k-means
COLORED_MINIMUM_SATURATION = 60
DARK_MAXIMUM_VALUE = 70
# Crops with at least this fraction of dark pixels are black cards (wild / +4)
# Measured on valid set: black cards >= 0.17 dark, colored cards (incl. skip) <= 0.19, usually <= 0.12
BLACK_CARD_MINIMUM_DARK_FRACTION = 0.2
BLACK_BGR = np.float32([0, 0, 0])
NUMBER_OF_CLUSTERS = 3

# Color naming thresholds (OpenCV HSV scale: hue 0-179, saturation / value 0-255)
# Anything darker than BLACK_MAXIMUM_VALUE or duller than BLACK_MAXIMUM_SATURATION is called black
BLACK_MAXIMUM_VALUE = 70
BLACK_MAXIMUM_SATURATION = 60
# Hue center of each Uno card color; a color is named after the closest center (hue wraps at 180)
COLOR_NAME_TO_HUE_CENTER = {
    "red": 0,
    "yellow": 21,
    "green": 45,
    "blue": 110,
}

def _k_means_primary_color(image_crop: np.ndarray,
                          colored_minimum_saturation: int = COLORED_MINIMUM_SATURATION,
                          dark_maximum_value: int = DARK_MAXIMUM_VALUE,
                          black_card_minimum_dark_fraction: float = BLACK_CARD_MINIMUM_DARK_FRACTION):
    """
    Determine the card color of a BGR crop.

    Black cards are detected by how much of the crop is dark. For every other card, k-means runs on
    saturated pixels only, so white background, gray shading (e.g. the skip ring) and black outlines
    can't win the vote.

    PARAMS:
        image_crop: np.ndarray = BGR image crop
        colored_minimum_saturation: int = pixels at or above this saturation (and not dark) count as colored
        dark_maximum_value: int = pixels below this brightness count as dark
        black_card_minimum_dark_fraction: float = crops with at least this fraction of dark pixels are black cards
    RETURNS:
        np.ndarray BGR color: [0, 0, 0] for black cards, else the dominant colored cluster center,
        or None if the crop has no colored pixels
    """
    hsv_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
    dark_pixel_mask = hsv_crop[:, :, 2] < dark_maximum_value
    colored_pixel_mask = (~dark_pixel_mask) & (hsv_crop[:, :, 1] >= colored_minimum_saturation)

    # Black cards (wild / +4) have a large dark area
    if dark_pixel_mask.mean() >= black_card_minimum_dark_fraction:
        print(f"Primary color (BGR): {BLACK_BGR} (black card)")
        return BLACK_BGR

    # Not enough colored pixels to cluster
    colored_pixels = np.float32(image_crop[colored_pixel_mask])
    if len(colored_pixels) < NUMBER_OF_CLUSTERS:
        print("Primary color: None (no colored pixels found)")
        return None

    # Determine primary color using K-Means on the colored pixels only
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(colored_pixels, NUMBER_OF_CLUSTERS, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    counts = np.bincount(labels.ravel())
    primary_color = centers[counts.argmax()]

    print(f"Primary color (BGR): {primary_color}")
    return primary_color


def _color_values_to_color_name(color_values: list,
                               black_maximum_value: int = BLACK_MAXIMUM_VALUE,
                               black_maximum_saturation: int = BLACK_MAXIMUM_SATURATION) -> str:
    """
    Map a BGR color (e.g. the output of k_means_primary_color) to an Uno color name.

    PARAMS:
        color_values: list = BGR color values, 0-255
        black_maximum_value: int = colors darker than this are named black
        black_maximum_saturation: int = colors less saturated than this are named black
    RETURNS:
        str one of "red", "blue", "yellow", "green", "black", or None if color_values is None
    """
    if color_values is None:
        return None

    # Convert the single BGR color to HSV
    bgr_pixel = np.uint8(np.clip(np.round(color_values), 0, 255)).reshape(1, 1, 3)
    hue, saturation, value = (int(channel) for channel in cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0, 0])

    # Dark or colorless (gray) -> black
    if value < black_maximum_value or saturation < black_maximum_saturation:
        return "black"

    # Otherwise pick the color whose hue center is closest, accounting for hue wrapping at 180
    def circular_hue_distance(hue_center: int, hue_value: int) -> int:
        hue_difference = abs(hue_value - hue_center)
        return min(hue_difference, 180 - hue_difference)

    closest_color_name, closest_hue_distance = None, None
    for color_name, hue_center_value in COLOR_NAME_TO_HUE_CENTER.items():
        hue_distance = circular_hue_distance(hue_center=hue_center_value, hue_value=hue)
        if closest_hue_distance is None or hue_distance < closest_hue_distance:
            closest_hue_distance = hue_distance
            closest_color_name = color_name

    return closest_color_name

def get_primary_color_of_image_crop(image_crop: np.ndarray):
    return _color_values_to_color_name(_k_means_primary_color(image_crop=image_crop))