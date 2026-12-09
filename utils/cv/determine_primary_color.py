"""
determine_primary_color.py
    Determines the primary color of a crop using traditional CV
Author: 8yrce
Created: 12/9/26
"""

import cv2
import numpy as np

# HSV thresholds (OpenCV scale, 0-255) used to drop white pixels (card background)
# White = low saturation AND high value (brightness); black / dark pixels are kept
WHITE_MAXIMUM_SATURATION = 60
WHITE_MINIMUM_VALUE = 150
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


def k_means_primary_color(image_crop: np.ndarray,
                          white_maximum_saturation: int = WHITE_MAXIMUM_SATURATION,
                          white_minimum_value: int = WHITE_MINIMUM_VALUE):
    """
    Determine the dominant non-white color of a BGR crop.

    PARAMS:
        image_crop: np.ndarray = BGR image crop
        white_maximum_saturation: int = pixels below this saturation (and bright enough) are treated as white
        white_minimum_value: int = pixels at or above this brightness (and unsaturated enough) are treated as white
    RETURNS:
        np.ndarray BGR center of the dominant color cluster, or None if the crop is entirely white
    """
    # Mask out white pixels (low saturation + high brightness), keep everything else
    hsv_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
    white_pixel_mask = (hsv_crop[:, :, 1] < white_maximum_saturation) & (hsv_crop[:, :, 2] >= white_minimum_value)
    colored_pixels = np.float32(image_crop[~white_pixel_mask])

    # Not enough non-white pixels to cluster
    if len(colored_pixels) < NUMBER_OF_CLUSTERS:
        print("Primary color: None (crop is entirely white)")
        return None

    # Determine primary color using K-Means on the non-white pixels only
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(colored_pixels, NUMBER_OF_CLUSTERS, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    counts = np.bincount(labels.ravel())
    primary_color = centers[counts.argmax()]

    print(f"Primary color (BGR): {primary_color}")
    return primary_color


def color_values_to_color_name(color_values: list,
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
