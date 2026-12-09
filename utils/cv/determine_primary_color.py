"""
determine_primary_color.py
    Determines the primary color of a crop using traditional CV
Author: 8yrce
Created: 12/9/26
"""

import cv2
import numpy as np


def k_means_primary_color(image_crop: np.ndarray):
    # Swap from BGR to RBG
    image_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
    # Determine primary color using K-Means
    flattened_pixels = np.float32(image_crop.reshape(-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(flattened_pixels, 3, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    counts = np.bincount(labels.ravel())
    primary_color = centers[counts.argmax()]

    print(f"Primary color: {primary_color}")
    cv2.imshow("primary color crop", image_crop)
    cv2.waitKey(0)
    return primary_color