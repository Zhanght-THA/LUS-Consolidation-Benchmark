"""Paired spatial augmentation for native grayscale or RGB images and class masks."""
import random

import cv2
import numpy as np


def augment_pair(image, mask, flip_probability=0.5):
    if random.random() < flip_probability:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if random.random() < 0.35:
        height, width = mask.shape[:2]
        matrix = cv2.getRotationMatrix2D(
            ((width - 1) / 2, (height - 1) / 2), random.uniform(-8, 8), random.uniform(0.95, 1.05)
        )
        matrix[0, 2] += random.uniform(-0.03, 0.03) * width
        matrix[1, 2] += random.uniform(-0.03, 0.03) * height
        image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)
