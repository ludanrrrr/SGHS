# geometry.py
from typing import Tuple

import cv2
import numpy as np


def four_points_to_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> np.ndarray:
    """
    Estimate a 3x3 homography from four point correspondences using DLT.

    Args:
        src_pts: (4, 2) float32, points in source image
        dst_pts: (4, 2) float32, corresponding points in destination image

    Returns:
        H: (3, 3) homography matrix
    """
    assert src_pts.shape == (4, 2)
    assert dst_pts.shape == (4, 2)

    H, status = cv2.findHomography(src_pts, dst_pts, method=0)
    if H is None:
        raise RuntimeError("Failed to estimate homography from 4 points.")
    return H


def warp_image(
    image: np.ndarray,
    H: np.ndarray,
    dsize: Tuple[int, int],
) -> np.ndarray:
    """
    Warp image using a homography.

    Args:
        image: (H, W, 3) BGR image
        H: (3, 3) homography matrix
        dsize: (width, height) of output image

    Returns:
        warped image
    """
    return cv2.warpPerspective(image, H, dsize)
