import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


# ==============================================================================
# STEP 1: Robust Alignment (Coarse Gradient Template + Multi-Scale ECC)
# ==============================================================================

def create_cad_binary_mask(cad_img: np.ndarray, threshold: int = 5) -> np.ndarray:
    """
    Generates a strict binary mask for the CAD image to isolate the 3D render
    from its pure black (0, 0, 0) background.
    """
    gray = cv2.cvtColor(cad_img, cv2.COLOR_BGR2GRAY)
    _, binary_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    return binary_mask


def create_real_center_roi_mask(
    real_img: np.ndarray,
    width_ratio: float = 0.65,
    height_ratio: float = 0.75,
    use_ellipse: bool = False,
) -> np.ndarray:
    """
    Generates a center-weighted ROI binary mask for the real photograph
    to suppress surrounding patterned background clutter.
    """
    h, w = real_img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    cx, cy = w // 2, h // 2
    roi_w = int(w * width_ratio)
    roi_h = int(h * height_ratio)

    if use_ellipse:
        cv2.ellipse(
            mask,
            center=(cx, cy),
            axes=(roi_w // 2, roi_h // 2),
            angle=0,
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
        )
    else:
        x1 = max(0, cx - roi_w // 2)
        y1 = max(0, cy - roi_h // 2)
        x2 = min(w, cx + roi_w // 2)
        y2 = min(h, cy + roi_h // 2)
        mask[y1:y2, x1:x2] = 255

    return mask


def compute_log_gradient(img_bgr: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """
    Computes log-compressed Sobel gradient magnitude.
    Using unsigned gradient magnitude makes alignment invariant to CAD-vs-Real
    contrast/polarity inversions (e.g. dark CAD on black vs grey metal on bright
    bedsheet).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return np.log1p(cv2.magnitude(gx, gy))


