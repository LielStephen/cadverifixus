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


def align_cad_to_real(
    cad_path: str,
    real_path: str,
    scale_candidates: Tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Aligns a CAD render to a Real photograph using:
    1. Coarse scale-aware masked Normalized Cross-Correlation on log-gradient
       magnitude (1/8 resolution) to isolate the assembly from background clutter.
    2. Two-stage multi-scale ECC Homography refinement (0.25x full assembly ->
       0.50x front-plate focused mask) to lock sub-pixel perspective alignment.
    """
    cad_img = cv2.imread(cad_path)
    real_img = cv2.imread(real_path)

    if cad_img is None or real_img is None:
        raise FileNotFoundError(
            f"Could not load CAD ({cad_path}) or Real ({real_path}) image."
        )

    cad_fg = create_cad_binary_mask(cad_img, threshold=5)
    cad_mask = cv2.dilate(cad_fg, np.ones((9, 9), dtype=np.uint8))

    ys, xs = np.where(cad_fg > 0)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    # Focus fine ECC refinement on the lower/front face of the CAD bounding box
    # so deep rear-wall slots do not pull the 2D Homography off the bolt plane.
    front_mask = np.zeros_like(cad_fg)
    split_y = cy1 + int(0.32 * (cy2 - cy1))
    front_mask[split_y : cy2 + 1, cx1 : cx2 + 1] = cad_fg[split_y : cy2 + 1, cx1 : cx2 + 1]
    front_mask = cv2.dilate(front_mask, np.ones((9, 9), dtype=np.uint8))

    # Stage 1: Coarse masked template match on 1/8 scale log-gradient magnitude
    s0 = 0.125
    cad_sm = cv2.resize(cad_img, (0, 0), fx=s0, fy=s0)
    real_sm = cv2.resize(real_img, (0, 0), fx=s0, fy=s0)
    mask_sm = cv2.resize(cad_fg, (0, 0), fx=s0, fy=s0, interpolation=cv2.INTER_NEAREST)

    cg_sm = compute_log_gradient(cad_sm, sigma=1.2)
    rg_sm = compute_log_gradient(real_sm, sigma=1.2)

    tx1, ty1 = int(cx1 * s0), int(cy1 * s0)
    tx2, ty2 = int(cx2 * s0), int(cy2 * s0)
    tmpl = cg_sm[ty1:ty2, tx1:tx2]
    tmask = mask_sm[ty1:ty2, tx1:tx2]

    best_ncc = -1.0
    best_scale = 1.0
    best_loc = (0, 0)
    for sc in scale_candidates:
        tw = max(10, int(tmpl.shape[1] * sc))
        th = max(10, int(tmpl.shape[0] * sc))
        if th >= rg_sm.shape[0] or tw >= rg_sm.shape[1]:
            continue
        t_rs = cv2.resize(tmpl, (tw, th))
        m_rs = cv2.resize(tmask, (tw, th), interpolation=cv2.INTER_NEAREST)
        res = cv2.matchTemplate(rg_sm, t_rs, cv2.TM_CCOEFF_NORMED, mask=m_rs)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_ncc:
            best_ncc = float(max_val)
            best_scale = sc
            best_loc = max_loc

    mx, my = best_loc
    dx0 = mx / s0 - cx1 * best_scale
    dy0 = my / s0 - cy1 * best_scale
    H = np.array(
        [
            [best_scale, 0.0, dx0],
            [0.0, best_scale, dy0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    print(
        f"[INFO] Coarse Gradient NCC: {best_ncc:.3f} "
        f"(scale={best_scale:.2f}, shift=({dx0:.1f}, {dy0:.1f}))"
    )

    # Stage 2: Multi-scale ECC Homography refinement
    ecc_stages = [
        (0.25, 1.5, 100, cad_mask),
        (0.50, 1.5, 80, front_mask),
    ]
    ecc_scores: List[float] = []
    for s, sig, iters, stage_mask in ecc_stages:
        c_rs = cv2.resize(cad_img, (0, 0), fx=s, fy=s)
        r_rs = cv2.resize(real_img, (0, 0), fx=s, fy=s)
        m_rs = cv2.resize(stage_mask, (0, 0), fx=s, fy=s, interpolation=cv2.INTER_NEAREST)

        cg = compute_log_gradient(c_rs, sigma=sig)
        rg = compute_log_gradient(r_rs, sigma=sig)

        S = np.diag([s, s, 1.0]).astype(np.float32)
        S_inv = np.diag([1.0 / s, 1.0 / s, 1.0]).astype(np.float32)
        H_s = (S @ H @ S_inv).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
        cc, H_s = cv2.findTransformECC(
            cg, rg, H_s, cv2.MOTION_HOMOGRAPHY, criteria, m_rs
        )
        H = S_inv @ H_s @ S
        ecc_scores.append(float(cc))

    print(
        f"[INFO] ECC Homography refinement -> 0.25x={ecc_scores[0]:.4f}, "
        f"0.50x={ecc_scores[1]:.4f}"
    )

    real_h, real_w = real_img.shape[:2]
    warped_cad = cv2.warpPerspective(cad_img, H, (real_w, real_h))
    blended_overlay = cv2.addWeighted(real_img, 0.55, warped_cad, 0.45, 0)

    debug_outputs = {
        "cad_mask": cad_fg,
        "front_mask": front_mask,
        "blended_overlay": blended_overlay,
        "coarse_ncc": round(best_ncc, 4),
        "ecc_scores": [round(s, 4) for s in ecc_scores],
        "homography": H.tolist(),
    }

    return H, warped_cad, debug_outputs


# ==============================================================================
# STEP 2: Structural Verification (Floor-Capped Gradient SSIM + Energy Ratio)
# ==============================================================================

def load_stencil_mask(mask_path: str) -> np.ndarray:
    """
    Loads the segmentation stencil mask and returns a single-channel uint8
    array containing exact StencilValue IDs.
    """
    raw = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not load mask image at: {mask_path}")

    if raw.ndim == 2:
        return raw

    b, g, r = cv2.split(raw[:, :, :3])
    if np.any(r > 0):
        return r
    if np.any(g > 0):
        return g
    return b


def warp_mask_to_real(
    stencil_mask: np.ndarray,
    H: np.ndarray,
    real_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Warps the CAD Stencil Mask onto the Real image frame using nearest-neighbor
    interpolation so integer StencilValue IDs are preserved exactly.
    """
    real_h, real_w = real_shape[:2]
    return cv2.warpPerspective(
        stencil_mask,
        H,
        (real_w, real_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def compute_gradient_magnitude(
    roi_bgr: np.ndarray,
    norm_floor: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Sobel gradient magnitude for a BGR ROI and returns:
      - floor-capped uint8 map [0, 255] normalized by max(p99.5, norm_floor)
        so uniform flat grey metal stays near zero instead of amplifying noise
      - raw float32 Sobel gradient magnitude for masked energy comparisons
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    sobel_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)

    grad_mag = cv2.magnitude(sobel_x, sobel_y)
    denom = max(float(np.percentile(grad_mag, 99.5)), norm_floor)
    grad_u8 = np.clip(grad_mag / denom * 255.0, 0, 255).astype(np.uint8)
    return grad_u8, grad_mag


