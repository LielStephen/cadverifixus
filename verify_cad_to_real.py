import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


# ==============================================================================
# STEP 1: CAD Reference Cache & Cross-Domain Alignment
# ==============================================================================

@dataclass
class CADReferenceCache:
    """
    Precomputes static CAD assets once per batch run:
    - Denoised stencil mask (1-px anti-aliasing border specks removed in CAD space)
    - Foreground silhouette mask & data-driven front-plate ECC mask
    - Multi-scale unsigned log-gradient pyramid (0.125x, 0.25x, 0.50x)
    - Filtered visible CAD part list
    """

    cad_bgr: np.ndarray
    clean_stencil_mask: np.ndarray
    fg_mask: np.ndarray
    front_mask: np.ndarray
    cad_log_grad_pyramid: Dict[float, np.ndarray]
    cad_mask_pyramid: Dict[float, np.ndarray]
    visible_parts: List[Dict[str, Any]]
    cad_fg_bbox: Tuple[int, int, int, int]


def create_cad_binary_mask(cad_img: np.ndarray, threshold: int = 5) -> np.ndarray:
    """
    Generates a strict binary mask for the CAD image to isolate the 3D render
    from its pure black (0, 0, 0) background.
    """
    gray = cv2.cvtColor(cad_img, cv2.COLOR_BGR2GRAY)
    _, binary_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)


def create_real_center_roi_mask(
    real_img: np.ndarray,
    width_ratio: float = 0.65,
    height_ratio: float = 0.75,
    use_ellipse: bool = False,
) -> np.ndarray:
    """
    Generates a center-weighted ROI binary mask for a real photograph.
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
    Computes unsigned log-compressed Sobel gradient magnitude, making alignment
    invariant to CAD-vs-Real brightness shifts and contrast-polarity inversions.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return np.log1p(cv2.magnitude(gx, gy))


def compute_full_frame_sobel(
    img_bgr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Sobel gx, gy, and gradient magnitude once for the entire frame so
    downstream ROI verification slices them in O(1) time.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return gx, gy, mag


def load_stencil_mask(mask_path: str) -> np.ndarray:
    """
    Loads the segmentation stencil mask from the Red channel (BGR index 2) and
    returns a single-channel uint8 array of exact StencilValue IDs.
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


def load_parts_from_json(json_path: str) -> List[Dict[str, Any]]:
    """Loads the part metadata list from 0000.json."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    first_key = next(iter(data))
    return data[first_key]


def build_cad_reference_cache(
    cad_bgr: np.ndarray,
    raw_stencil_mask: np.ndarray,
    parts_meta: List[Dict[str, Any]],
    min_pixels: int = 500,
    front_part_keywords: Tuple[str, ...] = (
        "washer",
        "hex nut",
        "bolt",
        "side cover",
        "side_cover",
    ),
) -> CADReferenceCache:
    """
    Denoises the CAD stencil mask once in static CAD space (removing 1-px
    anti-aliasing specks), builds a data-driven front-plate ECC mask, and
    precomputes the multi-scale log-gradient pyramid.
    """
    clean_mask = np.zeros_like(raw_stencil_mask, dtype=np.uint8)
    front_mask = np.zeros_like(raw_stencil_mask, dtype=np.uint8)
    visible_parts: List[Dict[str, Any]] = []

    nz_ys, nz_xs = np.where(raw_stencil_mask > 0)
    if len(nz_xs) > 0:
        mx1, my1 = int(nz_xs.min()), int(nz_ys.min())
        mx2, my2 = int(nz_xs.max()) + 1, int(nz_ys.max()) + 1
        cropped_raw = raw_stencil_mask[my1:my2, mx1:mx2]
    else:
        mx1, my1, mx2, my2 = 0, 0, raw_stencil_mask.shape[1], raw_stencil_mask.shape[0]
        cropped_raw = raw_stencil_mask

    for part in parts_meta:
        sid = int(part["StencilValue"])
        name_lower = part["Name"].lower()
        binary = (cropped_raw == sid).astype(np.uint8)
        if cv2.countNonZero(binary) < min_pixels:
            continue

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        kept_pixels = 0
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= min_pixels:
                clean_mask[my1:my2, mx1:mx2][labels == lbl] = sid
                kept_pixels += area

        if kept_pixels >= min_pixels:
            visible_parts.append(part)
            if any(k in name_lower for k in front_part_keywords):
                front_mask[clean_mask == sid] = 255

    cad_fg = create_cad_binary_mask(cad_bgr, threshold=5)
    ys, xs = np.where(cad_fg > 0)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cad_fg_dilated = cv2.dilate(cad_fg, np.ones((9, 9), dtype=np.uint8))

    # Build data-driven front-plate mask anchored on front-facing fasteners/cover
    # while keeping the top front-plate horizontal edge (~28% down) as an ECC anchor.
    split_y = cy1 + int(0.28 * (cy2 - cy1))
    front_pts_y, _ = np.where(front_mask[split_y : cy2 + 1, cx1 : cx2 + 1] > 0)
    if len(front_pts_y) > min_pixels * 2:
        front_y_start = max(cy1, min(split_y, split_y + int(front_pts_y.min()) - 80))
    else:
        front_y_start = split_y
    front_mask = np.zeros_like(cad_fg_dilated)
    front_mask[front_y_start : cy2 + 1, cx1 : cx2 + 1] = cad_fg_dilated[
        front_y_start : cy2 + 1, cx1 : cx2 + 1
    ]

    pyramid_specs = [
        (0.125, 1.2, cad_fg),
        (0.25, 1.5, cad_fg_dilated),
        (0.50, 1.5, front_mask),
    ]
    grad_pyramid: Dict[float, np.ndarray] = {}
    mask_pyramid: Dict[float, np.ndarray] = {}
    for scale, sig, m_full in pyramid_specs:
        c_rs = cv2.resize(cad_bgr, (0, 0), fx=scale, fy=scale)
        grad_pyramid[scale] = compute_log_gradient(c_rs, sigma=sig)
        mask_pyramid[scale] = cv2.resize(
            m_full, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
        )

    return CADReferenceCache(
        cad_bgr=cad_bgr,
        clean_stencil_mask=clean_mask,
        fg_mask=cad_fg,
        front_mask=front_mask,
        cad_log_grad_pyramid=grad_pyramid,
        cad_mask_pyramid=mask_pyramid,
        visible_parts=visible_parts,
        cad_fg_bbox=(cx1, cy1, cx2, cy2),
    )


def align_cad_to_real(
    cad_cache: CADReferenceCache,
    real_img: np.ndarray,
    scale_candidates: Tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Aligns cached CAD render to a real photograph using coarse 1/8-scale
    masked log-gradient NCC followed by two-stage ECC Homography refinement.
    """
    cx1, cy1, cx2, cy2 = cad_cache.cad_fg_bbox

    # Stage 1: Coarse masked template match on 1/8 scale log-gradient magnitude
    s0 = 0.125
    real_sm = cv2.resize(real_img, (0, 0), fx=s0, fy=s0)
    rg_sm = compute_log_gradient(real_sm, sigma=1.2)
    cg_sm = cad_cache.cad_log_grad_pyramid[s0]
    mask_sm = cad_cache.cad_mask_pyramid[s0]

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

    # Stage 2: Multi-scale ECC Homography refinement (0.25x full -> 0.50x front)
    ecc_stages = [
        (0.25, 1.5, 100),
        (0.50, 1.5, 80),
    ]
    ecc_scores: List[float] = []
    for s, sig, iters in ecc_stages:
        r_rs = cv2.resize(real_img, (0, 0), fx=s, fy=s)
        rg = compute_log_gradient(r_rs, sigma=sig)
        cg = cad_cache.cad_log_grad_pyramid[s]
        m_rs = cad_cache.cad_mask_pyramid[s]

        S = np.diag([s, s, 1.0]).astype(np.float32)
        S_inv = np.diag([1.0 / s, 1.0 / s, 1.0]).astype(np.float32)
        H_s = (S @ H @ S_inv).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
        cc, H_s = cv2.findTransformECC(
            cg, rg, H_s, cv2.MOTION_HOMOGRAPHY, criteria, m_rs
        )
        H = S_inv @ H_s @ S
        ecc_scores.append(float(cc))

    real_h, real_w = real_img.shape[:2]
    warped_cad = cv2.warpPerspective(cad_cache.cad_bgr, H, (real_w, real_h))
    blended_overlay = cv2.addWeighted(real_img, 0.55, warped_cad, 0.45, 0)

    debug_outputs = {
        "blended_overlay": blended_overlay,
        "coarse_ncc": round(best_ncc, 4),
        "ecc_scores": [round(s, 4) for s in ecc_scores],
        "homography": H.tolist(),
    }
    return H, warped_cad, debug_outputs


# ==============================================================================
# STEP 2: Stencil Warping, 4-Way Verification & Metric Displacement
# ==============================================================================

def warp_mask_to_real(
    stencil_mask: np.ndarray,
    H: np.ndarray,
    real_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Warps the denoised CAD Stencil Mask onto the real image frame using
    nearest-neighbor interpolation so integer StencilValue IDs stay exact.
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


def estimate_mm_per_pixel(
    warped_front_mask: np.ndarray, known_box_width_mm: Optional[float]
) -> Optional[float]:
    """
    Estimates planar pixel-to-millimeter scale on the front face from a known
    physical CAD width when full (K, D) camera calibration is not supplied.
    """
    if known_box_width_mm is None or known_box_width_mm <= 0:
        return None
    _, xs = np.where(warped_front_mask > 0)
    if len(xs) == 0:
        return None
    measured_width_px = float(xs.max() - xs.min())
    return known_box_width_mm / max(measured_width_px, 1.0)


def compute_orientation_histogram(
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    mask: Optional[np.ndarray] = None,
    num_bins: int = 18,
    signed: bool = True,
) -> np.ndarray:
    """
    Computes a gradient-magnitude-weighted orientation histogram over [0, 360)
    degrees (when signed=True) or [0, 180) degrees (when signed=False).
    """
    max_deg = 360.0 if signed else 180.0
    angles = (np.degrees(np.arctan2(gy, gx)) % max_deg).astype(np.float32)
    weights = mag.astype(np.float32)
    if mask is not None:
        valid = mask > 0
        angles = angles[valid]
        weights = weights[valid]

    hist, _ = np.histogram(angles, bins=num_bins, range=(0.0, max_deg), weights=weights)
    norm = float(np.linalg.norm(hist)) + 1e-8
    return (hist / norm).astype(np.float32)


def evaluate_part_4way(
    cad_sobel: Tuple[np.ndarray, np.ndarray, np.ndarray],
    real_sobel: Tuple[np.ndarray, np.ndarray, np.ndarray],
    warped_part_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    is_fastener: bool,
    mm_per_pixel: Optional[float] = None,
    search_radius: int = 12,
    structural_thresh: float = 0.030,
    absent_energy_thresh: float = 0.25,
    min_rot_gain_misplaced: float = 0.065,
    max_ncc_best_misplaced: float = 0.10,
) -> Dict[str, Any]:
    """
    4-Way Structural, Positional & Rotational Verification:
      1. Absent    : Missing geometry (very low gradient energy ratio or score)
      2. Corrupted : Surface texture/damage present, but structural SSIM fails
      3. Misplaced : Intact fastener shifted or rotated outside alignment tolerance
      4. Present   : Structurally intact and within alignment tolerance
    """
    cad_gx, cad_gy, cad_mag = cad_sobel
    real_gx, real_gy, real_mag = real_sobel
    img_h, img_w = cad_mag.shape[:2]
    x1, y1, x2, y2 = bbox

    c_mag = cad_mag[y1:y2, x1:x2]
    c_gx = cad_gx[y1:y2, x1:x2]
    c_gy = cad_gy[y1:y2, x1:x2]
    p_mask = warped_part_mask[y1:y2, x1:x2]

    cad_scale = max(float(np.percentile(c_mag, 99.5)), 25.0)
    c_norm = np.clip(c_mag / cad_scale, 0.0, 1.0).astype(np.float32)

    dx, dy = 0, 0
    ncc_zero = 0.0
    ncc_best = 0.0

    if is_fastener and search_radius > 0:
        sx1 = max(0, x1 - search_radius)
        sy1 = max(0, y1 - search_radius)
        sx2 = min(img_w, x2 + search_radius)
        sy2 = min(img_h, y2 + search_radius)

        r_search = real_mag[sy1:sy2, sx1:sx2]
        real_scale = max(float(np.percentile(r_search, 99.5)), 25.0)
        r_search_norm = np.clip(r_search / real_scale, 0.0, 1.0).astype(np.float32)

        if (
            r_search_norm.shape[0] >= c_norm.shape[0]
            and r_search_norm.shape[1] >= c_norm.shape[1]
        ):
            cn_smooth = cv2.GaussianBlur(c_norm, (5, 5), 1.0)
            rn_smooth = cv2.GaussianBlur(r_search_norm, (5, 5), 1.0)
            ncc_map = cv2.matchTemplate(rn_smooth, cn_smooth, cv2.TM_CCOEFF_NORMED)
            zero_x = x1 - sx1
            zero_y = y1 - sy1
            ncc_zero = float(ncc_map[zero_y, zero_x])

            _, max_val, _, max_loc = cv2.minMaxLoc(ncc_map)
            ncc_best = float(max_val)
            dx = int(max_loc[0] - zero_x)
            dy = int(max_loc[1] - zero_y)

    rx1 = int(np.clip(x1 + dx, 0, img_w - (x2 - x1)))
    ry1 = int(np.clip(y1 + dy, 0, img_h - (y2 - y1)))
    rx2 = rx1 + (x2 - x1)
    ry2 = ry1 + (y2 - y1)

    r_mag_shifted = real_mag[ry1:ry2, rx1:rx2]
    r_mag_nom = real_mag[y1:y2, x1:x2]
    r_gx_nom = real_gx[y1:y2, x1:x2]
    r_gy_nom = real_gy[y1:y2, x1:x2]

    r_scale = max(float(np.percentile(r_mag_shifted, 99.5)), 25.0)
    r_norm = np.clip(r_mag_shifted / r_scale, 0.0, 1.0).astype(np.float32)

    min_dim = min(c_norm.shape[0], c_norm.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    grad_ssim = float(
        ssim(c_norm, r_norm, win_size=max(3, win_size), data_range=1.0)
    )

    mask_bool = p_mask > 0
    cad_energy = float(np.mean(c_mag[mask_bool])) + 1e-6 if np.any(mask_bool) else 1e-6
    real_energy = float(np.mean(r_mag_nom[mask_bool])) if np.any(mask_bool) else 0.0
    energy_ratio = real_energy / cad_energy
    grad_density = float(np.mean(r_mag_nom[mask_bool] > 15.0)) if np.any(mask_bool) else 0.0

    structural_score = max(0.0, grad_ssim) * min(energy_ratio, 1.0)

    # Signed [0, 360) orientation correlation detects in-plane fastener rotation
    c_hist = compute_orientation_histogram(c_gx, c_gy, c_mag, mask=p_mask, signed=True)
    r_hist = compute_orientation_histogram(
        r_gx_nom, r_gy_nom, r_mag_nom, mask=p_mask, signed=True
    )
    orient_cosine = float(np.dot(c_hist, r_hist))
    rot_corrs = [float(np.dot(np.roll(c_hist, k), r_hist)) for k in range(18)]
    best_k = int(np.argmax(rot_corrs))
    rot_gain = rot_corrs[best_k] - orient_cosine
    est_rot_deg = best_k * 20 if best_k <= 9 else (best_k - 18) * 20

    shift_px = float(np.hypot(dx, dy))
    shift_mm = round(shift_px * mm_per_pixel, 3) if mm_per_pixel is not None else None

    visible_pixels = int(np.count_nonzero(mask_bool))
    if energy_ratio < absent_energy_thresh or structural_score < 0.010:
        status = "Absent"
    elif structural_score < structural_thresh:
        status = "Corrupted"
    elif (
        is_fastener
        and visible_pixels >= 5000
        and orient_cosine >= 0.65
        and rot_gain > min_rot_gain_misplaced
        and ncc_best < max_ncc_best_misplaced
    ):
        status = "Misplaced"
    else:
        status = "Present"

    return {
        "Status": status,
        "Structural_Score": round(structural_score, 4),
        "SSIM_Score": round(grad_ssim, 4),
        "Gradient_Energy_Ratio": round(energy_ratio, 4),
        "Gradient_Density": round(grad_density, 3),
        "Orientation_Cosine": round(orient_cosine, 4),
        "Rotation_Corr_Gain": round(rot_gain, 4),
        "Estimated_Rotation_deg": int(est_rot_deg),
        "Shift_dx_px": dx,
        "Shift_dy_px": dy,
        "Shift_Magnitude_px": round(shift_px, 2),
        "Shift_Magnitude_mm": shift_mm,
        "NCC_Zero_Shift": round(ncc_zero, 4),
        "NCC_Best_Shift": round(ncc_best, 4),
    }


# ==============================================================================
# STEP 3: Visualization, JSON Reporting & Batch Runner
# ==============================================================================

STATUS_COLORS = {
    "Present": (0, 220, 0),
    "Absent": (0, 0, 255),
    "Corrupted": (0, 140, 255),
    "Misplaced": (255, 220, 0),
}


def verify_parts_and_visualize(
    real_img: np.ndarray,
    warped_cad: np.ndarray,
    warped_mask: np.ndarray,
    visible_parts: List[Dict[str, Any]],
    mm_per_pixel: Optional[float] = None,
    structural_thresh: float = 0.030,
    bbox_pad: int = 8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Evaluates every visible CAD part using full-frame Sobel slicing and 4-way
    classification, returning an annotated photograph and structured telemetry.
    """
    annotated_img = real_img.copy()
    results: Dict[str, Any] = {}

    cad_sobel = compute_full_frame_sobel(warped_cad)
    real_sobel = compute_full_frame_sobel(real_img)
    img_h, img_w = real_img.shape[:2]

    nz_ys, nz_xs = np.where(warped_mask > 0)
    if len(nz_xs) == 0:
        return annotated_img, results
    ox1, oy1 = int(nz_xs.min()), int(nz_ys.min())
    ox2, oy2 = int(nz_xs.max()) + 1, int(nz_ys.max()) + 1
    mask_crop = warped_mask[oy1:oy2, ox1:ox2]

    for part in visible_parts:
        part_name = part["Name"]
        stencil_val = int(part["StencilValue"])

        local_mask = (mask_crop == stencil_val).astype(np.uint8)
        vis_pixels = cv2.countNonZero(local_mask)
        if vis_pixels == 0:
            continue

        ys, xs = np.where(local_mask > 0)
        x1 = max(0, ox1 + int(xs.min()) - bbox_pad)
        y1 = max(0, oy1 + int(ys.min()) - bbox_pad)
        x2 = min(img_w, ox1 + int(xs.max()) + bbox_pad)
        y2 = min(img_h, oy1 + int(ys.max()) + bbox_pad)
        bbox = (x1, y1, x2, y2)

        part_mask_roi = (warped_mask == stencil_val).astype(np.uint8) * 255
        is_fastener = part_name.lower() != "box"

        metrics = evaluate_part_4way(
            cad_sobel=cad_sobel,
            real_sobel=real_sobel,
            warped_part_mask=part_mask_roi,
            bbox=bbox,
            is_fastener=is_fastener,
            mm_per_pixel=mm_per_pixel,
            structural_thresh=structural_thresh,
        )
        metrics["StencilValue"] = stencil_val
        metrics["BBox"] = list(bbox)
        metrics["VisiblePixels"] = int(vis_pixels)
        results[part_name] = metrics

        status = metrics["Status"]
        color = STATUS_COLORS[status]
        thickness = 2 if status == "Present" else 4

        contours, _ = cv2.findContours(
            part_mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(annotated_img, contours, -1, color, thickness)

        label = f"{part_name} [{status}]: {metrics['Structural_Score']:.3f}"
        label_y = max(28, y1 - 8)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        cv2.rectangle(
            annotated_img,
            (x1, label_y - th - 6),
            (x1 + tw + 6, label_y + 4),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            annotated_img,
            label,
            (x1 + 3, label_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(annotated_img, (10, 10), (470, 138), (20, 20, 20), -1)
    legend_rows = [
        ("GREEN  = Present", STATUS_COLORS["Present"], 36),
        ("RED    = Absent", STATUS_COLORS["Absent"], 64),
        ("ORANGE = Corrupted", STATUS_COLORS["Corrupted"], 92),
        ("CYAN   = Misplaced", STATUS_COLORS["Misplaced"], 120),
    ]
    for text, c_val, y_pos in legend_rows:
        cv2.putText(
            annotated_img,
            text,
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            c_val,
            2,
            cv2.LINE_AA,
        )

    return annotated_img, results


def run_pipeline_for_image(
    cad_cache: CADReferenceCache,
    real_path: Path,
    output_dir: Path,
    known_box_width_mm: Optional[float] = 150.0,
    structural_thresh: float = 0.030,
) -> Dict[str, Any]:
    """Runs Steps 1-3 for a single real photograph using a shared CAD cache."""
    stem = real_path.stem
    t_start = time.perf_counter()

    real_img = cv2.imread(str(real_path))
    if real_img is None:
        raise FileNotFoundError(f"Could not load real image: {real_path}")

    t0 = time.perf_counter()
    H, warped_cad, debug = align_cad_to_real(cad_cache, real_img)
    align_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    warped_mask = warp_mask_to_real(
        cad_cache.clean_stencil_mask, H, real_img.shape[:2]
    )
    warped_front = warp_mask_to_real(cad_cache.front_mask, H, real_img.shape[:2])
    mm_per_px = estimate_mm_per_pixel(warped_front, known_box_width_mm)

    annotated_result, report_dict = verify_parts_and_visualize(
        real_img=real_img,
        warped_cad=warped_cad,
        warped_mask=warped_mask,
        visible_parts=cad_cache.visible_parts,
        mm_per_pixel=mm_per_px,
        structural_thresh=structural_thresh,
    )
    verify_ms = (time.perf_counter() - t1) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{stem}_step1_overlay.png"), debug["blended_overlay"])
    cv2.imwrite(str(output_dir / f"{stem}_step3_result.png"), annotated_result)

    report_path = output_dir / f"{stem}_step3_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=4)

    print(
        f"\n=== {real_path.name} ===\n"
        f"[INFO] Coarse NCC={debug['coarse_ncc']:.3f}, ECC={debug['ecc_scores']}\n"
        f"[TIME] align={align_ms:.0f}ms | verify={verify_ms:.0f}ms | total={total_ms:.0f}ms"
    )
    return {
        "timing_ms": {
            "alignment_ms": round(align_ms, 1),
            "verification_ms": round(verify_ms, 1),
            "total_ms": round(total_ms, 1),
        },
        "alignment": {
            "coarse_ncc": debug["coarse_ncc"],
            "ecc_scores": debug["ecc_scores"],
            "mm_per_pixel": round(mm_per_px, 5) if mm_per_px is not None else None,
        },
        "parts": report_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CAD-to-Real 4-way part verification (Steps 1-3)."
    )
    parser.add_argument("--cad", default="FG_00.png", help="CAD render path")
    parser.add_argument("--mask", default="Mask_00_00.bmp", help="Stencil mask path")
    parser.add_argument("--json", default="0000.json", help="Part metadata JSON path")
    parser.add_argument(
        "--reals",
        nargs="+",
        default=[
            "BG_00.png",
            "BG_00_TestImage.png",
            "BG_00_TestImage2.png",
            "BG_00_TestImage3.png",
        ],
        help="Real/test image paths",
    )
    parser.add_argument("--out-dir", "--output-dir", dest="out_dir", default="outputs")
    parser.add_argument("--score-threshold", type=float, default=0.030)
    parser.add_argument("--min-pixels", type=int, default=500)
    parser.add_argument("--cad-width-mm", type=float, default=150.0)
    args = parser.parse_args()

    t_batch_start = time.perf_counter()
    cad_bgr = cv2.imread(args.cad)
    if cad_bgr is None:
        raise FileNotFoundError(f"Could not load CAD image: {args.cad}")

    raw_stencil = load_stencil_mask(args.mask)
    parts_meta = load_parts_from_json(args.json)

    t_cache = time.perf_counter()
    cad_cache = build_cad_reference_cache(
        cad_bgr=cad_bgr,
        raw_stencil_mask=raw_stencil,
        parts_meta=parts_meta,
        min_pixels=args.min_pixels,
    )
    cache_ms = (time.perf_counter() - t_cache) * 1000.0
    print(
        f"[CACHE] Built CAD reference cache in {cache_ms:.0f}ms "
        f"({len(cad_cache.visible_parts)} visible parts)"
    )

    out_dir = Path(args.out_dir)
    all_reports: Dict[str, Any] = {}

    for real_name in args.reals:
        real_path = Path(real_name)
        bundle = run_pipeline_for_image(
            cad_cache=cad_cache,
            real_path=real_path,
            output_dir=out_dir,
            known_box_width_mm=args.cad_width_mm,
            structural_thresh=args.score_threshold,
        )
        all_reports[real_path.name] = bundle

        defects = {
            k: v["Status"]
            for k, v in bundle["parts"].items()
            if v["Status"] != "Present"
        }
        print(f"Visible parts: {len(bundle['parts'])} | Defects: {defects}")

    batch_s = time.perf_counter() - t_batch_start
    all_reports["_batch_meta"] = {
        "cache_build_ms": round(cache_ms, 1),
        "total_batch_s": round(batch_s, 3),
    }

    summary_path = out_dir / "summary_report.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=4)
    print(f"\n[SUCCESS] Completed batch in {batch_s:.3f}s -> '{out_dir}/'.")


if __name__ == "__main__":
    main()
