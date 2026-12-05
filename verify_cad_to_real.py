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


def extract_part_bbox(
    warped_mask: np.ndarray,
    stencil_value: int,
    pad: int = 8,
    min_pixels: int = 500,
) -> Tuple[Optional[Tuple[int, int, int, int]], np.ndarray]:
    """
    Extracts the denoised binary part mask and padded bounding box (x1, y1, x2, y2)
    for a given StencilValue.

    Connected-component filtering removes 1-pixel anti-aliasing boundary artifacts
    created during mask rendering so stray boundary pixels neither create phantom
    parts nor inflate valid part bounding boxes.
    """
    raw_mask = (warped_mask == stencil_value).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)

    clean_mask = np.zeros_like(raw_mask, dtype=np.uint8)
    valid_pixels = 0
    for label_idx in range(1, n_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= min_pixels:
            clean_mask[labels == label_idx] = 255
            valid_pixels += area

    if valid_pixels < min_pixels:
        return None, clean_mask

    ys, xs = np.where(clean_mask > 0)
    h, w = warped_mask.shape[:2]

    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad)
    y2 = min(h, int(ys.max()) + pad)

    return (x1, y1, x2, y2), clean_mask


def compute_part_structural_metrics(
    warped_cad: np.ndarray,
    real_img: np.ndarray,
    part_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    local_search_px: int = 12,
) -> Dict[str, Any]:
    """
    Computes structural verification metrics between the aligned CAD ROI and
    Real ROI:
      - Gradient_SSIM: SSIM on floor-capped Sobel magnitude maps with optional
        small local shift tolerance (±local_search_px) to accommodate 3D parallax
        on protruding bolts and side/interior fasteners.
      - Gradient_Energy_Ratio: ratio of mean real gradient magnitude to mean CAD
        gradient magnitude inside the exact part mask.
      - Gradient_Density: fraction of part-mask pixels with gradient > 15.0.
      - Structural_Score: Gradient_SSIM * min(Gradient_Energy_Ratio, 1.0), which
        jointly penalizes missing flat regions and wiped/corrupted fastener heads.
    """
    x1, y1, x2, y2 = bbox
    cad_roi = warped_cad[y1:y2, x1:x2]
    real_roi = real_img[y1:y2, x1:x2]

    cad_grad_u8, cad_grad_raw = compute_gradient_magnitude(cad_roi)
    _, real_grad_raw = compute_gradient_magnitude(real_roi)

    h, w = real_img.shape[:2]
    dx, dy = 0, 0
    if local_search_px > 0:
        sx1 = max(0, x1 - local_search_px)
        sy1 = max(0, y1 - local_search_px)
        sx2 = min(w, x2 + local_search_px)
        sy2 = min(h, y2 + local_search_px)
        real_search_u8, _ = compute_gradient_magnitude(real_img[sy1:sy2, sx1:sx2])
        if (
            real_search_u8.shape[0] > cad_grad_u8.shape[0]
            and real_search_u8.shape[1] > cad_grad_u8.shape[1]
        ):
            res = cv2.matchTemplate(real_search_u8, cad_grad_u8, cv2.TM_CCOEFF_NORMED)
            _, _, _, (lx, ly) = cv2.minMaxLoc(res)
            real_grad_u8 = real_search_u8[
                ly : ly + cad_grad_u8.shape[0], lx : lx + cad_grad_u8.shape[1]
            ]
            dx = (sx1 + lx) - x1
            dy = (sy1 + ly) - y1
        else:
            real_grad_u8, _ = compute_gradient_magnitude(real_roi)
    else:
        real_grad_u8, _ = compute_gradient_magnitude(real_roi)

    min_dim = min(cad_grad_u8.shape[0], cad_grad_u8.shape[1])
    if min_dim < 3:
        grad_ssim = 0.0
    else:
        win_size = min(7, min_dim)
        if win_size % 2 == 0:
            win_size -= 1
        grad_ssim = float(
            ssim(cad_grad_u8, real_grad_u8, win_size=win_size, data_range=255)
        )

    mask_roi = part_mask[y1:y2, x1:x2] > 0
    cad_mean = float(cad_grad_raw[mask_roi].mean()) if np.any(mask_roi) else 0.0
    real_mean = float(real_grad_raw[mask_roi].mean()) if np.any(mask_roi) else 0.0
    energy_ratio = real_mean / (cad_mean + 1e-6)
    grad_density = float(np.mean(real_grad_raw[mask_roi] > 15.0)) if np.any(mask_roi) else 0.0

    structural_score = max(0.0, grad_ssim) * min(energy_ratio, 1.0)

    return {
        "grad_ssim": grad_ssim,
        "energy_ratio": energy_ratio,
        "grad_density": grad_density,
        "structural_score": structural_score,
        "local_shift": [int(dx), int(dy)],
    }


# ==============================================================================
# STEP 3: Visualization and JSON Output
# ==============================================================================

def load_parts_from_json(json_path: str) -> List[Dict[str, Any]]:
    """
    Loads the part list from 0000.json.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    first_key = next(iter(data))
    return data[first_key]


def verify_parts_and_visualize(
    real_img: np.ndarray,
    warped_cad: np.ndarray,
    warped_mask: np.ndarray,
    json_path: str,
    score_threshold: float = 0.030,
    min_visible_pixels: int = 500,
    bbox_pad: int = 8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Evaluates every visible CAD part using Structural Gradient Score
    (Gradient_SSIM * min(Energy_Ratio, 1.0)), draws Green (Present) or Red
    (Absent) contours onto the real photograph, and returns the annotated image
    plus structured JSON results.
    """
    parts = load_parts_from_json(json_path)
    annotated_img = real_img.copy()
    results: Dict[str, Any] = {}

    for part in parts:
        part_name = part["Name"]
        stencil_val = int(part["StencilValue"])

        bbox, part_mask = extract_part_bbox(
            warped_mask=warped_mask,
            stencil_value=stencil_val,
            pad=bbox_pad,
            min_pixels=min_visible_pixels,
        )

        if bbox is None:
            continue

        search_px = 0 if part_name.lower() == "box" else 12
        metrics = compute_part_structural_metrics(
            warped_cad=warped_cad,
            real_img=real_img,
            part_mask=part_mask,
            bbox=bbox,
            local_search_px=search_px,
        )

        score = metrics["structural_score"]
        is_present = score >= score_threshold
        status = "Present" if is_present else "Absent"

        results[part_name] = {
            "StencilValue": stencil_val,
            "Status": status,
            "Structural_Score": round(score, 4),
            "SSIM_Score": round(metrics["grad_ssim"], 4),
            "Gradient_Energy_Ratio": round(metrics["energy_ratio"], 3),
            "Gradient_Density": round(metrics["grad_density"], 3),
            "Local_Shift_px": metrics["local_shift"],
            "BBox": list(bbox),
            "VisiblePixels": int(cv2.countNonZero(part_mask)),
        }

        color = (0, 220, 0) if is_present else (0, 0, 255)
        thickness = 2 if is_present else 4

        contours, _ = cv2.findContours(
            part_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(annotated_img, contours, -1, color, thickness)

        x1, y1, _, _ = bbox
        label = f"{part_name}: {score:.3f}"
        label_y = max(28, y1 - 8)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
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
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(annotated_img, (10, 10), (500, 88), (20, 20, 20), -1)
    cv2.putText(
        annotated_img,
        f"GREEN = Present (Score >= {score_threshold:.3f})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 220, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated_img,
        f"RED   = Absent  (Score <  {score_threshold:.3f})",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    return annotated_img, results


def run_pipeline_for_image(
    cad_path: Path,
    mask_path: Path,
    real_path: Path,
    json_path: Path,
    output_dir: Path,
    score_threshold: float = 0.030,
    min_visible_pixels: int = 500,
) -> Dict[str, Any]:
    """
    Runs Steps 1-3 for a single real photograph and saves visual + JSON outputs.
    """
    stem = real_path.stem
    print(f"\n=== Processing {real_path.name} ===")

    H, warped_cad, debug = align_cad_to_real(
        cad_path=str(cad_path),
        real_path=str(real_path),
    )

    real_img = cv2.imread(str(real_path))
    stencil_mask = load_stencil_mask(str(mask_path))
    warped_mask = warp_mask_to_real(stencil_mask, H, real_img.shape[:2])

    annotated_result, report_dict = verify_parts_and_visualize(
        real_img=real_img,
        warped_cad=warped_cad,
        warped_mask=warped_mask,
        json_path=str(json_path),
        score_threshold=score_threshold,
        min_visible_pixels=min_visible_pixels,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{stem}_step1_overlay.png"), debug["blended_overlay"])
    cv2.imwrite(str(output_dir / f"{stem}_step3_result.png"), annotated_result)

    report_path = output_dir / f"{stem}_step3_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=4)

    return report_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CAD-to-Real part verification (Steps 1-3)."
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
    parser.add_argument("--out-dir", default="outputs", help="Output directory")
    parser.add_argument("--score-threshold", type=float, default=0.030)
    parser.add_argument("--min-pixels", type=int, default=500)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    all_reports: Dict[str, Any] = {}

    for real_name in args.reals:
        real_path = Path(real_name)
        report = run_pipeline_for_image(
            cad_path=Path(args.cad),
            mask_path=Path(args.mask),
            real_path=real_path,
            json_path=Path(args.json),
            output_dir=out_dir,
            score_threshold=args.score_threshold,
            min_visible_pixels=args.min_pixels,
        )
        all_reports[real_path.name] = report

        absent = [k for k, v in report.items() if v["Status"] == "Absent"]
        print(f"Visible parts: {len(report)} | Absent: {absent}")

    summary_path = out_dir / "summary_report.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=4)
    print(f"\n[SUCCESS] Saved all outputs to '{out_dir}/'.")


if __name__ == "__main__":
    main()
