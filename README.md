# CAD-to-Real Automated Hardware Inspection & 3D Metrology Pipeline

> **Deterministic, zero-GPU CAD-to-Real visual verification** engineered to classify **Present, Absent, Corrupted, and Misplaced** mechanical fasteners under heavy background clutter and severe synthetic-to-real appearance gaps, paired with a **6-DoF PnP + SOTA (SAM 2 / EfficientLoFTR / PatchCore)** architectural roadmap for millimeter-accurate metrology.

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?logo=opencv&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-SSIM-orange)
![Tests](https://img.shields.io/badge/pytest-5%2F5%20passing-brightgreen)
![Compute](https://img.shields.io/badge/Compute-CPU--Only%20Deterministic-brightgreen)

<p align="center">
  <img src="assets/inspection_montage.png" alt="CAD-to-Real Inspection Results across 4 Hardware Test Cases" width="95%"/>
  <br/>
  <em>End-to-end 4-way inspection across nominal hardware, missing bolt and washer, rotated/shifted fastener, and damaged bolt head on a high-frequency patterned bedsheet with zero manual cropping.</em>
</p>

---

## Author

- **Registration ID:** `23BCE20073`
- **GitHub:** [@LielStephen](https://github.com/LielStephen)
- **Email:** `lielstephen@gmail.com`

---

## 1. Verified 4-Way Results Across All Scenarios (`14` Visible CAD Parts)

| Real Test Image | Defect Scenario | 4-Way Classification | Flagged Part(s) & Observed Telemetry | Outcome |
| :--- | :--- | :--- | :--- | :---: |
| **`BG_00.png`** | Nominal assembly (all parts intact) | **14 / 14 Present** | Min intact `Structural_Score` is `0.0403` (`>= 0.030`) | **PASS** |
| **`BG_00_TestImage.png`** | Missing top-right bolt & washer | **2 Absent**, 12 Present | `large_washer_1` (`0.0006`, `energy=0.0306`), `hex nut ...1.021` (`0.0001`, `energy=0.0064`) | **PASS** |
| **`BG_00_TestImage2.png`** | Rotated/shifted top-right fastener | **2 Misplaced**, 12 Present | `large_washer_1` (`rot_gain=0.1462`, `shift=1.345 mm`), `hex nut ...1.021` (`rot_gain=0.0921`, `shift=1.345 mm`) | **PASS** |
| **`BG_00_TestImage3.png`** | Corrupted top-left bolt head | **1 Corrupted**, 13 Present | `hex nut ...1.017` (`0.0245 < 0.030`, `energy=0.6538`); washer stays `Present` | **PASS** |

---

## 2. System Architecture (Implemented Pipeline — Steps 1–3)

```mermaid
flowchart LR
    A["CAD Render FG-00"] --> B["CADReferenceCache Static Mask Denoise and Pyramid"]
    C["Real Photo BG-00"] --> D["Unsigned Log-Gradient Magnitude"]
    B --> E["Stage 1 Coarse Masked NCC at 1-8 Scale"]
    D --> E
    E --> F["Stage 2 Multi-Scale ECC Homography 0.25x to 0.50x"]
    B --> H["Nearest-Neighbor Stencil Mask Warp"]
    F --> H
    F --> I["Warped CAD Image"]
    I --> S1["Full-Frame Sobel Gx Gy Mag"]
    C --> S2["Full-Frame Sobel Gx Gy Mag"]
    H --> K["4-Way Evaluator SSIM Energy Ratio and Orientation"]
    S1 --> K
    S2 --> K
    K --> L["Annotated Overlays and JSON Telemetry"]
```

### First-Principles Engineering Decisions (Why Naive Baselines Fail)

| Failure Mode Observed | What Naive Pipelines Do | Engineered Solution in This Repo | Why It Works |
| :--- | :--- | :--- | :--- |
| **Patterned bedsheet floods keypoints** | Run SIFT / ORB on raw real image | Masked CAD silhouette + coarse log-gradient NCC + masked 2-stage ECC | Zero background pixels enter correlation or Homography optimization. |
| **CAD vs. Real polarity inversion** | Match raw grayscale or signed SIFT | Unsigned log-compressed Sobel magnitude `log1p(sqrt(Gx^2 + Gy^2))` | Invariant to dark-on-black CAD vs. grey-on-bedsheet brightness inversions. |
| **3D depth parallax distorts bolts** | Single Homography over full 3D box | Two-stage ECC (`0.25x` full box to `0.50x` front plate) + `±12 px` fastener tolerance | Locks planar Homography onto the front mounting face instead of recessed back-wall slots. |
| **Blended fake stencil IDs** | Load grayscale & warp with `INTER_LINEAR` | Extract Red channel (BGR index `2`) + warp strictly with `cv2.INTER_NEAREST` | Preserves exact integer `StencilValue` IDs (`1..32`) without creating blended ghost parts. |
| **1-px rendering AA border specks** | Extract bbox directly from `mask == id` | Static CAD-space connected-component denoising (`min_pixels=500` at 12MP) | Eliminates sub-millimeter border slivers; cleanly isolates the `14` visible CAD parts. |
| **Noise stretching on empty holes** | `cv2.normalize(..., NORM_MINMAX)` per ROI | Floor-capped scale `max(p99.5, 25.0)` + masked Gradient Energy Ratio | Missing bolts (`0.0001–0.0006`) stay near zero instead of stretching paint grain to `255`. |
| **Rotated fasteners pass presence check** | Unsigned gradient SSIM with `±12 px` search | `[0, 360)` signed orientation correlation gain + zero-vs-shifted NCC | Catches in-plane fastener rotation/shift in `BG_00_TestImage2.png` as `Misplaced`. |

---

## 3. Measured Runtime Efficiency (`3024 × 4032` 12MP Images)

| Configuration | Batch Total (`4` Images) | Per-Image Total | Step 2 Verification | Key Optimizations |
| :--- | :---: | :---: | :---: | :--- |
| **Initial Uncached Baseline** | `82.150 s` | `14.80 s – 24.52 s` | Per-ROI Sobel + 32 mask scans | Reloaded CAD & ran 32 connected-component scans per photo |
| **Optimized (`CADReferenceCache`)** | **`52.781 s`** | **`10.80 s – 15.20 s`** | **`1.22 s – 1.94 s`** | `470 ms` one-time CAD cache + single-pass full-frame Sobel slicing |

---

## 4. Target 3D Metrology Architecture (Problem Statement 2 Roadmap)

Upgrading from 2D 4-way inspection to millimeter-accurate location (`Δx, Δy, Δz`) and dimensional tolerance checks requires replacing planar homographies with calibrated 6-DoF 3D geometry:

```mermaid
flowchart TD
    R["Real Inspection Photo"] --> U["Undistort via Camera Calibration K and D"]
    U --> S["SAM 2 Zero-Shot Foreground and Part Contours"]
    CAD["CAD Render, 3D Mesh, and Depth Buffer"] --> L["EfficientLoFTR Dense Cross-Domain Matching"]
    S --> L
    L --> P["6-DoF Pose Estimation via EPnP, RANSAC, and LM"]
    P --> V1["PatchCore Coreset Anomaly Heatmap"]
    P --> V2["Ray-Cast 2D Contours onto 3D CAD Planes in mm"]
    V1 --> J["Tolerance Decision Engine and Metrology JSON"]
    V2 --> J
```

| Stage | Current CPU Baseline (Steps 1–3) | Target Industrial Upgrade (Step 4) | Engineering Gain |
| :--- | :--- | :--- | :--- |
| **Segmentation** | CAD foreground mask + coarse template | **SAM 2** (+ GroundingDINO) | Zero-shot clutter removal and sub-pixel contours for diameter/width gauging |
| **Matching** | Log-gradient NCC + Multi-Scale ECC | **LoFTR / EfficientLoFTR** | Dense transformer matching across textureless painted metal and `> 20 deg` tilts |
| **3D Geometry** | 2D Homography + local shift tolerance | **6-DoF PnP** (`solvePnPRansac` + `LM`) | Simultaneous metric alignment across protruding bolts and recessed inner walls |
| **Defect Scoring** | Floor-capped Gradient SSIM + Energy + Orientation | **PatchCore** (DINOv2 / WideResNet-50) | Pixel-level anomaly maps for subtle scratches, paint chips, and stripped heads |

---

## 5. Quickstart & Regression Testing

```bash
git clone https://github.com/LielStephen/cad-to-real-part-verification.git
cd cad-to-real-part-verification
pip install -r requirements.txt

# Run 4-way inspection across all 4 hardware photos
python verify_cad_to_real.py

# Run automated pytest regression suite (5/5 passing in 47.85s)
python -m pytest -v
```

### Repository Structure

```text
.
├── verify_cad_to_real.py        # Cached CAD alignment, full-frame Sobel & 4-way inspection CLI
├── tests/
│   └── test_regression.py       # Automated pytest suite covering Nominal, Absent, Misplaced & Corrupted
├── assets/
│   └── inspection_montage.png   # 2x2 visual inspection summary across all 4 test cases
├── outputs/
│   ├── summary_report.json      # Combined batch telemetry, timings & pixel/mm shifts
│   └── *_step3_result.png       # Per-image color-coded 4-way contour overlays
├── FG_00.png                    # Synthetic 3D CAD render (3024x4032)
├── Mask_00_00.bmp               # Red-channel StencilValue segmentation mask
├── 0000.json                    # StencilValue ID to CAD part name mapping
├── BG_00*.png                   # Baseline and defect test hardware photographs
├── requirements.txt             # Python dependencies
└── README.md
```
