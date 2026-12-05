# CAD-to-Real Part Verification & 3D Metrology Architecture

An end-to-end computer vision inspection pipeline that aligns synthetic 3D CAD renders and segmentation stencil masks onto real-world hardware photographs to verify fastener presence, detect surface/head corruption, and outline the production 3D metrology roadmap.

---

## Author

- **Registration ID:** `23BCE20073`
- **GitHub:** [@LielStephen](https://github.com/LielStephen)
- **Email:** `lielstephen@gmail.com`

---

## Engineering Challenges Solved

Inspecting painted matte-grey metal assemblies against synthetic CAD renders introduces four core vision challenges:

1. **High-Frequency Background Clutter** — Patterned fabric and surrounding desk surfaces contain thousands of high-contrast corners that overwhelm unmasked local keypoint detectors compared to smooth painted metal.
2. **CAD-to-Real Domain Gap & Gradient Polarity Inversion** — The CAD render (`FG_00.png`) is dark blue with procedural rust noise on a pure black void, whereas real hardware (`BG_00*.png`) is smooth bright matte grey on a bright patterned surface. Standard signed-gradient descriptors like SIFT invert across outer silhouettes and collapse into many-to-one matches on high-contrast background edges.
3. **Stencil Mask Encoding & Anti-Aliasing Artifacts** — Part IDs (`1..32` in `0000.json`) are stored in the **Red channel** (BGR index `2`) of `Mask_00_00.bmp`. Rendering anti-aliasing creates 1-pixel intermediate ID specks along part borders that produce phantom components and inflate bounding boxes unless filtered by connected-component area.
4. **3D Depth Parallax vs. Missing/Corrupted Fasteners** — Protruding bolt heads and interior/side-wall fasteners sit at different 3D depths than the front plate, while test cases exhibit both completely missing fasteners (`BG_00_TestImage.png`) and corrupted/damaged bolt heads (`BG_00_TestImage3.png`).

---

## System Architecture

### Implemented Pipeline (Steps 1–3 — CPU-Only, Deterministic)

```mermaid
flowchart LR
    A["CAD Render (FG_00.png)"] --> B["Binary Foreground Mask & Log-Gradient"]
    C["Real Photo (BG_00*.png)"] --> D["Log-Gradient Magnitude"]
    B --> E["Stage 1 Coarse Masked NCC (1/8 Scale)"]
    D --> E
    E --> F["Stage 2 Multi-Scale ECC Homography (0.25x Full -> 0.50x Front Plate)"]
    G["Stencil Mask (Mask_00_00.bmp, Red Ch)"] --> H["Nearest-Neighbor Warp (INTER_NEAREST)"]
    F --> H
    F --> I["Warped CAD Image"]
    H --> J["Connected-Component Denoising (>= 500 px)"]
    J --> K["Floor-Capped Gradient SSIM (+-12 px Tolerance) & Masked Energy Ratio"]
    I --> K
    D -.-> K
    K --> L["Annotated Overlays & JSON Reports (outputs/)"]
```

#### Step 1 — Robust Cross-Domain Alignment (`align_cad_to_real`)
- **Why SIFT+FLANN was replaced:** One-way SIFT matching collapsed CAD texture descriptors onto single high-contrast points along the book/bedsheet boundary (`0%` reliable homographies).
- **Solution:** Computes unsigned log-compressed Sobel gradient magnitudes (`log1p(sqrt(Gx^2 + Gy^2))`), runs coarse scale-aware masked Normalized Cross-Correlation (`cv2.TM_CCOEFF_NORMED`) at `1/8` resolution to lock onto the assembly silhouette, and refines an 8-DoF Homography (`cv2.MOTION_HOMOGRAPHY`) via two-stage ECC (`0.25x` full assembly → `0.50x` front-plate focused mask).

#### Step 2 — Stencil Warping & Structural Verification (`compute_part_structural_metrics`)
- **Exact Label Preservation:** Warps the Red-channel mask with `cv2.INTER_NEAREST` so integer `StencilValue` IDs are never blended.
- **Anti-Aliasing Suppression (`extract_part_bbox`):** Connected-component filtering (`min_pixels=500`) eliminates stray 1-pixel border artifacts, isolating the **14** genuinely visible CAD parts.
- **Floor-Capped Gradient SSIM & Energy Ratio:** Replaces raw `NORM_MINMAX` (which stretches flat sensor noise to `255`) with percentile floor normalization (`max(p99.5, 25.0)`), adds `±12 px` local search tolerance for fasteners to handle 3D parallax, and scores each part via:
  $$\text{Structural\_Score} = \max(0, \text{Gradient\_SSIM}) \times \min(\text{Gradient\_Energy\_Ratio}, 1.0)$$
  evaluated against `score_threshold = 0.030`.

#### Step 3 — Visual Diagnostics & Structured Telemetry (`verify_parts_and_visualize`)
- Draws Green (`Present`) and Red (`Absent`) part contours with per-part scores directly onto the real photograph and exports per-image (`outputs/*_step3_report.json`) and combined (`outputs/summary_report.json`) JSON reports.

---

### Target 3D Metrology Architecture (Problem Statement 2 Roadmap)

Upgrading from 2D presence/absence inspection to millimeter-accurate location (`Δx, Δy`) and dimensional tolerance checks requires replacing planar homographies with calibrated 6-DoF 3D vision:

```mermaid
flowchart TD
    R["Real Inspection Photo"] --> U["Undistort via Camera Calibration (K, D)"]
    U --> S["SAM / SAM 2 Foreground & Part Mask Segmentation"]
    CAD["CAD Render + 3D Mesh + Z-Buffer"] --> L["LoFTR / EfficientLoFTR Dense Cross-Domain Matching"]
    S --> L
    L --> P["6-DoF Pose Estimation (EPnP + RANSAC + LM Refinement)"]
    P --> V1["Anomaly & Defect Check (PatchCore Memory Bank)"]
    P --> V2["3D Metric Metrology (Ray-Cast Contours onto CAD Surface Planes)"]
    V1 --> J["Tolerance Decision Engine & Structured JSON Report"]
    V2 --> J
```

| Pipeline Stage | Current Baseline (Steps 1–3) | Target Industrial Upgrade (Step 4) | Engineering Gain |
| :--- | :--- | :--- | :--- |
| **Foreground & Part Isolation** | CAD foreground mask + coarse template search | **SAM / SAM 2** (+ GroundingDINO) | Zero-shot clutter removal and sub-pixel part contours for dimensional gauging |
| **Cross-Domain Matching** | Log-gradient NCC + Multi-Scale ECC | **LoFTR / EfficientLoFTR** | Transformer cross-attention establishes dense correspondences on textureless painted metal |
| **3D Geometry** | Planar 2D Homography + local shift tolerance | **6-DoF PnP (`solvePnPRansac` + `LM`)** | Simultaneous alignment across protruding bolts and recessed interior walls in metric mm |
| **Defect Detection** | Floor-capped Gradient SSIM + Energy Ratio | **PatchCore** (DINOv2 / WideResNet-50) | Pixel-level anomaly heatmaps for subtle scratches, stripped heads, and missing washers |

---

## Verified Benchmark Results

Evaluated across all 4 workspace images (`14` visible CAD parts per image; minimum intact `Structural_Score` observed across all runs is `0.0397`):

| Test Case | Coarse NCC | ECC (`0.25x` / `0.50x`) | Visible Parts | Flagged `Absent` | Verified Outcome |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `BG_00.png` | `0.659` | `0.6532` / `0.4745` | `14` | None | Baseline all-present assembly passes (`0` false positives) |
| `BG_00_TestImage.png` | `0.616` | `0.6017` / `0.3740` | `14` | `large_washer_1` (`0.0006`), `hex nut ...1.021` (`0.0001`) | Correctly catches missing top-right washer & bolt |
| `BG_00_TestImage2.png` | `0.660` | `0.6605` / `0.4742` | `14` | None | Physically present (slightly rotated/shifted) fastener passes presence check |
| `BG_00_TestImage3.png` | `0.660` | `0.6583` / `0.4699` | `14` | `hex nut ...1.017` (`0.0249`) | Correctly catches corrupted top-left bolt head while retaining surrounding `large_washer_4` |

### Visual Inspection Outputs

| Baseline (`BG_00.png`) | Missing Fastener (`BG_00_TestImage.png`) |
| :---: | :---: |
| ![BG_00 Result](outputs/BG_00_step3_result.png) | ![BG_00_TestImage Result](outputs/BG_00_TestImage_step3_result.png) |

| Shifted Fastener (`BG_00_TestImage2.png`) | Corrupted Bolt (`BG_00_TestImage3.png`) |
| :---: | :---: |
| ![BG_00_TestImage2 Result](outputs/BG_00_TestImage2_step3_result.png) | ![BG_00_TestImage3 Result](outputs/BG_00_TestImage3_step3_result.png) |

---

## Quickstart & Repository Structure

```bash
pip install -r requirements.txt
python verify_cad_to_real.py
```

Optional CLI flags:

```bash
python verify_cad_to_real.py --cad FG_00.png --mask Mask_00_00.bmp --json 0000.json --score-threshold 0.030 --min-pixels 500 --out-dir outputs
```

```text
.
├── verify_cad_to_real.py   # Modular Steps 1-3 alignment, verification, and visualization CLI
├── 0000.json               # StencilValue ID to CAD part name mapping
├── FG_00.png               # Synthetic 3D CAD render
├── Mask_00_00.bmp          # Red-channel segmentation stencil mask
├── BG_00*.png              # Baseline and defect test hardware photographs
├── requirements.txt        # Python dependencies
└── outputs/                # Step 1 alignment overlays, Step 3 annotated images, and JSON reports
```
