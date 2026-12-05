# CAD-to-Real Part Verification

Pipeline for aligning a synthetic 3D CAD render (`FG_00.png`) and its red-channel stencil segmentation mask (`Mask_00_00.bmp`) onto real hardware photographs, then verifying part presence via structural gradient comparison.

## Pipeline Overview

1. **Alignment (`align_cad_to_real`)**
   - Extracts CAD foreground mask and computes unsigned log-gradient magnitude maps.
   - Runs coarse scale-aware masked Normalized Cross-Correlation (`1/8` scale) followed by two-stage multi-scale ECC Homography refinement (`0.25x` full assembly, `0.50x` front plate).
2. **Structural Verification (`compute_part_structural_metrics`)**
   - Warps `Mask_00_00.bmp` using `cv2.INTER_NEAREST` and removes 1-pixel anti-aliasing boundary specks via connected-component area filtering.
   - Computes floor-capped Gradient SSIM (`max(p99.5, 25.0)`) with `±12 px` fastener parallax tolerance and masked Gradient Energy Ratio (`Structural_Score = Gradient_SSIM * min(Energy_Ratio, 1.0)`).
3. **Visualization & JSON Reports (`verify_parts_and_visualize`)**
   - Renders Green (`Present`) and Red (`Absent`) contours on each photograph and writes per-image and summary JSON reports into `outputs/`.

## Usage

```bash
pip install -r requirements.txt
python verify_cad_to_real.py
```

Optional CLI flags allow overriding `--cad`, `--mask`, `--json`, `--reals`, `--out-dir`, `--score-threshold`, and `--min-pixels`.
