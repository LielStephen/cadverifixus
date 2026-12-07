# CAD-to-Real Automated Hardware Inspection & 3D Metrology Pipeline

> **Deterministic, zero-GPU CAD-to-Real visual verification engine** that classifies **Present, Absent, Corrupted, and Misplaced** mechanical fasteners on textureless painted hardware against heavy background clutter—grounded in peer-reviewed computer vision formulations and architected to scale into **calibrated 6-DoF PnP + SOTA (SAM 2 / EfficientLoFTR / FoundationPose / PatchCore)** 3D metrology.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-5C3EE8?logo=opencv&logoColor=white)
![Metrics](https://img.shields.io/badge/Metrics-SSIM%20%2B%20GMS%2FGMSD-orange)
![Compute](https://img.shields.io/badge/Compute-CPU--Only%20Deterministic-2ea44f)
![Tests](https://img.shields.io/badge/pytest-4%2F4%20passing-brightgreen)

<p align="center">
  <img src="assets/inspection_montage.png" alt="CAD-to-Real 4-Way Automated Hardware Inspection Montage" width="96%"/>
  <br/>
  <em><strong>Auto-generated 2×2 executive HUD montage</strong> across nominal hardware, missing bolt and washer, rotated/shifted fastener, and damaged bolt head—aligned directly over a high-frequency patterned bedsheet with zero manual cropping.</em>
</p>

---

## Author

- **Registration ID:** `23BCE20073`
- **GitHub:** [@LielStephen](https://github.com/LielStephen)
- **Email:** `lielstephen@gmail.com`

---

## 1. Problem Context & Verified Benchmark Results

Direct visual verification of physical hardware against synthetic 3D CAD renders breaks conventional computer vision pipelines due to four coupled domain challenges:

1. **Background Keypoint Flooding:** Patterned fabric surrounds contain dense high-contrast corners compared to uniform matte-grey painted metal, hijacking unmasked SIFT/ORB matching.
2. **180° Contrast-Polarity Inversion:** Dark metallic CAD renders on pure black (`0, 0, 0`) vs. bright matte-grey hardware on light backgrounds invert silhouette edge gradients, causing signed feature descriptors to collapse.
3. **3D Depth Parallax vs. Planar Misalignment:** Protruding bolt heads and recessed rear-wall slots sit off the front mounting plane; global 2D warps get pulled off-plane while local search windows can mask in-plane fastener rotations unless analyzed directionally.
4. **Mask Label Corruption & Noise Amplification:** Integer `StencilValue` IDs encoded in the Red channel of `.bmp` masks get silently corrupted by bilinear interpolation and 1-pixel rendering anti-aliasing border slivers, while naive per-ROI `NORM_MINMAX` stretches flat sensor noise on empty holes to full scale (`255`).

### End-to-End Quantitative Results Across All 4 Hardware Scenarios (`14` Visible CAD Parts)

| Real Inspection Photo | Defect Ground Truth | Verdict | Flagged Part(s) & Observed Telemetry | Result |
| :--- | :--- | :---: | :--- | :---: |
| **`BG_00.png`** | Nominal assembly (all parts intact) | **PASS** (`14/14 Present`) | Min intact $S_{\text{struct}} = 0.0432$ ($\ge 0.030$), `ECC` $= 0.6606 / 0.5001$ | **PASS** |
| **`BG_00_TestImage.png`** | Missing top-right bolt & washer | **FAIL** (`2 Absent`) | `large_washer_1` ($S_{\text{struct}}=0.0006$, $R_E=0.0305$, $\overline{\text{GMS}}=0.5337$), `hex nut ...1.021` ($S_{\text{struct}}=0.0001$, $R_E=0.0064$, $\overline{\text{GMS}}=0.4323$) | **PASS** |
| **`BG_00_TestImage2.png`** | Rotated/shifted top-right fastener | **FAIL** (`2 Misplaced`) | `large_washer_1` (`rot_gain=0.1434`, $d=1.343\text{ mm}$), `hex nut ...1.021` (`rot_gain=0.0922`, $d=1.343\text{ mm}$) | **PASS** |
| **`BG_00_TestImage3.png`** | Corrupted top-left bolt head | **FAIL** (`1 Corrupted`) | `hex nut ...1.017` ($S_{\text{struct}}=0.0255 < 0.030$, $\overline{\text{GMS}}=0.4966$ vs. $0.6081$ nominal); surrounding `large_washer_4` remains `Present` | **PASS** |

---

## 2. System Architecture (Implemented Pipeline — Steps 1–3)

```mermaid
flowchart LR
    A["CAD Render FG-00"] --> B["CADReferenceCache Static Mask Denoise and Pyramid"]
    C["Real Photo BG-00"] --> D["Unsigned Log-Gradient Magnitude"]
    B --> E["Stage 1 Coarse Masked ZNCC at 1-8 Scale"]
    D --> E
    E --> F["Stage 2 Multi-Scale ECC Homography 0.25x to 0.50x"]
    B --> H["Nearest-Neighbor Stencil Mask Warp"]
    F --> H
    F --> I["Warped CAD Image"]
    I --> S1["Full-Frame Sobel Gx Gy Mag"]
    C --> S2["Full-Frame Sobel Gx Gy Mag"]
    H --> K["4-Way Evaluator SSIM GMS-GMSD Energy and Orientation"]
    S1 --> K
    S2 --> K
    K --> L["HUD Overlays JSON Telemetry and 2x2 Montage"]
```

---

## 3. Mathematical Foundations & Literature Mapping

Every algorithmic component maps directly to peer-reviewed formulations designed for textureless industrial perception:

### 3.1 Polarity-Invariant Log-Gradient Representation (`compute_log_gradient`)
Following gradient-response representations for textureless 3D CAD industrial detection ([Hinterstoisser et al., 2012](#7-references)), both synthetic CAD renders and real photographs are mapped into unsigned log-compressed Sobel gradient magnitude space:

$$G_x = S_x * (G_\sigma * I), \qquad G_y = S_y * (G_\sigma * I)$$

$$G_{\log}(x,y) = \ln\left(1 + \sqrt{G_x(x,y)^2 + G_y(x,y)^2}\right)$$

Taking the unsigned magnitude removes $180^\circ$ contrast-polarity flips across silhouette edges, while $\ln(1+\cdot)$ compresses extreme background edge peaks so subtle matte-grey metallic bevels retain discriminative weight.

### 3.2 Coarse Scale/Rotation-Aware Masked ZNCC (`align_cad_to_real`, Stage 1)
To exclude patterned background clutter from template correlation ([Padfield, 2012](#7-references)), Stage 1 maximizes masked zero-mean normalized cross-correlation over binary CAD foreground support $M(x,y) \in \{0,1\}$ across scale/rotation candidates at $1/8\times$ resolution:

$$\text{ZNCC}_M(u,v) = \frac{\sum_{(x,y)\in\Omega} M(x,y)\,(T(x,y)-\bar{T}_M)\,(R(x+u,y+v)-\bar{R}_{M,u,v})}{\sqrt{\sum_{(x,y)\in\Omega} M(x,y)\,(T(x,y)-\bar{T}_M)^2 \sum_{(x,y)\in\Omega} M(x,y)\,(R(x+u,y+v)-\bar{R}_{M,u,v})^2}}$$

### 3.3 Multi-Scale 8-DoF ECC Homography Refinement (`align_cad_to_real`, Stage 2)
Stage 2 refines $H \in \mathbb{P}^2$ coarse-to-fine ($0.25\times$ full silhouette $\to 0.50\times$ front-plate mask) by maximizing the Enhanced Correlation Coefficient ([Evangelidis & Psarakis, 2008](#7-references)), invariant to affine photometric differences:

$$\rho(\mathbf{p}) = \frac{\bar{\mathbf{i}}_r^\top \bar{\mathbf{i}}_w(\mathbf{p})}{\|\bar{\mathbf{i}}_r\|_2 \|\bar{\mathbf{i}}_w(\mathbf{p})\|_2}, \qquad H_s = S H S^{-1}, \qquad S = \mathrm{diag}(s, s, 1)$$

Masking the CAD template in `cv2.findTransformECC` guarantees zero bedsheet pixels enter the warp Jacobian, while retaining the rigid top front-plate horizontal edge inside `front_mask` prevents missing/corrupted fasteners from pulling `0.50x` ECC off-plane.

### 3.4 Floor-Capped Gradient SSIM, GMS/GMSD & Orientation Analysis (`evaluate_part_structural_metrics`)
For each denoised stencil region $M_k$ ($\ge 500$ connected pixels at 12MP), four complementary structural and positional metrics are evaluated from single-pass full-frame Sobel maps:

1. **Floor-Capped Gradient SSIM & Masked Gradient Energy Ratio:**

$$G_{\text{u8}}(x,y) = \mathrm{clip}\left(\frac{G(x,y)}{\max(P_{99.5}(G), \tau_{\text{floor}})} \cdot 255,\; 0,\; 255\right), \quad \tau_{\text{floor}} = 25.0$$

$$R_E = \frac{\frac{1}{|M_k|}\sum_{(x,y)\in M_k} G_{\text{real}}(x,y)}{\frac{1}{|M_k|}\sum_{(x,y)\in M_k} G_{\text{cad}}(x,y) + \epsilon}, \qquad S_{\text{struct}} = \max\left(0,\, \mathrm{SSIM}(G_{\text{u8}}^{\text{cad}}, G_{\text{u8}}^{\text{real}})\right) \cdot \min(R_E, 1.0)$$

2. **Analytic Gradient Magnitude Similarity & Deviation — GMS / GMSD ([Xue et al., 2014](#7-references)):**
   Evaluated directly in raw gradient space with stability constant $c = 170.0$:

$$\text{GMS}(i) = \frac{2\, m_{\text{cad}}(i)\, m_{\text{real}}(i) + c}{m_{\text{cad}}(i)^2 + m_{\text{real}}(i)^2 + c}, \qquad \text{GMSD} = \sqrt{\frac{1}{|M_k|}\sum_{i\in M_k} \left(\text{GMS}(i) - \overline{\text{GMS}}\right)^2}$$

3. **Signed Orientation Correlation Gain (Catching Rotated/Misplaced Fasteners in `BG_00_TestImage2.png`):**
   Computes 18-bin magnitude-weighted Sobel orientation histograms over $[0^\circ, 360^\circ)$ and evaluates circular cross-correlation gain alongside zero-vs-shifted NCC and physical displacement $\Delta p = \sqrt{\Delta x^2 + \Delta y^2}$ in pixels and millimeters (`mm_per_pixel` from `--cad-width-mm`).

---

## 4. Measured Runtime Efficiency (`3024 × 4032` 12MP Images)

| Configuration | Batch Total (`4` Images) | Per-Image Total | Step 2 Verification | Key Optimizations |
| :--- | :---: | :---: | :---: | :--- |
| **Initial Uncached Baseline** | `82.150 s` | `14.80 s – 24.52 s` | Per-ROI Sobel + 32 mask scans | Reloaded CAD & ran 32 connected-component scans per photo |
| **v2.0 Cached + Full-Frame Sobel** | **`44.034 s`** | **`8.98 s – 11.18 s`** | **`1.66 s – 1.75 s`** | `576.6 ms` one-time CAD cache + single-pass Sobel slicing |

---

## 5. Quickstart, CLI & Automated Testing

### Installation

```bash
git clone https://github.com/LielStephen/cad-to-real-part-verification.git
cd cad-to-real-part-verification
pip install -r requirements.txt
```

### Run Full 4-Way Batch Inspection

```bash
python verify_cad_to_real.py \
  --cad FG_00.png \
  --mask Mask_00_00.bmp \
  --json 0000.json \
  --reals BG_00.png BG_00_TestImage.png BG_00_TestImage2.png BG_00_TestImage3.png \
  --cad-width-mm 150.0 \
  --output-dir outputs
```

Optional flags: `--verify-scale 0.5` for lower-resolution verification on edge CPUs, or `--rotation-search` to enable `[-10, -5, 0, +5, +10]` deg coarse rotation search.

### Run Automated Mathematical-Invariant & 4-Scenario Regression Suite

```bash
python -m pytest -v
```

Observed suite result: **`4 passed in 44.51s`** (covers nearest-neighbor integer ID preservation, synthetic GMS/energy defect invariants, CAD anti-aliasing speckle denoising, and all four real hardware scenarios).

---

## 6. Problem Statement 2: Architecture for 3D Location & Millimeter Metrology

To extend from 2D 4-way screening to sub-millimeter 3D positional and dimensional gauging (eliminating depth parallax between protruding bolts, front plates, and recessed walls), the pipeline upgrades cleanly to a calibrated 6-DoF + SOTA perception stack:

```mermaid
flowchart TD
    R["Real Inspection Photo"] --> U["Undistort via ChArUco Calibration K and D"]
    U --> S["SAM 2 Zero-Shot Box and Sub-Pixel Part Contours"]
    CAD["CAD Render and 3D Mesh"] --> L["EfficientLoFTR or FoundationPose 6D Matching"]
    S --> L
    L --> P["6-DoF Pose Estimation via EPnP RANSAC and LM"]
    P --> V1["PatchCore Coreset Anomaly Scoring"]
    P --> V2["Ray-Plane 3D Metric Metrology in mm"]
    V1 --> J["Tolerance Engine and Metrology JSON Report"]
    V2 --> J
```

- **Camera Calibration & 6-DoF Pose Estimation (EPnP + LM):** Given calibrated intrinsics $K$, distortion vector $D$, and $n$ 3D-to-2D CAD-to-Real correspondences $(\mathbf{X}_i \in \mathbb{R}^3, \mathbf{u}_i \in \mathbb{R}^2)$, EPnP ([Lepetit et al., 2008](#7-references)) initializes $(R, \mathbf{t})$ in $O(n)$ time followed by Levenberg–Marquardt reprojection refinement, while render-and-compare estimators like MegaPose ([Labbé et al., 2022](#7-references)) and FoundationPose ([Wen et al., 2023](#7-references); BOP 2024 [Nguyen et al., 2025](#7-references)) handle unseen CAD parts under extreme angles.
- **Parallax-Free Metric Displacement ($\Delta_{\text{mm}}$):** Back-projecting an observed centroid $\tilde{\mathbf{u}}_{\text{obs}}$ along its calibrated ray onto the posed CAD plane $(\mathbf{n}_{\text{cam}}, d_{\text{cam}})$ yields exact physical displacement in millimeters:

$$\lambda = \frac{d_{\text{cam}}}{\mathbf{n}_{\text{cam}}^\top K^{-1}\tilde{\mathbf{u}}_{\text{obs}}}, \qquad \mathbf{X}_{\text{obs}} = \hat{R}^\top\left(\lambda K^{-1}\tilde{\mathbf{u}}_{\text{obs}} - \hat{\mathbf{t}}\right), \qquad \Delta_{\text{mm}} = \|\mathbf{X}_{\text{obs}} - \mathbf{X}_{\text{CAD}}^{\text{nominal}}\|_2$$

- **2024 SOTA Upgrades:** **SAM 2** ([Ravi et al., 2024](#7-references)) for zero-shot foreground & sub-pixel contour gauging, **LoFTR / Efficient LoFTR** ([Sun et al., 2021](#7-references); [Wang et al., 2024](#7-references)) for dense textureless matching, and **PatchCore** ([Roth et al., 2022](#7-references)) for coreset anomaly scoring aligned with T-LESS ([Hodan et al., 2017](#7-references)) and MVTec AD ([Bergmann et al., 2019](#7-references); [Liu et al., 2023](#7-references)).

---

## 7. References

1. Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* IEEE/CVF CVPR, 9584–9592.
2. Evangelidis, G. D., & Psarakis, E. Z. (2008). *Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization.* IEEE TPAMI, 30(10), 1858–1865.
3. Hinterstoisser, S., Cagniart, C., Ilic, S., et al. (2012). *Gradient Response Maps for Real-Time Detection of Textureless Objects.* IEEE TPAMI, 34(5), 876–888.
4. Hodan, T., Haluza, P., Obdrzalek, S., et al. (2017). *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-Less Objects.* IEEE WACV, 880–888.
5. Labbé, Y., Manuelli, L., Mousavian, A., et al. (2022). *MegaPose: 6D Pose Estimation of Novel Objects via Render & Compare.* arXiv:2212.06870.
6. Lepetit, V., Moreno-Noguer, F., & Fua, P. (2008). *EPnP: An Accurate O(n) Solution to the PnP Problem.* IJCV, 81(2), 155–166.
7. Liu, J., Xie, G., Wang, J., et al. (2023). *Deep Industrial Image Anomaly Detection: A Survey.* Machine Intelligence Research, 21(1), 104–135.
8. Nguyen, V. N., Tyree, S., Guo, A., et al. (2025). *BOP Challenge 2024 on Model-Based and Model-Free 6D Object Pose Estimation.* arXiv:2504.02812.
9. Padfield, D. (2012). *Masked Object Registration in the Fourier Domain.* IEEE TIP, 21(5), 2706–2718.
10. Ravi, N., Gabeur, V., Hu, Y.-T., et al. (2024). *SAM 2: Segment Anything in Images and Videos.* arXiv:2408.00714.
11. Roth, K., Pemula, L., Zepeda, J., et al. (2022). *Towards Total Recall in Industrial Anomaly Detection (PatchCore).* IEEE/CVF CVPR, 14298–14308.
12. Sun, J., Shen, Z., Wang, Y., Bao, H., & Zhou, X. (2021). *LoFTR: Detector-Free Local Feature Matching with Transformers.* IEEE/CVF CVPR, 8918–8927.
13. Wang, Y., He, X., Peng, S., Tan, D., & Zhou, X. (2024). *Efficient LoFTR: Semi-Dense Local Feature Matching with Sparse-Like Speed.* arXiv:2403.04765.
14. Wen, B., Yang, W., Kautz, J., & Birchfield, S. (2023). *FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects.* arXiv:2312.08344.
15. Xue, W., Zhang, L., Mou, X., & Bovik, A. C. (2014). *Gradient Magnitude Similarity Deviation: A Highly Efficient Perceptual Image Quality Index.* IEEE TIP, 23(2), 684–695.
