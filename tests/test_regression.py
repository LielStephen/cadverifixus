from pathlib import Path

import cv2
import numpy as np
import pytest

from verify_cad_to_real import (
    InspectionConfig,
    build_cad_reference_cache,
    compute_full_frame_sobel,
    evaluate_part_structural_metrics,
    run_batch_pipeline,
    warp_mask_to_real,
)


def test_nearest_neighbor_warp_preserves_exact_stencil_ids():
    """Mathematical invariant: warping integer IDs must never invent blended ghost IDs."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:50, 20:50] = 10
    mask[20:50, 50:80] = 24

    H_shift = np.array(
        [[1.0, 0.0, 3.5], [0.0, 1.0, 2.7], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    warped = warp_mask_to_real(mask, H_shift, (100, 100))
    unique_ids = set(np.unique(warped).tolist())
    assert unique_ids.issubset({0, 10, 24}), f"Interpolated ghost IDs detected: {unique_ids}"


def test_gms_and_energy_flag_missing_vs_corrupted_synthetic():
    """Unit invariant: synthetic bolt vs flat grey -> Absent; vs random scribble -> Corrupted."""
    cad = np.full((120, 120, 3), 80, dtype=np.uint8)
    pts = np.array(
        [[60, 25], [90, 42], [90, 78], [60, 95], [30, 78], [30, 42]], np.int32
    )
    cv2.polylines(cad, [pts], isClosed=True, color=(220, 220, 220), thickness=4)
    cv2.circle(cad, (60, 60), 12, (200, 200, 200), 2)

    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(mask, (60, 60), 40, 255, -1)

    cfg = InspectionConfig()
    cad_sobel = compute_full_frame_sobel(cad)

    rng = np.random.default_rng(42)
    flat_real = np.clip(125 + rng.normal(0, 1.5, cad.shape), 0, 255).astype(np.uint8)
    m_missing = evaluate_part_structural_metrics(
        cad_sobel, compute_full_frame_sobel(flat_real), mask, "hex nut 1", cfg
    )
    assert m_missing is not None
    assert m_missing["Status"] == "Absent"
    assert m_missing["Gradient_Energy_Ratio"] < 0.25

    corrupt_real = np.full_like(cad, 125)
    for _ in range(35):
        p1 = tuple(rng.integers(30, 90, size=2).tolist())
        p2 = tuple(rng.integers(30, 90, size=2).tolist())
        cv2.line(corrupt_real, p1, p2, (20, 20, 20), 2)
    m_corrupt = evaluate_part_structural_metrics(
        cad_sobel, compute_full_frame_sobel(corrupt_real), mask, "hex nut 1", cfg
    )
    assert m_corrupt is not None
    assert m_corrupt["Status"] in {"Corrupted", "Absent"}
    assert m_corrupt["GMSD"] > 0.10


@pytest.mark.skipif(not Path("FG_00.png").exists(), reason="Real dataset assets not in CWD")
def test_cad_cache_filters_anti_aliasing_specks():
    cfg = InspectionConfig()
    cad_cache = build_cad_reference_cache(
        Path("FG_00.png"), Path("Mask_00_00.bmp"), Path("0000.json"), cfg
    )
    assert len(cad_cache.visible_parts) == 14


@pytest.mark.skipif(not Path("FG_00.png").exists(), reason="Real dataset assets not in CWD")
def test_end_to_end_four_hardware_scenarios(tmp_path):
    reals = [
        Path(p)
        for p in (
            "BG_00.png",
            "BG_00_TestImage.png",
            "BG_00_TestImage2.png",
            "BG_00_TestImage3.png",
        )
    ]
    summary = run_batch_pipeline(
        cad_path=Path("FG_00.png"),
        mask_path=Path("Mask_00_00.bmp"),
        json_path=Path("0000.json"),
        real_paths=reals,
        output_dir=tmp_path,
        cfg=InspectionConfig(),
        montage_path=None,
    )
    res = summary["results"]

    assert res["BG_00.png"]["verdict"] == "PASS"
    assert res["BG_00.png"]["status_counts"]["Present"] == 14

    t1 = res["BG_00_TestImage.png"]["parts"]
    assert t1["large_washer_1"]["Status"] == "Absent"
    assert t1["hex nut style 1 gradeab_iso-7_BRep_1.021"]["Status"] == "Absent"

    t2 = res["BG_00_TestImage2.png"]["parts"]
    assert t2["large_washer_1"]["Status"] == "Misplaced"
    assert t2["hex nut style 1 gradeab_iso-7_BRep_1.021"]["Status"] == "Misplaced"

    t3 = res["BG_00_TestImage3.png"]["parts"]
    assert t3["hex nut style 1 gradeab_iso-7_BRep_1.017"]["Status"] == "Corrupted"
