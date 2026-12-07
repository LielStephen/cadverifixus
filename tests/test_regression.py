from pathlib import Path
import cv2
import pytest

from verify_cad_to_real import (
    build_cad_reference_cache,
    load_parts_from_json,
    load_stencil_mask,
    run_pipeline_for_image,
)


@pytest.fixture(scope="module")
def cad_cache():
    cad_bgr = cv2.imread("FG_00.png")
    assert cad_bgr is not None, "FG_00.png must exist in workspace root"
    raw_mask = load_stencil_mask("Mask_00_00.bmp")
    parts_meta = load_parts_from_json("0000.json")
    return build_cad_reference_cache(
        cad_bgr=cad_bgr,
        raw_stencil_mask=raw_mask,
        parts_meta=parts_meta,
        min_pixels=500,
    )


def _defects(bundle):
    return {
        name: info["Status"]
        for name, info in bundle["parts"].items()
        if info["Status"] != "Present"
    }


def test_cad_cache_filters_anti_aliasing_specks(cad_cache):
    assert len(cad_cache.visible_parts) == 14


def test_nominal_baseline_passes_all_parts(cad_cache, tmp_path):
    bundle = run_pipeline_for_image(
        cad_cache=cad_cache,
        real_path=Path("BG_00.png"),
        output_dir=tmp_path,
    )
    assert len(bundle["parts"]) == 14
    assert _defects(bundle) == {}


def test_missing_fastener_flagged_absent(cad_cache, tmp_path):
    bundle = run_pipeline_for_image(
        cad_cache=cad_cache,
        real_path=Path("BG_00_TestImage.png"),
        output_dir=tmp_path,
    )
    assert _defects(bundle) == {
        "large_washer_1": "Absent",
        "hex nut style 1 gradeab_iso-7_BRep_1.021": "Absent",
    }


def test_rotated_fastener_flagged_misplaced(cad_cache, tmp_path):
    bundle = run_pipeline_for_image(
        cad_cache=cad_cache,
        real_path=Path("BG_00_TestImage2.png"),
        output_dir=tmp_path,
    )
    assert _defects(bundle) == {
        "large_washer_1": "Misplaced",
        "hex nut style 1 gradeab_iso-7_BRep_1.021": "Misplaced",
    }


def test_corrupted_bolt_head_flagged_corrupted(cad_cache, tmp_path):
    bundle = run_pipeline_for_image(
        cad_cache=cad_cache,
        real_path=Path("BG_00_TestImage3.png"),
        output_dir=tmp_path,
    )
    assert _defects(bundle) == {
        "hex nut style 1 gradeab_iso-7_BRep_1.017": "Corrupted",
    }
