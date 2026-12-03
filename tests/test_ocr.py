"""Unit tests for EasyOCR single-load reader, multi-line sorting, and postprocessing."""

from __future__ import annotations

import numpy as np

from src.ocr import (
    EasyOCRReader,
    OCRReading,
    apply_position_aware_correction,
    normalize_plate_text,
    process_ocr_reading,
    select_best_ocr_candidate,
)
from src.utils.config_loader import OCRSettings


def _sample_ocr_settings() -> OCRSettings:
    return OCRSettings(
        engine="easyocr",
        languages=("en",),
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        min_confidence=0.45,
        enable_position_aware_correction=True,
        candidate_variants=("original_crop", "gray_clahe"),
    )


def test_easyocr_reader_loads_once_and_sorts_double_line_plate() -> None:
    """Reader factory is invoked only once and double-line plates merge top-to-bottom."""
    init_calls: list[tuple[list[str], bool]] = []

    class _FakeReader:
        def readtext(self, image, allowlist=None, detail=1, paragraph=False):  # noqa: ANN001
            # Return bottom row first intentionally to verify spatial sorting
            return [
                ([[10, 45], [140, 45], [140, 80], [10, 80]], "AB 1234", 0.92),
                ([[12, 5], [120, 5], [120, 38], [12, 38]], "MH 12", 0.96),
            ]

    def _factory(langs: list[str], gpu: bool = False) -> _FakeReader:
        init_calls.append((langs, gpu))
        return _FakeReader()

    reader = EasyOCRReader(
        settings=_sample_ocr_settings(),
        device="cpu",
        reader_factory=_factory,
    )
    img = np.zeros((90, 160, 3), dtype=np.uint8)

    r1 = reader.read_text(img, variant_name="original_crop")
    r2 = reader.read_text(img, variant_name="gray_clahe")

    assert len(init_calls) == 1
    assert r1.raw_text == "MH 12 AB 1234"
    assert 0.90 <= r1.confidence <= 0.96
    assert r2.variant_name == "gray_clahe"


def test_easyocr_reader_thread_safe_single_init() -> None:
    """Concurrent threads initialize EasyOCR reader exactly once without racing."""
    import concurrent.futures
    import time

    init_calls = 0

    class _SlowReader:
        def readtext(self, image, allowlist=None, detail=1, paragraph=False):  # noqa: ANN001
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "DL12AB1234", 0.95)]

    def _slow_factory(langs: list[str], gpu: bool = False) -> _SlowReader:
        nonlocal init_calls
        time.sleep(0.05)
        init_calls += 1
        return _SlowReader()

    reader = EasyOCRReader(
        settings=_sample_ocr_settings(),
        device="cpu",
        reader_factory=_slow_factory,
    )
    img = np.zeros((40, 100, 3), dtype=np.uint8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: reader.read_text(img), range(4)))

    assert init_calls == 1
    assert all(res.raw_text == "DL12AB1234" for res in results)


def test_easyocr_reader_handles_empty_and_error_cases() -> None:
    """Returns empty OCRReading on blank/unreadable images or engine errors."""

    class _EmptyReader:
        def readtext(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return []

    reader = EasyOCRReader(
        settings=_sample_ocr_settings(),
        device="cpu",
        reader_factory=lambda langs, gpu=False: _EmptyReader(),
    )
    empty_res = reader.read_text(np.zeros((50, 100, 3), dtype=np.uint8))
    assert empty_res.is_empty is True
    assert empty_res.confidence == 0.0

    blank_arr_res = reader.read_text(np.array([], dtype=np.uint8))
    assert blank_arr_res.is_empty is True

    class _BrokenReader:
        def readtext(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise RuntimeError("inference failure")

    broken = EasyOCRReader(
        settings=_sample_ocr_settings(),
        device="cpu",
        reader_factory=lambda langs, gpu=False: _BrokenReader(),
    )
    err_res = broken.read_text(np.zeros((50, 100, 3), dtype=np.uint8))
    assert err_res.is_empty is True


def test_normalize_and_position_aware_correction() -> None:
    """Normalizes formatting and applies justified position-aware substitutions only."""
    assert normalize_plate_text(" dl-12 ab 1234 ") == "DL12AB1234"

    # Already-valid plates remain untouched (including Odisha 'OD' and 3-digit tails)
    for valid_plate in ("DL12AB1234", "OD02AB1234", "KA03AB123", "22BH1234AB"):
        corrected, notes = apply_position_aware_correction(valid_plate)
        assert corrected == valid_plate
        assert notes == ()

    # Confused characters fixed in known slots
    c1, n1 = apply_position_aware_correction("DL1ZAB1234")
    assert c1 == "DL12AB1234"
    assert len(n1) == 1

    c2, n2 = apply_position_aware_correction("MH0IBC5678")
    assert c2 == "MH01BC5678"
    assert len(n2) == 1

    c3, _ = apply_position_aware_correction("8R01AB1234")
    assert c3 == "BR01AB1234"

    c4, _ = apply_position_aware_correction("228H1234AB")
    assert c4 == "22BH1234AB"

    # Non-plate garbage should not be fabricated into a fake state plate
    garbage, g_notes = apply_position_aware_correction("1234567890")
    assert garbage == "1234567890"
    assert g_notes == ()


def test_select_best_ocr_candidate_preserves_raw_and_prefers_valid_variant() -> None:
    """Chooses valid high-confidence candidate across variants while preserving raw OCR."""
    raw_variant = OCRReading(
        raw_text="DL 1Z AB 1234",
        confidence=0.80,
        blocks=(),
        variant_name="original_crop",
        engine_name="easyocr",
    )
    clahe_variant = OCRReading(
        raw_text="DL 12 AB 1234",
        confidence=0.88,
        blocks=(),
        variant_name="gray_clahe",
        engine_name="easyocr",
    )
    noisy_thresh_variant = OCRReading(
        raw_text="888888",
        confidence=0.95,
        blocks=(),
        variant_name="adaptive_threshold",
        engine_name="easyocr",
    )

    candidates = [
        process_ocr_reading(raw_variant),
        process_ocr_reading(clahe_variant),
        process_ocr_reading(noisy_thresh_variant),
    ]
    best = select_best_ocr_candidate(candidates)

    assert best.corrected_text == "DL12AB1234"
    assert best.raw_ocr_text == "DL 12 AB 1234"
    assert best.variant_name == "gray_clahe"
    assert best.corrections_applied == ()
