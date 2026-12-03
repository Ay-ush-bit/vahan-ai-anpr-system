"""OCR reader abstractions, EasyOCR implementation, and position-aware postprocessing."""

from src.ocr.postprocessor import (
    OCRCandidateResult,
    apply_position_aware_correction,
    normalize_plate_text,
    process_ocr_reading,
    select_best_ocr_candidate,
)
from src.ocr.reader import (
    BaseOCRReader,
    EasyOCRReader,
    OCRBlock,
    OCRReading,
)

__all__ = [
    "BaseOCRReader",
    "EasyOCRReader",
    "OCRBlock",
    "OCRCandidateResult",
    "OCRReading",
    "apply_position_aware_correction",
    "normalize_plate_text",
    "process_ocr_reading",
    "select_best_ocr_candidate",
]
