"""Unit tests for Indian registration format validation and confidence scoring."""

from __future__ import annotations

import pytest

from src.utils.config_loader import ValidationSettings
from src.validation import PlateValidator, ReviewStatus, ValidationStatus


@pytest.mark.parametrize(
    ("plate", "expected_status", "expected_state"),
    [
        ("DL 12 AB 1234", ValidationStatus.VALID_STANDARD, "DL"),
        ("MH01BC5678", ValidationStatus.VALID_STANDARD, "MH"),
        ("UP16AB1234", ValidationStatus.VALID_STANDARD, "UP"),
        ("KA03CD5678", ValidationStatus.VALID_STANDARD, "KA"),
        ("KA03C1234", ValidationStatus.VALID_STANDARD, "KA"),
        ("UP16ABC1234", ValidationStatus.VALID_STANDARD, "UP"),
        ("TG09AB4321", ValidationStatus.VALID_STANDARD, "TG"),
        ("22BH1234AB", ValidationStatus.VALID_BH_SERIES, "BH"),
        ("77CD12", ValidationStatus.VALID_DIPLOMATIC, "CD"),
        ("11CC45A", ValidationStatus.VALID_DIPLOMATIC, "CC"),
        ("1UN101", ValidationStatus.VALID_DIPLOMATIC, "UN"),
    ],
)
def test_validator_accepts_valid_indian_formats(
    plate: str,
    expected_status: ValidationStatus,
    expected_state: str,
) -> None:
    """Validates standard State/UT, BH series, and diplomatic registration formats."""
    validator = PlateValidator()
    result = validator.validate(plate)

    assert result.is_valid_format is True
    assert result.validation_status == expected_status
    assert result.state_or_ut_code == expected_state


def test_validator_handles_special_uncertain_invalid_and_empty() -> None:
    """Handles defence candidates, unknown state prefixes, RTO 00, empty, and invalid OCR."""
    strict_validator = PlateValidator()

    defence = strict_validator.validate("08D123456A")
    assert defence.validation_status == ValidationStatus.CANDIDATE_DEFENCE
    assert defence.is_valid_format is False

    bad_state = strict_validator.validate("XX12AB1234")
    assert bad_state.validation_status == ValidationStatus.PARTIAL_OR_UNCERTAIN
    assert bad_state.is_valid_format is False

    rto_zero = strict_validator.validate("MH00AB1234")
    assert rto_zero.validation_status == ValidationStatus.PARTIAL_OR_UNCERTAIN

    empty_res = strict_validator.validate("   ")
    assert empty_res.validation_status == ValidationStatus.EMPTY_OCR

    invalid_res = strict_validator.validate("AB")
    assert invalid_res.validation_status == ValidationStatus.INVALID_FORMAT

    relaxed_validator = PlateValidator(
        ValidationSettings(
            strict_state_code_check=False,
            enable_bh_series=True,
            enable_diplomatic=True,
            enable_defence_candidate=True,
            low_confidence_review_threshold=0.60,
        )
    )
    assert relaxed_validator.validate("XX12AB1234").validation_status == ValidationStatus.VALID_STANDARD


def test_confidence_evaluation_keeps_scores_separate_and_flags_low_confidence() -> None:
    """Detection, OCR, and format status stay separate; low confidence flags review."""
    validator = PlateValidator()

    good_val = validator.validate("DL12AB1234")
    high_eval = validator.evaluate_confidence(
        detection_confidence=0.95,
        ocr_confidence=0.91,
        validation=good_val,
    )
    assert high_eval.detection_confidence == 0.95
    assert high_eval.ocr_confidence == 0.91
    assert high_eval.validation_status == ValidationStatus.VALID_STANDARD
    assert high_eval.is_low_confidence is False
    assert high_eval.recommended_review_status == ReviewStatus.PENDING_REVIEW
    assert "heuristic" in high_eval.heuristic_formula_note.lower()

    # Low OCR confidence triggers Needs Correction even if detection confidence is high
    low_ocr_eval = validator.evaluate_confidence(
        detection_confidence=0.96,
        ocr_confidence=0.35,
        validation=good_val,
    )
    assert low_ocr_eval.is_low_confidence is True
    assert low_ocr_eval.recommended_review_status == ReviewStatus.NEEDS_CORRECTION

    # Invalid format triggers Needs Correction
    bad_val = validator.validate("???")
    bad_eval = validator.evaluate_confidence(
        detection_confidence=0.92,
        ocr_confidence=0.88,
        validation=bad_val,
    )
    assert bad_eval.is_low_confidence is True
    assert bad_eval.recommended_review_status == ReviewStatus.NEEDS_CORRECTION
