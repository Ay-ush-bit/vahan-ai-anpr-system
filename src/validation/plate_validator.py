"""Indian CMVR registration number structural validation and confidence evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from src.ocr.postprocessor import VALID_STATE_PREFIXES, normalize_plate_text
from src.utils.config_loader import ValidationSettings

_STANDARD_PATTERN = re.compile(
    r"^(?P<state>[A-Z]{2})(?P<rto>[0-9]{2})(?P<series>[A-Z]{1,3})(?P<number>[0-9]{1,4})$"
)
_BH_PATTERN = re.compile(
    r"^(?P<year>[0-9]{2})BH(?P<number>[0-9]{4})(?P<series>[A-Z]{2})$"
)
_DIPLOMATIC_PATTERN = re.compile(
    r"^(?P<country>[0-9]{1,3})(?P<mission>CD|CC|UN)(?P<number>[0-9]{1,4}[A-Z]?)$"
)
_DEFENCE_PATTERN = re.compile(
    r"^(?P<year>[0-9]{2})(?P<vclass>[A-Z])(?P<number>[0-9]{5,6}[A-Z]?)$"
)


class ValidationStatus(str, Enum):
    """Explicit structural validation status for an extracted plate string."""

    VALID_STANDARD = "valid_standard"
    VALID_BH_SERIES = "valid_bh_series"
    VALID_DIPLOMATIC = "valid_diplomatic"
    CANDIDATE_DEFENCE = "candidate_defence"
    PARTIAL_OR_UNCERTAIN = "partial_or_uncertain"
    INVALID_FORMAT = "invalid_format"
    EMPTY_OCR = "empty_ocr"

    @property
    def is_valid(self) -> bool:
        return self in {
            ValidationStatus.VALID_STANDARD,
            ValidationStatus.VALID_BH_SERIES,
            ValidationStatus.VALID_DIPLOMATIC,
        }


class ReviewStatus(str, Enum):
    """Human verification workflow state (never silently overwrites raw OCR)."""

    PENDING_REVIEW = "Pending Review"
    VERIFIED = "Verified"
    REJECTED = "Rejected"
    NEEDS_CORRECTION = "Needs Correction"


@dataclass(frozen=True)
class PlateValidationResult:
    """Structured outcome of Indian registration number format validation."""

    normalized_text: str
    is_valid_format: bool
    validation_status: ValidationStatus
    plate_category: str
    state_or_ut_code: str | None = None
    rto_code: str | None = None
    series_code: str | None = None
    registration_number_part: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class ConfidenceEvaluation:
    """Separate detection, OCR, and format indicators plus a labeled heuristic score."""

    detection_confidence: float
    ocr_confidence: float
    validation_status: ValidationStatus
    heuristic_quality_score: float
    heuristic_formula_note: str
    is_low_confidence: bool
    recommended_review_status: ReviewStatus


class PlateValidator:
    """Structural validator for Indian vehicle registration formats.

    Performs syntax and MoRTH structural checks only. Does not perform any
    external Vahan/RTO owner lookups or personal data queries.
    """

    def __init__(self, settings: ValidationSettings | None = None) -> None:
        self._settings = settings or ValidationSettings(
            strict_state_code_check=True,
            enable_bh_series=True,
            enable_diplomatic=True,
            enable_defence_candidate=True,
            low_confidence_review_threshold=0.60,
        )

    def validate(self, text: str) -> PlateValidationResult:
        """Normalize and structurally validate an Indian vehicle registration string."""
        normalized = normalize_plate_text(text)
        if not normalized:
            return PlateValidationResult(
                normalized_text="",
                is_valid_format=False,
                validation_status=ValidationStatus.EMPTY_OCR,
                plate_category="empty",
                notes="No alphanumeric characters extracted from plate crop.",
            )

        # 1. Bharat (BH) Series: YY BH #### XX
        if self._settings.enable_bh_series:
            bh_match = _BH_PATTERN.fullmatch(normalized)
            if bh_match:
                return PlateValidationResult(
                    normalized_text=normalized,
                    is_valid_format=True,
                    validation_status=ValidationStatus.VALID_BH_SERIES,
                    plate_category="bh_series",
                    state_or_ut_code="BH",
                    rto_code=bh_match.group("year"),
                    series_code=bh_match.group("series"),
                    registration_number_part=bh_match.group("number"),
                    notes="Valid Bharat (BH) interstate series format.",
                )

        # 2. Standard Civilian / Commercial / EV Format: SS RR L[LL] N[NNN]
        std_match = _STANDARD_PATTERN.fullmatch(normalized)
        if std_match:
            state = std_match.group("state")
            rto = std_match.group("rto")
            series = std_match.group("series")
            number = std_match.group("number")

            if rto == "00":
                return PlateValidationResult(
                    normalized_text=normalized,
                    is_valid_format=False,
                    validation_status=ValidationStatus.PARTIAL_OR_UNCERTAIN,
                    plate_category="standard_civilian",
                    state_or_ut_code=state,
                    rto_code=rto,
                    series_code=series,
                    registration_number_part=number,
                    notes="RTO district code '00' is non-standard; verify OCR.",
                )

            if self._settings.strict_state_code_check and state not in VALID_STATE_PREFIXES:
                return PlateValidationResult(
                    normalized_text=normalized,
                    is_valid_format=False,
                    validation_status=ValidationStatus.PARTIAL_OR_UNCERTAIN,
                    plate_category="standard_civilian",
                    state_or_ut_code=state,
                    rto_code=rto,
                    series_code=series,
                    registration_number_part=number,
                    notes=f"Unrecognized Indian State/UT prefix '{state}'.",
                )

            return PlateValidationResult(
                normalized_text=normalized,
                is_valid_format=True,
                validation_status=ValidationStatus.VALID_STANDARD,
                plate_category="standard_civilian",
                state_or_ut_code=state,
                rto_code=rto,
                series_code=series,
                registration_number_part=number,
                notes="Valid Indian State/UT registration format.",
            )

        # 3. Diplomatic / Consular / UN Format
        if self._settings.enable_diplomatic:
            dip_match = _DIPLOMATIC_PATTERN.fullmatch(normalized)
            if dip_match:
                return PlateValidationResult(
                    normalized_text=normalized,
                    is_valid_format=True,
                    validation_status=ValidationStatus.VALID_DIPLOMATIC,
                    plate_category="diplomatic",
                    state_or_ut_code=dip_match.group("mission"),
                    rto_code=dip_match.group("country"),
                    registration_number_part=dip_match.group("number"),
                    notes="Valid diplomatic/consular/UN mission plate format.",
                )

        # 4. Defence / Military Candidate (broad arrow often missed by Latin OCR)
        if self._settings.enable_defence_candidate:
            def_match = _DEFENCE_PATTERN.fullmatch(normalized)
            if def_match:
                return PlateValidationResult(
                    normalized_text=normalized,
                    is_valid_format=False,
                    validation_status=ValidationStatus.CANDIDATE_DEFENCE,
                    plate_category="defence",
                    rto_code=def_match.group("year"),
                    series_code=def_match.group("vclass"),
                    registration_number_part=def_match.group("number"),
                    notes="Matches Armed Forces numeric layout (broad arrow not verified).",
                )

        # 5. Partial / Uncertain vs. Invalid
        has_alpha = any(ch.isalpha() for ch in normalized)
        has_digit = any(ch.isdigit() for ch in normalized)
        if len(normalized) >= 5 and has_alpha and has_digit:
            return PlateValidationResult(
                normalized_text=normalized,
                is_valid_format=False,
                validation_status=ValidationStatus.PARTIAL_OR_UNCERTAIN,
                plate_category="unknown",
                notes="Contains alphanumeric characters but does not fully match standard Indian formats.",
            )

        return PlateValidationResult(
            normalized_text=normalized,
            is_valid_format=False,
            validation_status=ValidationStatus.INVALID_FORMAT,
            plate_category="unknown",
            notes="Extracted text does not conform to Indian registration plate structures.",
        )

    def evaluate_confidence(
        self,
        detection_confidence: float,
        ocr_confidence: float,
        validation: PlateValidationResult,
        min_det_confidence: float = 0.35,
        min_ocr_confidence: float = 0.45,
    ) -> ConfidenceEvaluation:
        """Evaluate detection confidence, OCR confidence, and format status separately.

        `heuristic_quality_score` is an unweighted/heuristic ranking indicator and
        must NOT be interpreted as calibrated statistical accuracy.
        """
        det_c = max(0.0, min(1.0, float(detection_confidence)))
        ocr_c = max(0.0, min(1.0, float(ocr_confidence)))

        if validation.validation_status.is_valid:
            format_bonus = 1.0
        elif validation.validation_status in {
            ValidationStatus.CANDIDATE_DEFENCE,
            ValidationStatus.PARTIAL_OR_UNCERTAIN,
        }:
            format_bonus = 0.4
        else:
            format_bonus = 0.0

        heuristic_score = round(0.40 * det_c + 0.40 * ocr_c + 0.20 * format_bonus, 4)

        is_low = (
            det_c < min_det_confidence
            or ocr_c < min_ocr_confidence
            or not validation.validation_status.is_valid
            or heuristic_score < self._settings.low_confidence_review_threshold
        )

        if validation.validation_status in {
            ValidationStatus.EMPTY_OCR,
            ValidationStatus.INVALID_FORMAT,
        } or ocr_c < min_ocr_confidence:
            recommended = ReviewStatus.NEEDS_CORRECTION
        elif is_low:
            recommended = ReviewStatus.NEEDS_CORRECTION
        else:
            recommended = ReviewStatus.PENDING_REVIEW

        return ConfidenceEvaluation(
            detection_confidence=round(det_c, 4),
            ocr_confidence=round(ocr_c, 4),
            validation_status=validation.validation_status,
            heuristic_quality_score=heuristic_score,
            heuristic_formula_note=(
                "Heuristic indicator only (0.40*det + 0.40*ocr + 0.20*format); "
                "not a calibrated probability."
            ),
            is_low_confidence=is_low,
            recommended_review_status=recommended,
        )
