"""OCR text normalization, position-aware disambiguation, and candidate selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from src.ocr.reader import OCRReading

_NON_ALNUM_PATTERN = re.compile(r"[^A-Z0-9]+")

# Official Indian State & Union Territory registration prefixes (including legacy codes)
VALID_STATE_PREFIXES: frozenset[str] = frozenset(
    {
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TN", "TR", "TS", "TG", "UK", "UP", "WB",
    }
)

_DIGIT_TO_LETTER: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

_LETTER_TO_DIGIT: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}


@dataclass(frozen=True)
class OCRCandidateResult:
    """Processed OCR output preserving raw text alongside normalized/corrected text."""

    raw_ocr_text: str
    normalized_text: str
    corrected_text: str
    ocr_confidence: float
    variant_name: str
    corrections_applied: tuple[str, ...]
    is_empty: bool


def normalize_plate_text(raw_text: str) -> str:
    """Uppercase and remove whitespace, hyphens, and punctuation."""
    if not raw_text:
        return ""
    return _NON_ALNUM_PATTERN.sub("", raw_text.upper())


def _coerce_segment(
    chars: str,
    offset: int,
    mapping: dict[str, str],
    allowed_check: Callable[[str], bool],
) -> tuple[str, list[str]] | None:
    """Coerce characters in a known structural slot using `mapping`."""
    out: list[str] = []
    notes: list[str] = []
    for idx, ch in enumerate(chars):
        if allowed_check(ch):
            out.append(ch)
            continue
        mapped = mapping.get(ch)
        if mapped is None or not allowed_check(mapped):
            return None
        out.append(mapped)
        notes.append(f"pos{offset + idx}:{ch}->{mapped}")
    return "".join(out), notes


def _matches_clean_indian_plate(text: str) -> bool:
    """Fast check for an already-clean standard, BH, or diplomatic Indian plate."""
    if len(text) == 10 and text[:2].isdigit() and text[2:4] == "BH" and text[4:8].isdigit() and text[8:].isalpha():
        return True
    if 7 <= len(text) <= 11 and text[:2] in VALID_STATE_PREFIXES and text[2:4].isdigit():
        rest = text[4:]
        # Standard plates end with 1..4 digits preceded by 1..3 letters
        match = re.fullmatch(r"[A-Z]{1,3}[0-9]{1,4}", rest)
        if match:
            return True
    return False


def apply_position_aware_correction(
    normalized_text: str,
    max_corrections: int = 3,
) -> tuple[str, tuple[str, ...]]:
    """Apply template-constrained OCR error disambiguation for Indian plates.

    Never applies blind global replacements across the entire string and leaves
    already-valid plates untouched.
    """
    if not normalized_text or _matches_clean_indian_plate(normalized_text):
        return normalized_text, ()

    candidates: list[tuple[int, str, tuple[str, ...]]] = []

    # 1. Try Bharat Series template: YY BH #### XX (length 10)
    if len(normalized_text) == 10:
        yy = _coerce_segment(normalized_text[0:2], 0, _LETTER_TO_DIGIT, str.isdigit)
        bh = _coerce_segment(normalized_text[2:4], 2, _DIGIT_TO_LETTER, str.isalpha)
        nums = _coerce_segment(normalized_text[4:8], 4, _LETTER_TO_DIGIT, str.isdigit)
        tail = _coerce_segment(normalized_text[8:10], 8, _DIGIT_TO_LETTER, str.isalpha)
        if yy and bh and nums and tail and bh[0] == "BH":
            notes = tuple(yy[1] + bh[1] + nums[1] + tail[1])
            if 0 < len(notes) <= max_corrections:
                candidates.append((len(notes), yy[0] + bh[0] + nums[0] + tail[0], notes))

    # 2. Try Standard State/UT template: SS RR [S|SS|SSS] N{1..4}
    if 7 <= len(normalized_text) <= 11:
        state_res = _coerce_segment(normalized_text[0:2], 0, _DIGIT_TO_LETTER, str.isalpha)
        rto_res = _coerce_segment(normalized_text[2:4], 2, _LETTER_TO_DIGIT, str.isdigit)
        if state_res and rto_res and state_res[0] in VALID_STATE_PREFIXES:
            rest = normalized_text[4:]
            for series_len in (2, 1, 3):
                num_len = len(rest) - series_len
                if not (1 <= num_len <= 4):
                    continue
                series_res = _coerce_segment(
                    rest[:series_len], 4, _DIGIT_TO_LETTER, str.isalpha
                )
                num_res = _coerce_segment(
                    rest[series_len:], 4 + series_len, _LETTER_TO_DIGIT, str.isdigit
                )
                if series_res and num_res:
                    notes = tuple(state_res[1] + rto_res[1] + series_res[1] + num_res[1])
                    if 0 < len(notes) <= max_corrections:
                        corrected = state_res[0] + rto_res[0] + series_res[0] + num_res[0]
                        # Prefer standard 4-digit registration tails when edit count ties
                        tie_penalty = 0 if num_len == 4 else 1
                        candidates.append((len(notes) * 10 + tie_penalty, corrected, notes))

    if not candidates:
        return normalized_text, ()

    candidates.sort(key=lambda item: item[0])
    _, best_text, best_notes = candidates[0]
    return best_text, best_notes


def process_ocr_reading(
    reading: OCRReading,
    enable_position_aware_correction: bool = True,
) -> OCRCandidateResult:
    """Normalize and optionally apply position-aware correction to an OCRReading."""
    normalized = normalize_plate_text(reading.raw_text)
    if not normalized:
        return OCRCandidateResult(
            raw_ocr_text=reading.raw_text,
            normalized_text="",
            corrected_text="",
            ocr_confidence=0.0,
            variant_name=reading.variant_name,
            corrections_applied=(),
            is_empty=True,
        )

    if enable_position_aware_correction:
        corrected, notes = apply_position_aware_correction(normalized)
    else:
        corrected, notes = normalized, ()

    return OCRCandidateResult(
        raw_ocr_text=reading.raw_text,
        normalized_text=normalized,
        corrected_text=corrected,
        ocr_confidence=reading.confidence,
        variant_name=reading.variant_name,
        corrections_applied=notes,
        is_empty=False,
    )


def select_best_ocr_candidate(
    candidates: Sequence[OCRCandidateResult],
    validator_fn: Callable[[str], bool] | None = None,
) -> OCRCandidateResult:
    """Select the highest-quality OCR reading across preprocessing variants.

    Prioritizes non-empty readings that satisfy Indian structural validation,
    preferring minimal character corrections and higher OCR confidence.
    """
    non_empty = [c for c in candidates if not c.is_empty]
    if not non_empty:
        return OCRCandidateResult(
            raw_ocr_text="",
            normalized_text="",
            corrected_text="",
            ocr_confidence=0.0,
            variant_name=candidates[0].variant_name if candidates else "original_crop",
            corrections_applied=(),
            is_empty=True,
        )

    check_fn = validator_fn or _matches_clean_indian_plate

    def _score(candidate: OCRCandidateResult) -> tuple[int, int, float, int]:
        is_valid = 1 if check_fn(candidate.corrected_text) else 0
        # Slight preference for untouched normalized match over corrected match when valid
        zero_edits = 1 if not candidate.corrections_applied else 0
        raw_priority = 1 if candidate.variant_name == "original_crop" else 0
        return (is_valid, zero_edits, candidate.ocr_confidence, raw_priority)

    return max(non_empty, key=_score)
