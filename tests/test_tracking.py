"""Unit tests for transient IoU fallback tracking and multi-frame OCR consensus."""

from __future__ import annotations

import numpy as np

from src.detection import PlateDetection
from src.tracking import (
    IoUFallbackTracker,
    TrackConsensusAggregator,
    TrackObservation,
    compute_iou_xyxy,
)
from src.validation import PlateValidator, ValidationStatus


def test_compute_iou_and_iou_fallback_tracker() -> None:
    """Maintains transient track ID across shifted boxes and expires stale tracks."""
    assert compute_iou_xyxy((0, 0, 100, 50), (0, 0, 100, 50)) == 1.0
    assert compute_iou_xyxy((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0

    tracker = IoUFallbackTracker(iou_threshold=0.25, max_missed_updates=2)

    f0 = tracker.update(
        [PlateDetection(bbox_xyxy=(100, 100, 220, 150), confidence=0.9, class_id=0, class_name="plate")]
    )
    assert f0[0].track_id == 1

    # Shifted slightly -> keeps transient track ID 1
    f1 = tracker.update(
        [PlateDetection(bbox_xyxy=(110, 102, 230, 152), confidence=0.92, class_id=0, class_name="plate")]
    )
    assert f1[0].track_id == 1

    # Brief occlusion gap (2 missed updates <= max_missed_updates=2)
    tracker.update([])
    tracker.update([])
    f4 = tracker.update(
        [PlateDetection(bbox_xyxy=(115, 102, 235, 152), confidence=0.88, class_id=0, class_name="plate")]
    )
    assert f4[0].track_id == 1

    # Long gap (> 2 missed updates) expires track and allocates new ID
    tracker.update([])
    tracker.update([])
    tracker.update([])
    f8 = tracker.update(
        [PlateDetection(bbox_xyxy=(115, 102, 235, 152), confidence=0.88, class_id=0, class_name="plate")]
    )
    assert f8[0].track_id == 2


def test_track_consensus_aggregator_votes_for_most_reliable_reading() -> None:
    """Weighted voting picks consistent valid plate over noisy single-frame misread."""
    agg = TrackConsensusAggregator()
    crop = np.zeros((40, 120, 3), dtype=np.uint8)

    agg.add_observation(
        1,
        TrackObservation(
            frame_index=0,
            timestamp_sec=0.0,
            bbox_xyxy=(10, 10, 130, 50),
            detection_confidence=0.85,
            raw_ocr_text="DL 1Z AB 1234",
            normalized_text="DL1ZAB1234",
            ocr_confidence=0.65,
            validation_status=ValidationStatus.PARTIAL_OR_UNCERTAIN,
            is_valid_format=False,
            heuristic_quality_score=0.68,
            ocr_variant_used="original_crop",
            corrections_applied=(),
            crop_image=crop,
        ),
    )
    agg.add_observation(
        1,
        TrackObservation(
            frame_index=3,
            timestamp_sec=0.12,
            bbox_xyxy=(12, 10, 132, 50),
            detection_confidence=0.93,
            raw_ocr_text="DL 12 AB 1234",
            normalized_text="DL12AB1234",
            ocr_confidence=0.91,
            validation_status=ValidationStatus.VALID_STANDARD,
            is_valid_format=True,
            heuristic_quality_score=0.94,
            ocr_variant_used="gray_clahe",
            corrections_applied=(),
            crop_image=crop,
        ),
    )
    agg.add_observation(
        1,
        TrackObservation(
            frame_index=6,
            timestamp_sec=0.24,
            bbox_xyxy=(14, 10, 134, 50),
            detection_confidence=0.95,
            raw_ocr_text="DL12AB1234",
            normalized_text="DL12AB1234",
            ocr_confidence=0.94,
            validation_status=ValidationStatus.VALID_STANDARD,
            is_valid_format=True,
            heuristic_quality_score=0.96,
            ocr_variant_used="original_crop",
            corrections_applied=(),
            crop_image=crop,
        ),
    )

    assert agg.get_best_label_so_far(1) == "DL12AB1234"

    finalized = agg.finalize_all(PlateValidator())
    assert len(finalized) == 1
    res = finalized[0]
    assert res.registration_number == "DL12AB1234"
    assert res.observation_count == 3
    assert res.first_seen_sec == 0.0
    assert res.last_seen_sec == 0.24
    assert res.ocr_confidence == 0.94
    assert res.validation_status == ValidationStatus.VALID_STANDARD.value


def test_track_consensus_handles_empty_ocr_track() -> None:
    """Tracks with only empty OCR frames resolve cleanly as EMPTY_OCR."""
    agg = TrackConsensusAggregator()
    agg.add_observation(
        5,
        TrackObservation(
            frame_index=0,
            timestamp_sec=0.0,
            bbox_xyxy=(0, 0, 50, 20),
            detection_confidence=0.80,
            raw_ocr_text="",
            normalized_text="",
            ocr_confidence=0.0,
            validation_status=ValidationStatus.EMPTY_OCR,
            is_valid_format=False,
            heuristic_quality_score=0.32,
            ocr_variant_used="original_crop",
            corrections_applied=(),
            crop_image=None,
        ),
    )
    res = agg.finalize_all(PlateValidator())
    assert len(res) == 1
    assert res[0].registration_number == ""
    assert res[0].validation_status == ValidationStatus.EMPTY_OCR.value
    assert res[0].is_low_confidence is True
