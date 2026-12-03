"""Transient per-video plate tracking fallback and multi-frame OCR consensus.

Track IDs generated here are strictly temporary session identifiers for
aggregating observations across video frames and are never stored as permanent
vehicle identities.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.detection.detector import PlateDetection
from src.validation.plate_validator import PlateValidator, ReviewStatus, ValidationStatus


def compute_iou_xyxy(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return float(inter_area) / float(union)


@dataclass
class _TrackState:
    track_id: int
    bbox_xyxy: tuple[int, int, int, int]
    missed_updates: int = 0


class IoUFallbackTracker:
    """Pure-NumPy IoU-based SORT-style fallback tracker for transient track assignment."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missed_updates: int = 5,
    ) -> None:
        self._iou_threshold = iou_threshold
        self._max_missed_updates = max_missed_updates
        self._next_id = 1
        self._active_tracks: list[_TrackState] = []

    def update(self, detections: Sequence[PlateDetection]) -> list[PlateDetection]:
        """Assign transient track IDs to frame detections lacking upstream tracker IDs."""
        if not detections:
            self._advance_missed([])
            return []

        if not self._active_tracks:
            assigned: list[PlateDetection] = []
            for det in detections:
                tid = det.track_id if det.track_id is not None else self._allocate_id()
                self._active_tracks.append(_TrackState(track_id=tid, bbox_xyxy=det.bbox_xyxy))
                assigned.append(
                    PlateDetection(
                        bbox_xyxy=det.bbox_xyxy,
                        confidence=det.confidence,
                        class_id=det.class_id,
                        class_name=det.class_name,
                        track_id=tid,
                    )
                )
            return assigned

        # Compute greedy maximum-IoU assignment pairs
        pair_scores: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._active_tracks):
            for d_idx, det in enumerate(detections):
                if det.track_id is not None and det.track_id == track.track_id:
                    pair_scores.append((2.0, t_idx, d_idx))
                else:
                    iou = compute_iou_xyxy(track.bbox_xyxy, det.bbox_xyxy)
                    if iou >= self._iou_threshold:
                        pair_scores.append((iou, t_idx, d_idx))

        pair_scores.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        det_to_tid: dict[int, int] = {}

        for _, t_idx, d_idx in pair_scores:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            track = self._active_tracks[t_idx]
            det = detections[d_idx]
            track.bbox_xyxy = det.bbox_xyxy
            track.missed_updates = 0
            det_to_tid[d_idx] = track.track_id

        self._advance_missed(matched_tracks)

        output: list[PlateDetection] = []
        for d_idx, det in enumerate(detections):
            tid = det_to_tid.get(d_idx)
            if tid is None:
                tid = det.track_id if det.track_id is not None else self._allocate_id()
                self._active_tracks.append(_TrackState(track_id=tid, bbox_xyxy=det.bbox_xyxy))
            output.append(
                PlateDetection(
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    track_id=tid,
                )
            )
        return output

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _advance_missed(self, matched_track_indices: set[int] | list[int]) -> None:
        matched_set = set(matched_track_indices)
        surviving: list[_TrackState] = []
        for idx, track in enumerate(self._active_tracks):
            if idx in matched_set:
                surviving.append(track)
            else:
                track.missed_updates += 1
                if track.missed_updates <= self._max_missed_updates:
                    surviving.append(track)
        self._active_tracks = surviving


@dataclass(frozen=True)
class TrackObservation:
    """Single sampled-frame observation associated with a transient track ID."""

    frame_index: int
    timestamp_sec: float
    bbox_xyxy: tuple[int, int, int, int]
    detection_confidence: float
    raw_ocr_text: str
    normalized_text: str
    ocr_confidence: float
    validation_status: ValidationStatus
    is_valid_format: bool
    heuristic_quality_score: float
    ocr_variant_used: str
    corrections_applied: tuple[str, ...]
    crop_image: np.ndarray | None = None


@dataclass(frozen=True)
class TrackConsensusResult:
    """Winning aggregated plate prediction across all frames of one track."""

    track_id: int
    registration_number: str
    raw_ocr_text: str
    detection_confidence: float
    ocr_confidence: float
    heuristic_quality_score: float
    heuristic_formula_note: str
    validation_status: str
    validation_notes: str
    review_status: str
    is_low_confidence: bool
    ocr_variant_used: str
    corrections_applied: tuple[str, ...]
    first_seen_sec: float
    last_seen_sec: float
    observation_count: int
    best_frame_index: int
    best_crop_image: np.ndarray | None = None


class TrackConsensusAggregator:
    """Aggregates multi-frame OCR readings per transient track into reliable consensus."""

    def __init__(self) -> None:
        self._tracks: dict[int, list[TrackObservation]] = defaultdict(list)

    def add_observation(self, track_id: int, observation: TrackObservation) -> None:
        """Record one sampled-frame observation for `track_id`."""
        self._tracks[track_id].append(observation)

    def get_best_label_so_far(self, track_id: int) -> str | None:
        """Return current leading plate string for rendering live video overlays."""
        obs_list = self._tracks.get(track_id)
        if not obs_list:
            return None
        scores: dict[str, float] = defaultdict(float)
        for obs in obs_list:
            if obs.normalized_text:
                weight = obs.ocr_confidence * max(0.1, obs.detection_confidence)
                if obs.is_valid_format:
                    weight *= 1.5
                scores[obs.normalized_text] += weight
        if not scores:
            return None
        return max(scores.items(), key=lambda item: item[1])[0]

    def finalize_track(
        self,
        track_id: int,
        validator: PlateValidator,
        min_det_confidence: float = 0.35,
        min_ocr_confidence: float = 0.45,
    ) -> TrackConsensusResult | None:
        """Select the winning consensus registration number for one track ID."""
        obs_list = self._tracks.get(track_id)
        if not obs_list:
            return None

        first_seen = min(obs.timestamp_sec for obs in obs_list)
        last_seen = max(obs.timestamp_sec for obs in obs_list)

        non_empty = [obs for obs in obs_list if obs.normalized_text]
        if not non_empty:
            best_obs = max(obs_list, key=lambda obs: obs.detection_confidence)
            validation = validator.validate("")
            conf_eval = validator.evaluate_confidence(
                detection_confidence=best_obs.detection_confidence,
                ocr_confidence=0.0,
                validation=validation,
                min_det_confidence=min_det_confidence,
                min_ocr_confidence=min_ocr_confidence,
            )
            return TrackConsensusResult(
                track_id=track_id,
                registration_number="",
                raw_ocr_text=best_obs.raw_ocr_text,
                detection_confidence=conf_eval.detection_confidence,
                ocr_confidence=0.0,
                heuristic_quality_score=conf_eval.heuristic_quality_score,
                heuristic_formula_note=conf_eval.heuristic_formula_note,
                validation_status=validation.validation_status.value,
                validation_notes=validation.notes,
                review_status=ReviewStatus.NEEDS_CORRECTION.value,
                is_low_confidence=True,
                ocr_variant_used=best_obs.ocr_variant_used,
                corrections_applied=(),
                first_seen_sec=round(first_seen, 2),
                last_seen_sec=round(last_seen, 2),
                observation_count=len(obs_list),
                best_frame_index=best_obs.frame_index,
                best_crop_image=best_obs.crop_image,
            )

        # Weighted consensus vote across sampled frames
        vote_totals: dict[str, float] = defaultdict(float)
        grouped: dict[str, list[TrackObservation]] = defaultdict(list)
        for obs in non_empty:
            weight = max(0.05, obs.ocr_confidence) * max(0.05, obs.detection_confidence)
            if obs.is_valid_format:
                weight *= 1.5
            vote_totals[obs.normalized_text] += weight
            grouped[obs.normalized_text].append(obs)

        winning_plate = max(vote_totals.items(), key=lambda item: item[1])[0]
        winning_group = grouped[winning_plate]
        best_obs = max(
            winning_group,
            key=lambda obs: (obs.ocr_confidence, obs.detection_confidence),
        )

        validation = validator.validate(winning_plate)
        conf_eval = validator.evaluate_confidence(
            detection_confidence=best_obs.detection_confidence,
            ocr_confidence=best_obs.ocr_confidence,
            validation=validation,
            min_det_confidence=min_det_confidence,
            min_ocr_confidence=min_ocr_confidence,
        )

        return TrackConsensusResult(
            track_id=track_id,
            registration_number=validation.normalized_text,
            raw_ocr_text=best_obs.raw_ocr_text,
            detection_confidence=conf_eval.detection_confidence,
            ocr_confidence=conf_eval.ocr_confidence,
            heuristic_quality_score=conf_eval.heuristic_quality_score,
            heuristic_formula_note=conf_eval.heuristic_formula_note,
            validation_status=validation.validation_status.value,
            validation_notes=validation.notes,
            review_status=conf_eval.recommended_review_status.value,
            is_low_confidence=conf_eval.is_low_confidence,
            ocr_variant_used=best_obs.ocr_variant_used,
            corrections_applied=best_obs.corrections_applied,
            first_seen_sec=round(first_seen, 2),
            last_seen_sec=round(last_seen, 2),
            observation_count=len(obs_list),
            best_frame_index=best_obs.frame_index,
            best_crop_image=best_obs.crop_image,
        )

    def finalize_all(
        self,
        validator: PlateValidator,
        min_det_confidence: float = 0.35,
        min_ocr_confidence: float = 0.45,
    ) -> list[TrackConsensusResult]:
        """Finalize consensus predictions for all observed tracks ordered by appearance."""
        results: list[TrackConsensusResult] = []
        for track_id in sorted(self._tracks.keys()):
            item = self.finalize_track(
                track_id=track_id,
                validator=validator,
                min_det_confidence=min_det_confidence,
                min_ocr_confidence=min_ocr_confidence,
            )
            if item is not None:
                results.append(item)
        results.sort(key=lambda r: (r.first_seen_sec, r.track_id))
        return results
