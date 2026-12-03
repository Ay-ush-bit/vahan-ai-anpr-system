"""Transient video tracking fallback and multi-frame OCR consensus aggregation."""

from src.tracking.vehicle_tracker import (
    IoUFallbackTracker,
    TrackConsensusAggregator,
    TrackConsensusResult,
    TrackObservation,
    compute_iou_xyxy,
)

__all__ = [
    "IoUFallbackTracker",
    "TrackConsensusAggregator",
    "TrackConsensusResult",
    "TrackObservation",
    "compute_iou_xyxy",
]
