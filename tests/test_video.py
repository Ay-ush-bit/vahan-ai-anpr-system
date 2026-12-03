"""Unit and integration tests for OpenCV video processing and RecognitionService video flow."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.database import DatabaseManager, DetectionRepository
from src.detection import ModelLoadResult, ModelStatus, PlateDetection, PlateDetector
from src.ocr import BaseOCRReader, OCRBlock, OCRReading
from src.processing import (
    VideoProcessingError,
    inspect_video_metadata,
    process_video_file,
)
from src.services import RecognitionService
from src.utils import FileValidationError, ensure_runtime_directories, load_app_config
from src.validation import PlateValidator


def _create_synthetic_mp4(path: Path, num_frames: int = 12, fps: float = 24.0) -> bytes:
    """Write a synthetic moving-plate MP4 video using OpenCV mp4v codec."""
    width, height = 320, 180
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test MP4 video"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 50, dtype=np.uint8)
            x1 = 60 + i * 3
            cv2.rectangle(frame, (x1, 70), (x1 + 140, 115), (240, 240, 240), -1)
            cv2.putText(
                frame,
                "MH01BC5678",
                (x1 + 6, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path.read_bytes()


def test_inspect_and_process_video_sampling_stride(tmp_path: Path) -> None:
    """Verifies metadata inspection, frame_stride sampling, and output video creation."""
    in_vid = tmp_path / "sample.mp4"
    _create_synthetic_mp4(in_vid, num_frames=10, fps=20.0)

    meta = inspect_video_metadata(in_vid)
    assert meta.width == 320
    assert meta.height == 180
    assert meta.total_frames == 10

    sampled_indices: list[int] = []
    progress_updates: list[float] = []

    def _callback(frame_idx: int, _ts: float, _frame: np.ndarray):  # noqa: ANN202
        sampled_indices.append(frame_idx)
        return (
            [PlateDetection((60, 70, 200, 115), 0.92, 0, "license_plate", track_id=1)],
            ["#1 MH01BC5678"],
        )

    out_vid = tmp_path / "annotated.mp4"
    summary = process_video_file(
        video_path=in_vid,
        output_video_path=out_vid,
        on_sampled_frame=_callback,
        frame_stride=3,
        progress_callback=lambda r, _c, _t: progress_updates.append(r),
    )

    assert sampled_indices == [0, 3, 6, 9]
    assert summary.sampled_frames == 4
    assert summary.frames_written == 10
    assert out_vid.is_file() and out_vid.stat().st_size > 0
    assert progress_updates[-1] == 1.0


def test_inspect_video_rejects_corrupt_or_invalid(tmp_path: Path) -> None:
    """Rejects spoofed and malformed video files safely."""
    fake_mp4 = tmp_path / "spoof.mp4"
    fake_mp4.write_bytes(b"NOT_A_REAL_VIDEO_FILE")
    with pytest.raises(FileValidationError):
        inspect_video_metadata(fake_mp4)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 128)
    with pytest.raises(VideoProcessingError):
        inspect_video_metadata(corrupt_mp4)


class _FakeVideoYOLO:
    names = {0: "license_plate"}

    def __init__(self, empty: bool = False) -> None:
        self._empty = empty
        self._call = 0

    def track(self, **kwargs):  # noqa: ANN003
        if self._empty:
            boxes = SimpleNamespace(
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
                id=None,
            )
            return [SimpleNamespace(boxes=boxes, names=self.names)]
        x1 = 60.0 + self._call * 6.0
        self._call += 1
        boxes = SimpleNamespace(
            xyxy=np.array([[x1, 70.0, x1 + 140.0, 115.0]], dtype=np.float32),
            conf=np.array([0.94], dtype=np.float32),
            cls=np.array([0.0], dtype=np.float32),
            id=np.array([1.0], dtype=np.float32),
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class _FakeVideoOCR(BaseOCRReader):
    def __init__(self) -> None:
        self._calls = 0

    @property
    def engine_name(self) -> str:
        return "mock_easyocr"

    def read_text(self, image: np.ndarray, variant_name: str = "original_crop") -> OCRReading:
        self._calls += 1
        # Simulate one noisy reading on first call, clean readings afterward
        if self._calls == 1:
            return OCRReading("MH 0I BC 5678", 0.65, (), variant_name, self.engine_name)
        return OCRReading("MH 01 BC 5678", 0.92, (), variant_name, self.engine_name)


def _make_video_service(
    tmp_path: Path,
    *,
    ready: bool = True,
    empty: bool = False,
) -> tuple[RecognitionService, DatabaseManager]:
    repo_root = Path(__file__).resolve().parents[1]
    base_cfg = load_app_config(
        project_root=tmp_path,
        model_config_path=repo_root / "config" / "model.yaml",
        settings_config_path=repo_root / "config" / "settings.yaml",
        load_env=False,
    )
    cfg = replace(
        base_cfg,
        settings=replace(
            base_cfg.settings,
            database=replace(
                base_cfg.settings.database,
                sqlite_path=str(tmp_path / "data" / "video_test.db"),
            ),
        ),
    )
    ensure_runtime_directories(cfg)

    db_manager = DatabaseManager(sqlite_path=cfg.settings.database.sqlite_path)
    db_manager.init_db()
    repo = DetectionRepository(db_manager)

    if ready:
        weights_file = tmp_path / "models" / "mock_plate.pt"
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        weights_file.write_bytes(b"mock")
        load_res = ModelLoadResult(
            status=ModelStatus.READY,
            model=_FakeVideoYOLO(empty=empty),
            model_name="test_plate",
            model_version="0.4.0-test",
            weights_path=weights_file,
            weights_sha256="abc123",
            device="cpu",
            message="Ready",
        )
    else:
        load_res = ModelLoadResult(
            status=ModelStatus.WEIGHTS_MISSING,
            model=None,
            model_name="test_plate",
            model_version="0.4.0-test",
            weights_path=None,
            weights_sha256=None,
            device="cpu",
            message="Missing weights",
        )

    service = RecognitionService(
        config=cfg,
        detector=PlateDetector(load_result=load_res, model_config=cfg.model),
        ocr_reader=_FakeVideoOCR(),
        validator=PlateValidator(cfg.settings.validation),
        repository=repo,
    )
    return service, db_manager


def test_end_to_end_video_recognition_consensus_and_cleanup(tmp_path: Path) -> None:
    """Processes video, aggregates multi-frame consensus, suppresses duplicates, cleans temp."""
    service, db_manager = _make_video_service(tmp_path)
    try:
        src_vid = tmp_path / "input_clip.mp4"
        payload = _create_synthetic_mp4(src_vid, num_frames=9, fps=24.0)

        resp = service.process_video_bytes(
            data=payload,
            filename="highway_clip.mp4",
            frame_stride=3,
            duplicate_window_seconds=30,
        )

        assert resp.status == "success"
        assert resp.total_frames == 9
        assert resp.sampled_frames == 3
        assert resp.annotated_video_path is not None
        assert (tmp_path / resp.annotated_video_path).is_file()
        assert len(resp.detections) == 1

        plate = resp.detections[0]
        assert plate.registration_number == "MH01BC5678"
        assert plate.frame_observations == 3
        assert plate.is_duplicate is False
        assert plate.crop_image_path is not None
        assert (tmp_path / plate.crop_image_path).is_file()

        contract = resp.to_contract_dict()
        assert contract["source_type"] == "video"
        assert len(contract["unique_plate_observations"]) == 1

        # Uploaded temp staging file cleaned up
        temp_files = list((tmp_path / service.config.settings.storage.temp_dir).glob("upload_*"))
        assert temp_files == []

        # Re-processing same vehicle immediately within 30s suppresses duplicate DB row
        resp2 = service.process_video_bytes(
            data=payload,
            filename="highway_clip_2.mp4",
            frame_stride=3,
            duplicate_window_seconds=30,
        )
        assert resp2.detections[0].is_duplicate is True
        assert service.get_dashboard_metrics().total_detected_plates == 1
    finally:
        db_manager.dispose()


def test_video_service_handles_missing_weights_and_invalid_video(tmp_path: Path) -> None:
    """Video service returns explicit model_unavailable and validation_error responses."""
    svc_missing, db1 = _make_video_service(tmp_path / "m1", ready=False)
    try:
        valid_mp4 = _create_synthetic_mp4(tmp_path / "clip.mp4", num_frames=4)
        res = svc_missing.process_video_bytes(valid_mp4, "clip.mp4")
        assert res.status == "model_unavailable"

        bad = svc_missing.process_video_bytes(b"BAD_VIDEO", "evil.mp4")
        assert bad.status == "validation_error"
    finally:
        db1.dispose()


def _find_live_video_assets() -> tuple[Path | None, Path | None]:
    repo_root = Path(__file__).resolve().parents[1]
    weights = None
    for candidate in (
        repo_root / "models" / "yolo_plate_best.pt",
        repo_root / "models" / "yolo_plate_baseline.pt",
    ):
        if candidate.is_file():
            weights = candidate
            break

    samples_dir = repo_root / "datasets" / "samples"
    sample_vid = None
    if samples_dir.is_dir():
        for ext in ("*.mp4", "*.avi", "*.mov"):
            found = sorted(samples_dir.glob(ext))
            if found:
                sample_vid = found[0]
                break
    return weights, sample_vid


_LIVE_WEIGHTS, _LIVE_VIDEO = _find_live_video_assets()


@pytest.mark.skipif(
    _LIVE_WEIGHTS is None or _LIVE_VIDEO is None,
    reason="Live plate weights in models/ and sample video in datasets/samples/ not provided yet.",
)
def test_live_video_integration_when_assets_present(tmp_path: Path) -> None:
    """Runs actual YOLO + EasyOCR video inference when plate weights and video sample exist."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_app_config(project_root=repo_root)
    service = RecognitionService.from_config(
        replace(
            cfg,
            settings=replace(
                cfg.settings,
                database=replace(
                    cfg.settings.database, sqlite_path=str(tmp_path / "live_vid.db")
                ),
            ),
        )
    )
    assert _LIVE_VIDEO is not None
    resp = service.process_video_bytes(_LIVE_VIDEO.read_bytes(), _LIVE_VIDEO.name)
    assert resp.status in {"success", "no_plates_detected"}
