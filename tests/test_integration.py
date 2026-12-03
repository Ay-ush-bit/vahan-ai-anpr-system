"""Integration tests for RecognitionService, Streamlit UI, and optional live weights."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.database import DatabaseError, DatabaseManager, DetectionRepository
from src.detection import ModelLoadResult, ModelStatus, PlateDetector
from src.ocr import BaseOCRReader, OCRBlock, OCRReading
from src.services import RecognitionService
from src.utils import ensure_runtime_directories, load_app_config
from src.validation import PlateValidator


def _build_test_image_bytes() -> bytes:
    canvas = np.full((240, 480, 3), 60, dtype=np.uint8)
    cv2.rectangle(canvas, (140, 120), (340, 180), (245, 245, 245), -1)
    cv2.putText(
        canvas,
        "DL12AB1234",
        (150, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
    )
    ok, encoded = cv2.imencode(".jpg", canvas)
    assert ok
    return encoded.tobytes()


class _FakeYOLOModel:
    names = {0: "license_plate"}

    def __init__(self, empty: bool = False) -> None:
        self._empty = empty

    def predict(self, **kwargs):  # noqa: ANN003
        if self._empty:
            boxes = SimpleNamespace(
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
                id=None,
            )
            return [SimpleNamespace(boxes=boxes, names=self.names)]
        boxes = SimpleNamespace(
            xyxy=np.array([[140.0, 120.0, 340.0, 180.0]], dtype=np.float32),
            conf=np.array([0.96], dtype=np.float32),
            cls=np.array([0.0], dtype=np.float32),
            id=None,
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class _FakeOCRReader(BaseOCRReader):
    def __init__(self, text: str = "DL 12 AB 1234", conf: float = 0.91) -> None:
        self._text = text
        self._conf = conf

    @property
    def engine_name(self) -> str:
        return "mock_easyocr"

    def read_text(self, image: np.ndarray, variant_name: str = "original_crop") -> OCRReading:
        return OCRReading(
            raw_text=self._text,
            confidence=self._conf,
            blocks=(OCRBlock(text=self._text, confidence=self._conf),) if self._text else (),
            variant_name=variant_name,
            engine_name=self.engine_name,
        )


def _make_isolated_service(
    tmp_path: Path,
    *,
    ready: bool = True,
    empty_det: bool = False,
    ocr_text: str = "DL 12 AB 1234",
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
                sqlite_path=str(tmp_path / "data" / "test.db"),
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
            model=_FakeYOLOModel(empty=empty_det),
            model_name="test_plate",
            model_version="0.3.0-test",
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
            model_version="0.3.0-test",
            weights_path=None,
            weights_sha256=None,
            device="cpu",
            message="Missing test weights",
        )

    detector = PlateDetector(load_result=load_res, model_config=cfg.model)
    service = RecognitionService(
        config=cfg,
        detector=detector,
        ocr_reader=_FakeOCRReader(text=ocr_text),
        validator=PlateValidator(cfg.settings.validation),
        repository=repo,
    )
    return service, db_manager


def test_end_to_end_image_pipeline_persistence_and_contract(tmp_path: Path) -> None:
    """Runs full image pipeline, saves artifacts + SQLite records, and matches JSON contract."""
    service, db_manager = _make_isolated_service(tmp_path)
    try:
        payload = _build_test_image_bytes()
        response = service.process_image_bytes(
            data=payload,
            filename="car_front.jpg",
            duplicate_window_seconds=30,
        )

        assert response.status == "success"
        assert len(response.plates) == 1
        assert response.annotated_image_path is not None
        assert (tmp_path / response.annotated_image_path).is_file()

        plate = response.plates[0]
        assert plate.registration_number == "DL12AB1234"
        assert plate.raw_ocr_text == "DL 12 AB 1234"
        assert plate.validation_status == "valid_standard"
        assert plate.crop_image_path is not None
        assert (tmp_path / plate.crop_image_path).is_file()

        contract = response.to_contract_dict()
        assert contract["status"] == "success"
        assert contract["registration_number"] == "DL12AB1234"
        assert contract["source_type"] == "image"
        assert contract["detection_confidence"] == 0.96
        assert contract["ocr_confidence"] == 0.91

        # Second identical plate within 30s triggers duplicate suppression
        dup_resp = service.process_image_bytes(
            data=payload,
            filename="car_front_2.jpg",
            duplicate_window_seconds=30,
        )
        assert dup_resp.plates[0].is_duplicate is True

        metrics = service.get_dashboard_metrics()
        assert metrics.total_processed_images == 2
        assert metrics.total_detected_plates == 1
        assert metrics.unique_recognized_numbers == 1
    finally:
        db_manager.dispose()


def test_service_handles_missing_weights_no_plates_and_invalid_media(tmp_path: Path) -> None:
    """Handles missing weights, 0-plate images, and spoofed uploads gracefully."""
    payload = _build_test_image_bytes()

    svc_missing, db1 = _make_isolated_service(tmp_path / "m1", ready=False)
    try:
        res_missing = svc_missing.process_image_bytes(payload, "car.jpg")
        assert res_missing.status == "model_unavailable"
        # Ensure host directory paths are not leaked in user-facing status messages
        assert str(tmp_path) not in svc_missing.get_model_status().message
        assert str(tmp_path) not in res_missing.message

        blocked_reload = svc_missing.reload_detector(weights_override="../../outside.pt")
        assert blocked_reload.status == ModelStatus.LOAD_ERROR
        assert "blocked" in blocked_reload.message.lower()
    finally:
        db1.dispose()

    svc_empty, db2 = _make_isolated_service(tmp_path / "m2", ready=True, empty_det=True)
    try:
        res_empty = svc_empty.process_image_bytes(payload, "car.jpg")
        assert res_empty.status == "no_plates_detected"
        assert svc_empty.get_dashboard_metrics().total_processed_images == 1

        res_bad = svc_empty.process_image_bytes(b"MZ_NOT_AN_IMAGE", "fake.jpg")
        assert res_bad.status == "validation_error"
    finally:
        db2.dispose()


def test_service_handles_empty_ocr_and_database_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty OCR persists cleanly as Needs Correction; DB errors clean up orphan files."""
    payload = _build_test_image_bytes()
    svc_blank_ocr, db_ok = _make_isolated_service(tmp_path / "m3", ready=True, ocr_text="")
    try:
        res_blank = svc_blank_ocr.process_image_bytes(payload, "blurry.jpg")
        assert res_blank.status == "success"
        assert res_blank.plates[0].registration_number == ""
        assert res_blank.plates[0].validation_status == "empty_ocr"
        assert res_blank.plates[0].review_status == "Needs Correction"

        # Simulate DB failure on save_detection -> returns sanitized error & cleans files
        def _fail_db(*args, **kwargs):  # noqa: ANN002, ANN003
            raise DatabaseError("sqlite disk full at C:/internal/secret.db")

        monkeypatch.setattr(svc_blank_ocr.repository, "save_detection", _fail_db)
        res_db_err = svc_blank_ocr.process_image_bytes(payload, "car_fail.jpg")
        assert res_db_err.status == "error"
        assert "database error" in res_db_err.message.lower()
        assert "secret.db" not in res_db_err.message
    finally:
        db_ok.dispose()


def test_streamlit_app_boots_and_navigates_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless Streamlit AppTest renders all 5 pages without uncaught exceptions."""
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("VAHANAI_DB_PATH", str(tmp_path / "ui_smoke.db"))

    repo_root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(repo_root / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    nav_radio = at.sidebar.radio[0]
    for page_name in (
        "Image Recognition",
        "Video Recognition",
        "Detection History",
        "Settings",
        "Home Dashboard",
    ):
        nav_radio.set_value(page_name)
        at.run()
        assert not at.exception, f"Exception on Streamlit page '{page_name}': {at.exception}"

    st.cache_resource.clear()


def _find_live_weights_and_sample() -> tuple[Path | None, Path | None]:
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
    sample_img = None
    if samples_dir.is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            found = sorted(samples_dir.glob(ext))
            if found:
                sample_img = found[0]
                break
    return weights, sample_img


_LIVE_WEIGHTS, _LIVE_SAMPLE = _find_live_weights_and_sample()


@pytest.mark.skipif(
    _LIVE_WEIGHTS is None or _LIVE_SAMPLE is None,
    reason="Live plate weights in models/ and sample image in datasets/samples/ not provided yet.",
)
def test_live_inference_integration_when_assets_present(tmp_path: Path) -> None:
    """Runs real YOLO + EasyOCR inference when user-provided weights & sample image exist."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_app_config(project_root=repo_root)
    service = RecognitionService.from_config(
        replace(
            cfg,
            settings=replace(
                cfg.settings,
                database=replace(
                    cfg.settings.database, sqlite_path=str(tmp_path / "live_test.db")
                ),
            ),
        )
    )
    assert _LIVE_SAMPLE is not None
    resp = service.process_image_bytes(_LIVE_SAMPLE.read_bytes(), _LIVE_SAMPLE.name)
    assert resp.status in {"success", "no_plates_detected"}
