"""Pluggable OCR interface and single-load EasyOCR implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

import numpy as np
import torch

from src.utils.config_loader import OCRSettings
from src.utils.logger import get_logger

_logger = get_logger(__name__)
_EASYOCR_INIT_LOCK = threading.Lock()


@dataclass(frozen=True)
class OCRBlock:
    """Single detected text block returned by an OCR engine."""

    text: str
    confidence: float
    bbox: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class OCRReading:
    """Aggregated raw OCR reading for a single plate image/variant."""

    raw_text: str
    confidence: float
    blocks: tuple[OCRBlock, ...]
    variant_name: str
    engine_name: str

    @property
    def is_empty(self) -> bool:
        return not self.raw_text.strip()


class BaseOCRReader(ABC):
    """Abstract OCR interface enabling multiple OCR backends without service changes."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Identifier of the OCR engine backend."""

    @abstractmethod
    def read_text(
        self,
        image: np.ndarray,
        variant_name: str = "original_crop",
    ) -> OCRReading:
        """Extract text and confidence from a single cropped plate image."""


def _block_geometry(
    bbox: Sequence[Sequence[float]] | None,
) -> tuple[float, float, float]:
    """Compute (x_min, y_center, height) for top-to-bottom, left-to-right sorting."""
    if not bbox:
        return (0.0, 0.0, 0.0)
    xs = [float(pt[0]) for pt in bbox]
    ys = [float(pt[1]) for pt in bbox]
    x_min = min(xs)
    y_min = min(ys)
    y_max = max(ys)
    return (x_min, 0.5 * (y_min + y_max), max(1.0, y_max - y_min))


def _sort_blocks_reading_order(blocks: Sequence[OCRBlock]) -> list[OCRBlock]:
    """Order multi-line plate blocks top-to-bottom across rows, left-to-right per row."""
    if len(blocks) <= 1:
        return list(blocks)

    geometries = [_block_geometry(b.bbox) for b in blocks]
    heights = sorted(g[2] for g in geometries if g[2] > 0)
    median_height = heights[len(heights) // 2] if heights else 20.0
    row_threshold = max(8.0, 0.55 * median_height)

    indexed = sorted(
        zip(blocks, geometries),
        key=lambda item: (item[1][1], item[1][0]),
    )

    rows: list[list[tuple[OCRBlock, tuple[float, float, float]]]] = []
    for item in indexed:
        if not rows:
            rows.append([item])
            continue
        current_row_y = sum(entry[1][1] for entry in rows[-1]) / len(rows[-1])
        if abs(item[1][1] - current_row_y) <= row_threshold:
            rows[-1].append(item)
        else:
            rows.append([item])

    ordered: list[OCRBlock] = []
    for row in rows:
        row.sort(key=lambda item: item[1][0])
        ordered.extend(entry[0] for entry in row)
    return ordered


class EasyOCRReader(BaseOCRReader):
    """Single-load EasyOCR implementation supporting CPU and GPU execution."""

    def __init__(
        self,
        settings: OCRSettings,
        device: str = "auto",
        model_storage_directory: str | Path | None = None,
        reader_factory: Callable[..., Any] | None = None,
        eager_load: bool = False,
    ) -> None:
        self._settings = settings
        self._device = device
        self._model_storage_directory = (
            str(model_storage_directory) if model_storage_directory is not None else None
        )
        self._reader_factory = reader_factory
        self._reader: Any | None = None

        if eager_load:
            self._get_or_init_reader()

    @property
    def engine_name(self) -> str:
        return "easyocr"

    @property
    def is_loaded(self) -> bool:
        return self._reader is not None

    def _use_gpu(self) -> bool:
        req = self._device.strip().lower()
        if req == "cpu":
            return False
        if req.startswith("cuda"):
            return bool(torch.cuda.is_available())
        return bool(torch.cuda.is_available())

    def _get_or_init_reader(self) -> Any:
        if self._reader is not None:
            return self._reader

        with _EASYOCR_INIT_LOCK:
            if self._reader is not None:
                return self._reader

            use_gpu = self._use_gpu()
            languages = list(self._settings.languages)

            if self._reader_factory is not None:
                reader_instance = self._reader_factory(languages, gpu=use_gpu)
            else:
                import easyocr

                kwargs: dict[str, Any] = {"gpu": use_gpu}
                if self._model_storage_directory is not None:
                    storage_path = Path(self._model_storage_directory)
                    storage_path.mkdir(parents=True, exist_ok=True)
                    user_net_dir = storage_path / "user_network"
                    user_net_dir.mkdir(parents=True, exist_ok=True)
                    kwargs["model_storage_directory"] = str(storage_path)
                    kwargs["user_network_directory"] = str(user_net_dir)
                reader_instance = easyocr.Reader(languages, **kwargs)

            self._reader = reader_instance
            _logger.info(
                "Initialized EasyOCR reader once (languages=%s, gpu=%s).",
                languages,
                use_gpu,
            )
            return self._reader

    def read_text(
        self,
        image: np.ndarray,
        variant_name: str = "original_crop",
    ) -> OCRReading:
        """Run EasyOCR on one plate crop and return ordered raw text + confidence."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            return OCRReading(
                raw_text="",
                confidence=0.0,
                blocks=(),
                variant_name=variant_name,
                engine_name=self.engine_name,
            )

        reader = self._get_or_init_reader()
        try:
            raw_detections = reader.readtext(
                image,
                allowlist=self._settings.allowlist,
                detail=1,
                paragraph=False,
            )
        except Exception as exc:
            _logger.exception("EasyOCR inference failed on variant '%s': %s", variant_name, exc)
            return OCRReading(
                raw_text="",
                confidence=0.0,
                blocks=(),
                variant_name=variant_name,
                engine_name=self.engine_name,
            )

        blocks: list[OCRBlock] = []
        for item in raw_detections or []:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            bbox_raw, text_raw, conf_raw = item[0], item[1], item[2]
            text_clean = str(text_raw or "").strip()
            if not text_clean:
                continue
            bbox_pts = (
                tuple((float(pt[0]), float(pt[1])) for pt in bbox_raw)
                if bbox_raw
                else None
            )
            conf_val = max(0.0, min(1.0, float(conf_raw)))
            blocks.append(OCRBlock(text=text_clean, confidence=conf_val, bbox=bbox_pts))

        if not blocks:
            return OCRReading(
                raw_text="",
                confidence=0.0,
                blocks=(),
                variant_name=variant_name,
                engine_name=self.engine_name,
            )

        ordered = _sort_blocks_reading_order(blocks)
        joined_text = " ".join(block.text for block in ordered)

        total_chars = sum(max(1, len(block.text.replace(" ", ""))) for block in ordered)
        weighted_conf = sum(
            block.confidence * max(1, len(block.text.replace(" ", "")))
            for block in ordered
        ) / float(total_chars)

        return OCRReading(
            raw_text=joined_text,
            confidence=round(weighted_conf, 4),
            blocks=tuple(ordered),
            variant_name=variant_name,
            engine_name=self.engine_name,
        )
