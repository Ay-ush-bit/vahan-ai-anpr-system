"""Phase 1 environment verification script for VahanAI.

Verifies Python version, core library imports, NumPy < 2.0 constraint,
CUDA vs. CPU execution mode, OpenCV operations, SQLAlchemy SQLite smoke test,
and configuration loading.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))


def main() -> int:
    print(f"Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 11):
        print("FAIL: Python 3.11+ is required.")
        return 1

    required_modules = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("ultralytics", "Ultralytics YOLOv8"),
        ("cv2", "OpenCV"),
        ("easyocr", "EasyOCR"),
        ("streamlit", "Streamlit"),
        ("sqlalchemy", "SQLAlchemy"),
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("PIL", "Pillow"),
        ("plotly", "Plotly"),
        ("pytest", "Pytest"),
        ("dotenv", "python-dotenv"),
        ("yaml", "PyYAML"),
        ("lap", "lapx (ByteTrack LAP solver)"),
    ]

    imported: dict[str, object] = {}
    for mod_name, label in required_modules:
        try:
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", "installed")
            imported[mod_name] = mod
            print(f"[OK] {label:<28} version={version}")
        except Exception as exc:
            print(f"[FAIL] {label:<28} error={exc}")
            return 1

    np_mod = imported["numpy"]
    np_major = int(str(getattr(np_mod, "__version__", "0")).split(".")[0])
    if np_major >= 2:
        print(f"[FAIL] NumPy must be < 2.0 for EasyOCR Windows stability; found {np_mod.__version__}")
        return 1
    print(f"[OK] NumPy constraint (<2.0) satisfied: {np_mod.__version__}")

    torch_mod = imported["torch"]
    cuda_available = bool(torch_mod.cuda.is_available())
    if cuda_available:
        device_name = torch_mod.cuda.get_device_name(0)
        print(f"[OK] Execution device: CUDA GPU ({device_name})")
    else:
        print("[OK] Execution device: CPU fallback (no CUDA GPU detected)")

    # Smoke test OpenCV grayscale + CLAHE on synthetic image
    cv2_mod = imported["cv2"]
    sample = np_mod.zeros((64, 160, 3), dtype=np_mod.uint8)
    gray = cv2_mod.cvtColor(sample, cv2_mod.COLOR_BGR2GRAY)
    clahe = cv2_mod.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    assert enhanced.shape == (64, 160), "Unexpected OpenCV output shape"
    print("[OK] OpenCV grayscale + CLAHE smoke check passed")

    # Smoke test SQLAlchemy + SQLite in-memory connection
    sa_mod = imported["sqlalchemy"]
    engine = sa_mod.create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        result = conn.execute(sa_mod.text("SELECT 1")).scalar_one()
        assert result == 1
    print("[OK] SQLAlchemy SQLite in-memory smoke check passed")

    # Smoke test configuration loading & logging setup
    from src.utils import configure_logging, ensure_runtime_directories, load_app_config

    config = load_app_config(project_root=PROJECT_ROOT)
    ensure_runtime_directories(config)
    logger = configure_logging(
        log_dir=PROJECT_ROOT / config.settings.app.log_dir,
        log_file=config.settings.app.log_file,
        level=config.settings.app.log_level,
        max_bytes=config.settings.app.log_max_bytes,
        backup_count=config.settings.app.log_backup_count,
    )
    logger.info("Phase 1 environment verification completed successfully.")
    print(f"[OK] Loaded configs ({config.model.model_name}, allow_coco_fallback={config.model.allow_coco_fallback})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
