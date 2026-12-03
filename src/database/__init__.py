"""SQLite and SQLAlchemy persistence layer for VahanAI."""

from src.database.connection import DatabaseError, DatabaseManager
from src.database.models import (
    Base,
    Detection,
    ModelMetadata,
    ProcessingLog,
    Vehicle,
)
from src.database.repository import (
    DashboardMetrics,
    DetectionRepository,
    SavedDetectionResult,
)

__all__ = [
    "Base",
    "DashboardMetrics",
    "DatabaseError",
    "DatabaseManager",
    "Detection",
    "DetectionRepository",
    "ModelMetadata",
    "ProcessingLog",
    "SavedDetectionResult",
    "Vehicle",
]
