"""SQLite engine initialization and transactional session management."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import Base
from src.utils.logger import get_logger

_logger = get_logger(__name__)


class DatabaseError(RuntimeError):
    """Raised when a database connection or transaction fails."""


class DatabaseManager:
    """Manages SQLAlchemy engine, SQLite pragmas, and transactional sessions."""

    def __init__(
        self,
        sqlite_path: str | Path = "data/vahanai.db",
        echo_sql: bool = False,
    ) -> None:
        self._is_memory = str(sqlite_path) == ":memory:"
        if self._is_memory:
            db_url = "sqlite:///:memory:"
            self._db_path: Path | None = None
        else:
            resolved = Path(sqlite_path).resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = resolved
            db_url = f"sqlite:///{resolved.as_posix()}"

        self._engine: Engine = create_engine(
            db_url,
            echo=echo_sql,
            future=True,
            connect_args={"check_same_thread": False},
        )
        self._configure_sqlite_pragmas(self._engine, enable_wal=not self._is_memory)
        self._session_factory = sessionmaker(
            bind=self._engine,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    @staticmethod
    def _configure_sqlite_pragmas(engine: Engine, enable_wal: bool) -> None:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, _connection_record) -> None:  # noqa: ANN001
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if enable_wal:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def init_db(self) -> None:
        """Create all ORM tables and indexes if they do not exist."""
        try:
            Base.metadata.create_all(bind=self._engine)
        except SQLAlchemyError as exc:
            _logger.exception("Database schema initialization failed: %s", exc)
            raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional database session with automatic rollback on error."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            _logger.exception("Database transaction failed: %s", exc)
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """Close pooled database connections cleanly."""
        self._engine.dispose()
