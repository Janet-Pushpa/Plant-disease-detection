"""SQLAlchemy persistence layer for users, scans, and user feedback."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Union
import uuid

import bcrypt
from PIL import Image
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, selectinload, sessionmaker

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = _PROJECT_ROOT / "data" / "app.db"
DEFAULT_UPLOADS_DIR = _PROJECT_ROOT / "uploads"

ImageInput = Union[Image.Image, bytes, str, Path]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def resolve_database_url(database_url: Optional[str] = None) -> str:
    """Resolve DATABASE_URL from argument/env or default to local SQLite data/app.db."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url:
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]

    if url.startswith("sqlite:///") and url != "sqlite:///:memory:":
        sqlite_file = Path(url[len("sqlite:///") :])
        sqlite_file.parent.mkdir(parents=True, exist_ok=True)

    return url


class Base(DeclarativeBase):
    """Declarative base for database models."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(150), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    scans: Mapped[List["Scan"]] = relationship("Scan", back_populates="user")


class Scan(Base):
    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True, index=True
    )
    session_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    gradcam_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    model_version: Mapped[str] = mapped_column(
        String(100), nullable=False, default="efficientnet_v2_s"
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    predicted_class: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    top_k_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False, index=True
    )

    user: Mapped[Optional[User]] = relationship("User", back_populates="scans")
    feedback_entries: Mapped[List["Feedback"]] = relationship("Feedback", back_populates="scan")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("scans.id"), nullable=False, index=True
    )
    is_helpful: Mapped[bool] = mapped_column(Boolean, nullable=False)
    corrected_class: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    scan: Mapped[Scan] = relationship("Scan", back_populates="feedback_entries")


def _hash_password(password: str) -> str:
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def _check_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def _save_image_artifact(
    image: ImageInput,
    uploads_dir: Path,
    suffix: str = "",
) -> str:
    """Persist an uploaded or Grad-CAM image under uploads_dir by UUID."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_stem = f"{uuid.uuid4().hex}{suffix}"

    if isinstance(image, Image.Image):
        dest = uploads_dir / f"{file_stem}.png"
        image.save(dest, format="PNG")
        return str(dest)

    if isinstance(image, (bytes, bytearray)):
        dest = uploads_dir / f"{file_stem}.png"
        dest.write_bytes(bytes(image))
        return str(dest)

    src_path = Path(image)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source image not found: {src_path}")
    ext = src_path.suffix.lower() if src_path.suffix else ".png"
    dest = uploads_dir / f"{file_stem}{ext}"
    shutil.copy2(src_path, dest)
    return str(dest)


def _user_to_dict(user: User) -> Dict[str, Any]:
    return {
        "id": user.id,
        "username": user.username,
        "created_at": user.created_at,
    }


def _scan_to_dict(scan: Scan, include_feedback: bool = False) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "id": scan.id,
        "user_id": scan.user_id,
        "session_id": scan.session_id,
        "image_path": scan.image_path,
        "gradcam_path": scan.gradcam_path,
        "model_version": scan.model_version,
        "status": scan.status,
        "predicted_class": scan.predicted_class,
        "confidence": scan.confidence,
        "top_k": json.loads(scan.top_k_json) if scan.top_k_json else {},
        "top_k_json": scan.top_k_json,
        "latency_ms": scan.latency_ms,
        "created_at": scan.created_at,
    }
    if include_feedback:
        latest_fb = scan.feedback_entries[-1] if scan.feedback_entries else None
        data["feedback"] = _feedback_to_dict(latest_fb) if latest_fb is not None else None
    return data


def _feedback_to_dict(fb: Feedback) -> Dict[str, Any]:
    return {
        "id": fb.id,
        "scan_id": fb.scan_id,
        "is_helpful": fb.is_helpful,
        "corrected_class": fb.corrected_class,
        "notes": fb.notes,
        "created_at": fb.created_at,
    }


class DatabaseManager:
    """SQLAlchemy database manager supporting SQLite (default) and PostgreSQL."""

    def __init__(
        self,
        database_url: Optional[str] = None,
        uploads_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.database_url = resolve_database_url(database_url)
        self.uploads_dir = Path(uploads_dir) if uploads_dir else DEFAULT_UPLOADS_DIR

        connect_args: Dict[str, Any] = {}
        if self.database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        self.engine: Engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            future=True,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
        )
        Base.metadata.create_all(self.engine)
        self._ensure_scans_session_id_column()

    def _ensure_scans_session_id_column(self) -> None:
        """Add scans.session_id if upgrading an existing SQLite/Postgres database."""
        existing_cols = {col["name"] for col in inspect(self.engine).get_columns("scans")}
        if "session_id" not in existing_cols:
            with self.engine.begin() as conn:
                conn.execute(text("ALTER TABLE scans ADD COLUMN session_id VARCHAR(64)"))
                conn.execute(
                    text("CREATE INDEX IF NOT EXISTS ix_scans_session_id ON scans (session_id)")
                )

    def create_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Create a new user with a bcrypt password hash; return None if username exists."""
        clean_username = username.strip()
        if not clean_username or not password:
            raise ValueError("Username and password must be non-empty.")

        with self.SessionLocal() as session:
            existing = session.scalar(select(User).where(User.username == clean_username))
            if existing is not None:
                return None

            user = User(
                username=clean_username,
                password_hash=_hash_password(password),
            )
            session.add(user)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                return None
            session.refresh(user)
            return _user_to_dict(user)

    def verify_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Verify user credentials against bcrypt hash and return user dict if valid."""
        clean_username = username.strip()
        if not clean_username or not password:
            return None

        with self.SessionLocal() as session:
            user = session.scalar(select(User).where(User.username == clean_username))
            if user is None:
                return None
            if not _check_password(password, user.password_hash):
                return None
            return _user_to_dict(user)

    def save_scan(
        self,
        image: ImageInput,
        status: str,
        user_id: Optional[int] = None,
        session_id: Optional[str] = None,
        gradcam_image: Optional[ImageInput] = None,
        model_version: str = "efficientnet_v2_s",
        predicted_class: Optional[str] = None,
        confidence: float = 0.0,
        top_k: Optional[Union[Dict[str, float], str]] = None,
        latency_ms: float = 0.0,
    ) -> Dict[str, Any]:
        """Save uploaded image/Grad-CAM to disk by UUID and insert scan record."""
        saved_image_path = _save_image_artifact(image, self.uploads_dir)
        saved_gradcam_path: Optional[str] = None
        if gradcam_image is not None:
            saved_gradcam_path = _save_image_artifact(
                gradcam_image, self.uploads_dir, suffix="_gradcam"
            )

        if top_k is None:
            top_k_json = "{}"
        elif isinstance(top_k, str):
            top_k_json = top_k
        else:
            top_k_json = json.dumps(top_k)

        clean_session_id = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None

        with self.SessionLocal() as session:
            scan = Scan(
                user_id=user_id,
                session_id=clean_session_id,
                image_path=saved_image_path,
                gradcam_path=saved_gradcam_path,
                model_version=model_version,
                status=status,
                predicted_class=predicted_class,
                confidence=float(confidence),
                top_k_json=top_k_json,
                latency_ms=float(latency_ms),
            )
            session.add(scan)
            session.commit()
            session.refresh(scan)
            return _scan_to_dict(scan)

    def get_scan_history(
        self,
        user_id: Optional[int] = None,
        guest_session_id: Optional[str] = None,
        sort_by: str = "created_at",
        descending: bool = True,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Retrieve scan history scoped strictly to user_id or guest_session_id."""
        clean_guest_id = (
            guest_session_id.strip()
            if isinstance(guest_session_id, str) and guest_session_id.strip()
            else None
        )
        if user_id is None and clean_guest_id is None:
            raise ValueError(
                "Either user_id or guest_session_id must be provided to get_scan_history()."
            )

        sort_columns = {
            "created_at": Scan.created_at,
            "confidence": Scan.confidence,
            "latency_ms": Scan.latency_ms,
        }
        order_col = sort_columns.get(sort_by, Scan.created_at)
        order_expr = desc(order_col) if descending else order_col

        stmt = select(Scan).options(selectinload(Scan.feedback_entries))
        if user_id is not None:
            stmt = stmt.where(Scan.user_id == user_id)
        else:
            stmt = stmt.where(Scan.user_id.is_(None), Scan.session_id == clean_guest_id)
        stmt = stmt.order_by(order_expr, desc(Scan.id) if descending else Scan.id).limit(limit)

        with self.SessionLocal() as session:
            scans = session.scalars(stmt).all()
            return [_scan_to_dict(scan, include_feedback=True) for scan in scans]

    def save_feedback(
        self,
        scan_id: int,
        is_helpful: bool,
        corrected_class: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store user feedback linked to an existing scan."""
        with self.SessionLocal() as session:
            scan = session.get(Scan, scan_id)
            if scan is None:
                raise ValueError(f"Scan not found: id={scan_id}")

            fb = Feedback(
                scan_id=scan_id,
                is_helpful=bool(is_helpful),
                corrected_class=corrected_class,
                notes=notes,
            )
            session.add(fb)
            session.commit()
            session.refresh(fb)
            return _feedback_to_dict(fb)

    def dispose(self) -> None:
        """Dispose the underlying SQLAlchemy engine."""
        self.engine.dispose()


_default_db: Optional[DatabaseManager] = None


def _get_default_db() -> DatabaseManager:
    global _default_db
    if _default_db is None:
        _default_db = DatabaseManager()
    return _default_db


def create_user(
    username: str,
    password: str,
    db: Optional[DatabaseManager] = None,
) -> Optional[Dict[str, Any]]:
    """Create a user using the provided or default DatabaseManager."""
    return (db or _get_default_db()).create_user(username=username, password=password)


def verify_user(
    username: str,
    password: str,
    db: Optional[DatabaseManager] = None,
) -> Optional[Dict[str, Any]]:
    """Verify a user's credentials using the provided or default DatabaseManager."""
    return (db or _get_default_db()).verify_user(username=username, password=password)


def save_scan(
    image: ImageInput,
    status: str,
    user_id: Optional[int] = None,
    session_id: Optional[str] = None,
    gradcam_image: Optional[ImageInput] = None,
    model_version: str = "efficientnet_v2_s",
    predicted_class: Optional[str] = None,
    confidence: float = 0.0,
    top_k: Optional[Union[Dict[str, float], str]] = None,
    latency_ms: float = 0.0,
    db: Optional[DatabaseManager] = None,
) -> Dict[str, Any]:
    """Save a scan using the provided or default DatabaseManager."""
    return (db or _get_default_db()).save_scan(
        image=image,
        status=status,
        user_id=user_id,
        session_id=session_id,
        gradcam_image=gradcam_image,
        model_version=model_version,
        predicted_class=predicted_class,
        confidence=confidence,
        top_k=top_k,
        latency_ms=latency_ms,
    )


def get_scan_history(
    user_id: Optional[int] = None,
    guest_session_id: Optional[str] = None,
    sort_by: str = "created_at",
    descending: bool = True,
    limit: int = 50,
    db: Optional[DatabaseManager] = None,
) -> List[Dict[str, Any]]:
    """Get scan history using the provided or default DatabaseManager."""
    return (db or _get_default_db()).get_scan_history(
        user_id=user_id,
        guest_session_id=guest_session_id,
        sort_by=sort_by,
        descending=descending,
        limit=limit,
    )


def save_feedback(
    scan_id: int,
    is_helpful: bool,
    corrected_class: Optional[str] = None,
    notes: Optional[str] = None,
    db: Optional[DatabaseManager] = None,
) -> Dict[str, Any]:
    """Save scan feedback using the provided or default DatabaseManager."""
    return (db or _get_default_db()).save_feedback(
        scan_id=scan_id,
        is_helpful=is_helpful,
        corrected_class=corrected_class,
        notes=notes,
    )
