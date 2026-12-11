"""Pytest suite for SQLAlchemy database persistence and feedback loop."""

import json
from pathlib import Path

from PIL import Image
import pytest
from sqlalchemy import select

from src.db.database import (
    DatabaseManager,
    Feedback,
    User,
    create_user,
    get_scan_history,
    resolve_database_url,
    save_feedback,
    save_scan,
    verify_user,
)


@pytest.fixture
def test_db(tmp_path: Path):
    db_file = tmp_path / "test_app.db"
    uploads_dir = tmp_path / "uploads"
    manager = DatabaseManager(
        database_url=f"sqlite:///{db_file.as_posix()}",
        uploads_dir=uploads_dir,
    )
    yield manager
    manager.dispose()


def test_resolve_database_url_normalizes_postgres_and_defaults(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    default_url = resolve_database_url()
    assert default_url.startswith("sqlite:///")
    assert default_url.endswith("data/app.db")

    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@host:5432/dbname")
    assert resolve_database_url() == "postgresql://user:pass@host:5432/dbname"


def test_user_registration_bcrypt_and_login(test_db: DatabaseManager):
    created = create_user("alice", "s3cr3t-pass!", db=test_db)
    assert created is not None
    assert created["username"] == "alice"
    assert isinstance(created["id"], int)

    # Duplicate registration returns None
    assert create_user("alice", "other-pass", db=test_db) is None

    # Stored password hash is bcrypt, never plaintext or SHA-256
    with test_db.SessionLocal() as session:
        user_row = session.scalar(select(User).where(User.username == "alice"))
        assert user_row is not None
        assert user_row.password_hash != "s3cr3t-pass!"
        assert user_row.password_hash.startswith("$2")

    # Verify credentials
    verified = verify_user("alice", "s3cr3t-pass!", db=test_db)
    assert verified is not None
    assert verified["id"] == created["id"]
    assert verify_user("alice", "wrong-pass", db=test_db) is None
    assert verify_user("unknown", "s3cr3t-pass!", db=test_db) is None


def test_save_scan_and_history_for_user_and_guest(test_db: DatabaseManager):
    user = create_user("bob", "hunter2", db=test_db)
    assert user is not None

    leaf_img = Image.new("RGB", (128, 128), color=(30, 140, 40))
    gradcam_img = Image.new("RGB", (128, 128), color=(200, 50, 30))

    user_scan = save_scan(
        image=leaf_img,
        gradcam_image=gradcam_img,
        status="ok",
        user_id=user["id"],
        model_version="efficientnet_v2_s",
        predicted_class="Tomato_healthy",
        confidence=0.92,
        top_k={"Tomato_healthy": 0.92, "Tomato_Early_blight": 0.08},
        latency_ms=42.5,
        db=test_db,
    )

    guest_scan = save_scan(
        image=leaf_img,
        status="abstain",
        user_id=None,
        session_id="guest-bob-tab",
        predicted_class="Uncertain / Possible non-leaf or unsupported disease",
        confidence=0.41,
        top_k={"Tomato_Early_blight": 0.41},
        latency_ms=31.0,
        db=test_db,
    )

    assert user_scan["user_id"] == user["id"]
    assert guest_scan["user_id"] is None
    assert guest_scan["session_id"] == "guest-bob-tab"
    assert Path(user_scan["image_path"]).is_file()
    assert Path(user_scan["image_path"]).parent == test_db.uploads_dir
    assert user_scan["gradcam_path"] is not None
    assert Path(user_scan["gradcam_path"]).is_file()
    assert guest_scan["gradcam_path"] is None
    assert json.loads(user_scan["top_k_json"]) == {
        "Tomato_healthy": 0.92,
        "Tomato_Early_blight": 0.08,
    }

    user_history = get_scan_history(user_id=user["id"], db=test_db)
    assert len(user_history) == 1
    assert user_history[0]["id"] == user_scan["id"]

    guest_history = get_scan_history(guest_session_id="guest-bob-tab", db=test_db)
    assert [s["id"] for s in guest_history] == [guest_scan["id"]]


def test_guest_and_user_scan_history_isolation(test_db: DatabaseManager):
    user_b = create_user("user_b", "strong-pass-b", db=test_db)
    assert user_b is not None

    leaf_img = Image.new("RGB", (64, 64), color=(40, 130, 40))

    scan_guest_a = save_scan(
        image=leaf_img,
        status="ok",
        user_id=None,
        session_id="guest-session-a",
        predicted_class="Tomato_healthy",
        confidence=0.88,
        db=test_db,
    )
    scan_guest_b = save_scan(
        image=leaf_img,
        status="ok",
        user_id=None,
        session_id="guest-session-b",
        predicted_class="Potato___Early_blight",
        confidence=0.77,
        db=test_db,
    )
    scan_user_b = save_scan(
        image=leaf_img,
        status="ok",
        user_id=user_b["id"],
        session_id=None,
        predicted_class="Potato___Late_blight",
        confidence=0.91,
        db=test_db,
    )

    with pytest.raises(ValueError, match="Either user_id or guest_session_id"):
        get_scan_history(db=test_db)

    guest_a_history = get_scan_history(guest_session_id="guest-session-a", db=test_db)
    assert [s["id"] for s in guest_a_history] == [scan_guest_a["id"]]

    guest_b_history = get_scan_history(guest_session_id="guest-session-b", db=test_db)
    assert [s["id"] for s in guest_b_history] == [scan_guest_b["id"]]

    user_b_history = get_scan_history(user_id=user_b["id"], db=test_db)
    assert [s["id"] for s in user_b_history] == [scan_user_b["id"]]


def test_save_feedback_and_missing_scan_validation(test_db: DatabaseManager):
    leaf_img = Image.new("RGB", (64, 64), color=(50, 120, 50))
    scan = save_scan(
        image=leaf_img,
        status="ok",
        predicted_class="Potato___Early_blight",
        confidence=0.81,
        db=test_db,
    )

    fb = save_feedback(
        scan_id=scan["id"],
        is_helpful=False,
        corrected_class="Potato___Late_blight",
        notes="Lesions look water-soaked on the leaf edge.",
        db=test_db,
    )
    assert fb["scan_id"] == scan["id"]
    assert fb["is_helpful"] is False
    assert fb["corrected_class"] == "Potato___Late_blight"

    with test_db.SessionLocal() as session:
        stored = session.get(Feedback, fb["id"])
        assert stored is not None
        assert stored.notes == "Lesions look water-soaked on the leaf edge."

    with pytest.raises(ValueError, match="Scan not found"):
        save_feedback(scan_id=99999, is_helpful=True, db=test_db)
