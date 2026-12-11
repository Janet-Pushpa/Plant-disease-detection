"""Streamlit web application for Plant Disease Identification & Explainability."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import uuid

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from src.db.database import (
    DatabaseManager,
    create_user,
    get_scan_history,
    save_feedback,
    save_scan,
    verify_user,
)
from src.ml.inference import (
    ABSTAIN_LABEL,
    DEFAULT_MODEL_PATH,
    MAX_UPLOAD_BYTES,
    PlantDiseasePredictor,
    PredictionResult,
    validate_image_source,
)
from src.ml.weights import ensure_model_weights

ARTIFACTS_DIR = _PROJECT_ROOT / "artifacts"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"
CLASS_NAMES_PATH = ARTIFACTS_DIR / "class_names.json"

st.set_page_config(
    page_title="Plant Disease Identifier",
    page_icon=":herb:",
    layout="wide",
)


@st.cache_resource
def get_database() -> DatabaseManager:
    """Initialize and cache the SQLAlchemy DatabaseManager."""
    return DatabaseManager()


@st.cache_resource
def get_predictor() -> PlantDiseasePredictor:
    """Ensure verified model weights are present, then load and cache the predictor."""
    if not DEFAULT_MODEL_PATH.is_file():
        ensure_model_weights(DEFAULT_MODEL_PATH)
    return PlantDiseasePredictor()


def _describe_persistence(db: DatabaseManager) -> str:
    """Return an honest summary of database and uploaded-image persistence."""
    if db.database_url.startswith("sqlite"):
        return (
            "Storage: Local SQLite (`data/app.db`) + local `uploads/`. "
            "Data stays on this machine locally, but resets across redeploys on ephemeral cloud hosts."
        )
    return (
        "Storage: Configured external `DATABASE_URL` for users/scans/feedback + local `uploads/` "
        "for thumbnails (thumbnails reset across container restarts without external object storage)."
    )


def load_eval_metrics(metrics_path: Path = EVAL_METRICS_PATH) -> Optional[Dict[str, Any]]:
    """Load real evaluation metrics from artifacts/eval_metrics.json."""
    if not metrics_path.is_file():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_class_names(class_names_path: Path = CLASS_NAMES_PATH) -> List[str]:
    """Load ordered class labels from artifacts/class_names.json."""
    if not class_names_path.is_file():
        return []
    try:
        data = json.loads(class_names_path.read_text(encoding="utf-8"))
        return [str(item) for item in data] if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def format_class_label(label: Optional[str]) -> str:
    """Convert raw PlantVillage folder labels into human-readable titles."""
    if not label:
        return "N/A"
    if label == ABSTAIN_LABEL:
        return label
    return label.replace("___", " — ").replace("__", " ").replace("_", " ").strip()


def plot_top_k_chart(probabilities: Dict[str, float], top_n: int = 3) -> go.Figure:
    """Create a horizontal bar chart of softmax top-k probabilities."""
    items = list(probabilities.items())[:top_n]
    labels = [format_class_label(k) for k, _ in items][::-1]
    values = [v for _, v in items][::-1]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color="#2e7d32",
                text=[f"{v:.1%}" for v in values],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=f"Top-{len(items)} Softmax Class Probabilities",
        xaxis_title="Softmax Probability",
        xaxis=dict(range=[0, 1], tickformat=".0%"),
        yaxis_title="",
        height=260,
        margin=dict(l=10, r=20, t=40, b=30),
    )
    return fig


def get_disease_guidance(disease_name: str) -> Dict[str, List[str]]:
    """Return actionable care guidance keyed by disease condition keywords."""
    lower = disease_name.lower()
    if "healthy" in lower:
        return {
            "Observations": [
                "No visible disease lesions detected on the leaf surface.",
            ],
            "Preventive Care": [
                "Maintain consistent root-zone watering and good air circulation.",
                "Inspect foliage periodically to catch early stress or pest signs.",
            ],
        }
    if "early_blight" in lower:
        return {
            "Likely Cause": ["Alternaria fungus (favored by warm, humid weather)."],
            "Recommended Actions": [
                "Prune and dispose of heavily spotted lower leaves.",
                "Avoid overhead watering and ensure adequate plant spacing.",
                "Consider copper or labeled protective fungicides if spread continues.",
            ],
        }
    if "late_blight" in lower:
        return {
            "Likely Cause": ["Phytophthora infestans oomycete (spreads rapidly in cool, wet conditions)."],
            "Recommended Actions": [
                "Isolate and remove severely infected foliage immediately (do not compost).",
                "Improve airflow and avoid wetting leaves late in the day.",
                "Consult local extension guidance for targeted blight fungicides.",
            ],
        }
    if "bacterial_spot" in lower:
        return {
            "Likely Cause": ["Xanthomonas bacterial infection spread by splashing water or handling."],
            "Recommended Actions": [
                "Avoid working around wet plants to reduce spread.",
                "Remove symptomatic leaves and sanitize pruning tools.",
                "Use drip irrigation and disease-free seed/transplants next cycle.",
            ],
        }
    return {
        "General Guidance": [
            "Isolate symptomatic leaves and avoid overhead irrigation.",
            "Monitor nearby plants and consult a local agronomy guide for targeted treatment.",
        ]
    }


def _clear_active_scan_state() -> None:
    """Clear active prediction state when switching user/guest sessions."""
    st.session_state.active_result = None
    st.session_state.active_scan = None
    st.session_state.active_image = None
    st.session_state.feedback_saved_for = None


def _render_sidebar(db: DatabaseManager) -> Tuple[float, float]:
    """Render account controls and abstention gate sliders in the sidebar."""
    with st.sidebar:
        st.header("Settings & Account")
        confidence_threshold = st.slider(
            "Uncertainty / Abstention Confidence Threshold",
            min_value=0.0,
            max_value=0.95,
            value=0.65,
            step=0.05,
            help=(
                "Uncertainty/abstention heuristic: predictions below this top-1 softmax "
                "probability return an 'abstain' warning."
            ),
        )
        entropy_threshold = st.slider(
            "Uncertainty / Abstention Max Entropy",
            min_value=0.10,
            max_value=1.00,
            value=0.85,
            step=0.05,
            help=(
                "Uncertainty/abstention heuristic: normalized Shannon entropy above this "
                "threshold returns an 'abstain' warning."
            ),
        )

        st.divider()
        user = st.session_state.get("user")
        if user:
            st.success(f"Signed in as **{user['username']}**")
            if st.button("Logout", use_container_width=True):
                st.session_state.user = None
                _clear_active_scan_state()
                st.rerun()
        else:
            st.caption("Using **Guest Mode** (history is scoped to this browser session).")
            auth_tab_login, auth_tab_reg = st.tabs(["Login", "Register"])

            with auth_tab_login:
                with st.form("sidebar_login_form"):
                    username = st.text_input("Username")
                    password = st.text_input("Password", type="password")
                    if st.form_submit_button("Login", use_container_width=True):
                        verified = verify_user(username, password, db=db)
                        if verified:
                            st.session_state.user = verified
                            _clear_active_scan_state()
                            st.toast(f"Welcome back, {verified['username']}!")
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")

            with auth_tab_reg:
                with st.form("sidebar_register_form"):
                    new_user = st.text_input("New Username")
                    new_pass = st.text_input("New Password", type="password")
                    if st.form_submit_button("Create Account", use_container_width=True):
                        try:
                            created = create_user(new_user, new_pass, db=db)
                            if created:
                                st.success("Account created! You can now log in.")
                            else:
                                st.error("Username already exists.")
                        except ValueError as exc:
                            st.error(str(exc))

        st.divider()
        st.caption(_describe_persistence(db))

    return confidence_threshold, entropy_threshold


def _render_feedback_section(
    db: DatabaseManager,
    scan_id: int,
    class_names: List[str],
) -> None:
    """Render feedback buttons + optional disease correction wired to save_feedback()."""
    st.divider()
    st.subheader("Feedback Loop")
    st.write("Was this prediction helpful?")

    correction_options = ["(None — prediction is fine / unsure)"] + class_names
    selected_correction = st.selectbox(
        "Suggest correct disease (optional)",
        options=correction_options,
        format_func=lambda x: x if x.startswith("(") else format_class_label(x),
        key=f"correction_select_{scan_id}",
    )
    notes = st.text_input(
        "Additional notes (optional)",
        key=f"feedback_notes_{scan_id}",
        placeholder="e.g., leaf edge glare or different crop species",
    )

    corrected_val = None if selected_correction.startswith("(") else selected_correction

    col_yes, col_no = st.columns(2)
    with col_yes:
        if st.button("👍 Yes, Helpful", key=f"fb_yes_{scan_id}", use_container_width=True):
            save_feedback(
                scan_id=scan_id,
                is_helpful=True,
                corrected_class=corrected_val,
                notes=notes.strip() or None,
                db=db,
            )
            st.session_state.feedback_saved_for = scan_id
            st.toast("Feedback saved — thank you!")
    with col_no:
        if st.button("👎 No, Not Helpful", key=f"fb_no_{scan_id}", use_container_width=True):
            save_feedback(
                scan_id=scan_id,
                is_helpful=False,
                corrected_class=corrected_val,
                notes=notes.strip() or None,
                db=db,
            )
            st.session_state.feedback_saved_for = scan_id
            st.toast("Feedback recorded — thank you for helping improve the model!")

    if st.session_state.get("feedback_saved_for") == scan_id:
        st.success("Your feedback for this scan has been saved to the database.")


def _render_prediction_tab(
    db: DatabaseManager,
    predictor: Optional[PlantDiseasePredictor],
    predictor_error: Optional[str],
    confidence_threshold: float,
    entropy_threshold: float,
    model_version: str,
) -> None:
    """Render image upload, quality/abstention gating, Grad-CAM, and feedback."""
    st.subheader("Upload a Leaf Image for Diagnosis")

    if predictor is None:
        st.error(
            f"Model weights could not be loaded: {predictor_error}\n\n"
            "On a clean clone, either:\n"
            "1. Run `python -m src.ml.weights` (uses `MODEL_WEIGHTS_URL` and verifies `MODEL_WEIGHTS_SHA256`), or\n"
            "2. Place the PlantVillage dataset under `PlantVillage/` and train locally with "
            "`python -m src.ml.train --epochs 5 --unfreeze-epochs 2`."
        )
        return

    uploaded_file = st.file_uploader(
        f"Choose a plant leaf image (JPEG or PNG, max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        file_signature = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("last_file_sig") != file_signature:
            st.session_state.last_file_sig = file_signature
            st.session_state.active_result = None
            st.session_state.active_scan = None
            st.session_state.active_image = None
            st.session_state.feedback_saved_for = None

        if st.button("Analyze Leaf", type="primary"):
            with st.spinner("Validating file, running quality checks, inference, and Grad-CAM..."):
                active_entropy_threshold = None if entropy_threshold >= 1.0 else entropy_threshold
                uploaded_file.seek(0)
                result = predictor.predict(
                    uploaded_file,
                    confidence_threshold=confidence_threshold,
                    entropy_threshold=active_entropy_threshold,
                )

                display_image: Optional[Image.Image] = None
                try:
                    uploaded_file.seek(0)
                    display_image = validate_image_source(
                        uploaded_file, max_file_bytes=predictor.max_file_bytes
                    )
                except Exception:
                    display_image = None

                scan_record: Optional[Dict[str, Any]] = None
                if display_image is not None:
                    user = st.session_state.get("user")
                    scan_record = save_scan(
                        image=display_image,
                        gradcam_image=result.gradcam_image,
                        status=result.status,
                        user_id=user["id"] if user else None,
                        session_id=None if user else st.session_state.guest_session_id,
                        model_version=model_version,
                        predicted_class=result.predicted_class,
                        confidence=result.confidence,
                        top_k=result.top_k,
                        latency_ms=result.latency_ms,
                        db=db,
                    )

                st.session_state.active_result = result
                st.session_state.active_scan = scan_record
                st.session_state.active_image = display_image
                st.session_state.feedback_saved_for = None

    result: Optional[PredictionResult] = st.session_state.get("active_result")
    scan_record: Optional[Dict[str, Any]] = st.session_state.get("active_scan")
    preview_img: Optional[Image.Image] = st.session_state.get("active_image")

    if result is None:
        if uploaded_file is not None:
            try:
                uploaded_file.seek(0)
                st.image(
                    validate_image_source(uploaded_file, max_file_bytes=predictor.max_file_bytes),
                    caption="Uploaded Image Preview",
                    width=360,
                )
            except Exception as exc:
                st.error(f"Uploaded file could not be validated: {exc}")
        return

    if result.status == "retake":
        st.warning(
            f"**Image Quality Check Failed — Please Retake**\n\n"
            f"{result.retake_reason or 'The uploaded image did not pass quality checks.'}"
        )
        m1, m2 = st.columns(2)
        m1.metric("Gate Status", "RETAKE")
        m2.metric("Latency", f"{result.latency_ms:.1f} ms")
        if preview_img is not None:
            st.image(preview_img, caption="Rejected Image", width=340)
        return

    if result.status == "abstain":
        st.warning(
            f"**{ABSTAIN_LABEL}**\n\n"
            f"Triggered by the uncertainty/abstention heuristic "
            f"(top-1 softmax probability {result.confidence:.1%}; configured confidence "
            f"threshold {confidence_threshold:.0%}, max entropy {entropy_threshold:.2f}). "
            "Please upload a clearer, closer photo of a single plant leaf or verify that "
            "this crop/disease is supported."
        )
        col_img, col_meta = st.columns([1, 1])
        with col_img:
            if preview_img is not None:
                st.image(preview_img, caption="Uploaded Image", use_container_width=True)
        with col_meta:
            m1, m2 = st.columns(2)
            m1.metric("Top-1 Confidence", f"{result.confidence:.1%}")
            m2.metric("Latency", f"{result.latency_ms:.1f} ms")
            if result.top_k:
                st.plotly_chart(plot_top_k_chart(result.top_k, top_n=3), use_container_width=True)

        if scan_record is not None:
            _render_feedback_section(db, scan_record["id"], predictor.class_names)
        return

    # status == "ok"
    st.success(f"Predicted Diagnosis: **{format_class_label(result.predicted_class)}**")
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Predicted Class", format_class_label(result.predicted_class))
    kpi2.metric("Confidence", f"{result.confidence:.1%}")
    kpi3.metric("Latency", f"{result.latency_ms:.1f} ms")

    col_orig, col_cam = st.columns(2)
    with col_orig:
        if preview_img is not None:
            st.image(preview_img, caption="Uploaded Leaf Image", use_container_width=True)
    with col_cam:
        if result.gradcam_image is not None:
            st.image(
                result.gradcam_image,
                caption="Grad-CAM Attention Overlay (regions driving prediction)",
                use_container_width=True,
            )

    if result.top_k:
        st.plotly_chart(plot_top_k_chart(result.top_k, top_n=3), use_container_width=True)

    if result.predicted_class:
        with st.expander("Disease Information & Care Guidance", expanded=False):
            guidance = get_disease_guidance(result.predicted_class)
            for heading, bullets in guidance.items():
                st.markdown(f"**{heading}**")
                for bullet in bullets:
                    st.write(f"• {bullet}")

    if scan_record is not None:
        _render_feedback_section(db, scan_record["id"], predictor.class_names)


def _render_history_tab(db: DatabaseManager) -> None:
    """Render persisted scans scoped to the signed-in user or guest session."""
    st.subheader("Scan History")
    st.caption(_describe_persistence(db))
    user = st.session_state.get("user")
    if user:
        st.caption(f"Showing saved scans for **{user['username']}**")
    else:
        st.caption("Showing scans from your current **Guest Session** only")

    col_sort, col_order = st.columns(2)
    sort_by = col_sort.selectbox("Sort by", ["created_at", "confidence", "latency_ms"])
    sort_order = col_order.selectbox("Order", ["Newest First", "Oldest First"])

    scans = get_scan_history(
        user_id=user["id"] if user else None,
        guest_session_id=None if user else st.session_state.guest_session_id,
        sort_by=sort_by,
        descending=(sort_order == "Newest First"),
        limit=50,
        db=db,
    )

    if not scans:
        st.info("No scans recorded yet. Upload a leaf image in the Predict tab to get started.")
        return

    for scan in scans:
        with st.container(border=True):
            c_thumb, c_cam, c_details = st.columns([1, 1, 3])
            with c_thumb:
                img_path = Path(scan["image_path"])
                if img_path.is_file():
                    st.image(str(img_path), caption="Input", use_container_width=True)
                else:
                    st.caption("Image file unavailable")

            with c_cam:
                cam_path = Path(scan["gradcam_path"]) if scan.get("gradcam_path") else None
                if cam_path and cam_path.is_file():
                    st.image(str(cam_path), caption="Grad-CAM", use_container_width=True)
                else:
                    st.caption("No Grad-CAM")

            with c_details:
                status_str = scan["status"].upper()
                pred_label = format_class_label(scan.get("predicted_class"))
                st.markdown(f"**Scan #{scan['id']}** — Status: `{status_str}`")
                st.write(f"**Prediction:** {pred_label}")
                st.write(
                    f"**Confidence:** {scan['confidence']:.1%} | "
                    f"**Latency:** {scan['latency_ms']:.1f} ms | "
                    f"**Model:** `{scan['model_version']}`"
                )
                st.caption(f"Timestamp: {scan['created_at']}")

                fb = scan.get("feedback")
                if fb is None:
                    st.caption("Feedback: Pending (not submitted)")
                elif fb["is_helpful"]:
                    corr = (
                        f" | Suggested: {format_class_label(fb['corrected_class'])}"
                        if fb.get("corrected_class")
                        else ""
                    )
                    st.success(f"Feedback: Helpful{corr}")
                else:
                    corr = (
                        f" | Suggested: {format_class_label(fb['corrected_class'])}"
                        if fb.get("corrected_class")
                        else ""
                    )
                    notes = f" — \"{fb['notes']}\"" if fb.get("notes") else ""
                    st.warning(f"Feedback: Not Helpful{corr}{notes}")


def _render_performance_tab() -> None:
    """Load and render real evaluation metrics from artifacts/eval_metrics.json."""
    st.subheader("Model Performance & Evaluation Metrics")
    metrics = load_eval_metrics()
    if not metrics:
        st.warning(
            "Evaluation metrics file not found at `artifacts/eval_metrics.json`. "
            "Run `python -m src.ml.train` to generate real evaluation metrics."
        )
        return

    splits = metrics.get("splits", {})
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test Accuracy", f"{metrics.get('overall_accuracy', 0.0):.2%}")
    k2.metric("Macro F1", f"{metrics.get('macro_f1', 0.0):.2%}")
    k3.metric("Test Loss", f"{metrics.get('test_loss', 0.0):.4f}")
    k4.metric("Total Dataset Samples", f"{splits.get('total', 0):,}")

    st.caption(
        f"Architecture: `{metrics.get('architecture', 'unknown')}` | "
        f"Device: `{metrics.get('device', 'unknown')}` | "
        f"Splits (train/val/test): {splits.get('train', 0)}/{splits.get('val', 0)}/{splits.get('test', 0)} | "
        f"Evaluated: {metrics.get('evaluated_at', 'unknown')}"
    )

    history = metrics.get("training_history", {})
    if history.get("train_accuracy") or history.get("val_accuracy"):
        col_acc, col_loss = st.columns(2)
        with col_acc:
            fig_acc = go.Figure()
            if history.get("train_accuracy"):
                fig_acc.add_trace(go.Scatter(y=history["train_accuracy"], mode="lines+markers", name="Train Accuracy"))
            if history.get("val_accuracy"):
                fig_acc.add_trace(go.Scatter(y=history["val_accuracy"], mode="lines+markers", name="Val Accuracy"))
            fig_acc.update_layout(title="Accuracy History", xaxis_title="Epoch", yaxis_title="Accuracy")
            st.plotly_chart(fig_acc, use_container_width=True)

        with col_loss:
            fig_loss = go.Figure()
            if history.get("train_loss"):
                fig_loss.add_trace(go.Scatter(y=history["train_loss"], mode="lines+markers", name="Train Loss"))
            if history.get("val_loss"):
                fig_loss.add_trace(go.Scatter(y=history["val_loss"], mode="lines+markers", name="Val Loss"))
            fig_loss.update_layout(title="Loss History", xaxis_title="Epoch", yaxis_title="Loss")
            st.plotly_chart(fig_loss, use_container_width=True)

    per_class_recall = metrics.get("per_class_recall", {})
    class_counts = metrics.get("class_counts", {})
    if per_class_recall:
        rows = [
            {
                "Class": format_class_label(cls_name),
                "Raw Label": cls_name,
                "Test Recall": recall,
                "Samples": class_counts.get(cls_name, 0),
            }
            for cls_name, recall in per_class_recall.items()
        ]
        df_recall = pd.DataFrame(rows)
        st.markdown("#### Per-Class Test Recall")
        st.dataframe(
            df_recall.assign(**{"Test Recall": df_recall["Test Recall"].map(lambda x: f"{x:.2%}")}),
            use_container_width=True,
            hide_index=True,
        )

    cm = metrics.get("confusion_matrix")
    class_names = load_class_names() or list(per_class_recall.keys())
    if cm and class_names and len(cm) == len(class_names):
        short_labels = [format_class_label(name) for name in class_names]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=short_labels,
                y=short_labels,
                colorscale="Greens",
            )
        )
        fig_cm.update_layout(
            title="Test Set Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=550,
        )
        st.plotly_chart(fig_cm, use_container_width=True)


def main() -> None:
    """Render the Plant Disease Identification Streamlit application."""
    if "user" not in st.session_state:
        st.session_state.user = None
    if "guest_session_id" not in st.session_state:
        st.session_state.guest_session_id = uuid.uuid4().hex

    db = get_database()
    confidence_threshold, entropy_threshold = _render_sidebar(db)

    predictor: Optional[PlantDiseasePredictor] = None
    predictor_error: Optional[str] = None
    try:
        predictor = get_predictor()
    except Exception as exc:
        predictor_error = str(exc)

    metrics = load_eval_metrics()
    model_version = (
        f"{metrics.get('architecture', 'efficientnet_v2_s')}@{metrics.get('evaluated_at', 'local')}"
        if metrics
        else "efficientnet_v2_s"
    )

    st.title("Plant Disease Identification & Explainability")
    st.caption(
        "Upload a plant leaf photo for automated quality gating, EfficientNetV2-S diagnosis, "
        "Grad-CAM visual explanation, and feedback collection."
    )

    tab_predict, tab_history, tab_perf = st.tabs(
        ["🔬 Predict & Explain", "🕒 Scan History", "📊 Model Performance"]
    )

    with tab_predict:
        _render_prediction_tab(
            db=db,
            predictor=predictor,
            predictor_error=predictor_error,
            confidence_threshold=confidence_threshold,
            entropy_threshold=entropy_threshold,
            model_version=model_version,
        )

    with tab_history:
        _render_history_tab(db=db)

    with tab_perf:
        _render_performance_tab()


if __name__ == "__main__":
    main()
