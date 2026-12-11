# Plant Disease Detection System

## About This Project

This project is a Streamlit app that classifies plant leaf images into supported PlantVillage disease classes.
I built the app, training and inference pipeline, quality checks, Grad-CAM visualization, database layer, and tests as a solo project.
The model uses a fine-tuned PyTorch EfficientNetV2-S; scans can be saved with their predictions and optional user feedback.
I started with an HOG/PCA prototype and replaced it with a shared training/inference image-preprocessing pipeline.
The hardest problem was keeping that pipeline consistent and making poor-quality or uncertain predictions visible instead of silently forcing a label.
The current benchmark is from PlantVillage, not field photos, and the abstention logic is heuristic rather than validated OOD detection.
Next, I would evaluate on independently collected field images, calibrate the scores, and add a dedicated leaf detector.

## AI Tools Used

I used AI tools during development and review:

- **Claude (Anthropic), GitHub Copilot, and Gemini:** Assistance with building and refactoring code, including implementation suggestions for the model pipeline, Grad-CAM, database layer, and tests.
- **GitHub Copilot and Continue:** Code review, debugging, and bug-fix suggestions.
- **GitHub Copilot:** Explaining parts of the code and helping me learn how the project works.

I reviewed the suggestions, made the implementation decisions, and ran the tests. AI assistance is disclosed here; it does not replace the limitations and test results described below.

## What It Does

- Accepts JPG, JPEG, or PNG leaf images in a Streamlit interface.
- Applies shared EXIF correction, RGB conversion, resizing, and ImageNet normalization.
- Checks image dimensions, blur, brightness, and contrast before inference.
- Runs an EfficientNetV2-S classifier and can abstain when softmax confidence or normalized entropy crosses configured thresholds.
- Displays top predictions and a Grad-CAM overlay for accepted predictions.
- Stores scan history and optional feedback in SQLite by default, with PostgreSQL supported through `DATABASE_URL`.

## Measured Results

The tracked evaluation metadata is in [`artifacts/eval_metrics.json`](artifacts/eval_metrics.json). It reports a seeded, stratified, image-level split of 20,638 PlantVillage images across 15 classes: 70% training, 15% validation, and 15% test.

| Measure | Result | Context |
| --- | ---: | --- |
| Test accuracy | 97.997% | Held-out PlantVillage test split |
| Macro F1 | 97.958% | Unweighted mean across the 15 classes |
| Lowest per-class recall | 88.67% | Tomato Early Blight |
| Smallest test class | 23 images | Potato Healthy |
| Local automated tests | 30 passed | `python -m pytest -q` passed locally with the trained checkpoint present (weight HTTP download is mocked in unit tests) |

These are not field-performance estimates. Images in the split come from the same dataset source, and a random image-level split does not test generalization to new farms, cameras, or capture conditions. The small test support for some classes also makes their recall estimates less certain. The test suite checks code behavior; it is not an independent validation of agricultural accuracy.

## Limitations

- **Dataset shift:** PlantVillage images do not represent the full range of field backgrounds, lighting, camera quality, multiple leaves, or crop varieties. Performance may be lower on real field photos.
- **No true OOD detector:** Confidence and entropy thresholds can reject some uncertain results, but this is not a dedicated plant/leaf detector. An unsupported or non-plant image can still receive a confident known-class prediction.
- **Uncalibrated scores:** The displayed values are raw softmax scores. They have not been calibrated and should not be interpreted as a reliable probability that the diagnosis is correct.
- **Qualitative Grad-CAM:** The overlay highlights image regions associated with a class score; it is not proof of the model's reasoning or a lesion-severity measurement.
- **Not treatment advice:** The care guidance is general project content, not a substitute for an agronomist or local agricultural extension service.
- **Local persistence:** SQLite (`data/app.db`) and uploaded/Grad-CAM images (`uploads/`) are stored on local disk by default. Setting `DATABASE_URL` to a managed PostgreSQL database (e.g., Supabase or Neon) persists user accounts, scan metadata, and feedback across redeploys, while `uploads/` image files still reset on ephemeral container restarts unless external object storage is added.
- **Model weights are not in Git:** `artifacts/plant_disease_model.pth` (~81.7 MB) is excluded by `.gitignore`. On a clean clone, the app (or `python -m src.ml.weights`) downloads the release checkpoint and verifies its SHA-256 checksum automatically; if offline, you must supply the checkpoint or train locally from the PlantVillage dataset (also excluded from Git).

## Setup and Run

Use **Python 3.10–3.12** (tested on Python 3.12.4; PyTorch wheels for newer Python versions may not be available on all platforms). From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(Optional GPU note: On Windows with an NVIDIA GPU, install CUDA-enabled PyTorch wheels first, e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`.)*

### Obtaining Model Weights (Clean Clone)

`artifacts/plant_disease_model.pth` is not tracked in Git. On first launch, `app.py` checks `artifacts/plant_disease_model.pth` and downloads + verifies it automatically if missing. You can also pre-fetch and verify it explicitly:

```bash
python -m src.ml.weights
```

Environment variables (with defaults pointing to the public GitHub Release):
- `MODEL_WEIGHTS_URL`: HTTPS URL for `plant_disease_model.pth` (default: `https://github.com/Janet-Pushpa/Plant-disease-detection/releases/download/v1.0%2C0/plant_disease_model.pth`)
- `MODEL_WEIGHTS_SHA256`: Expected 64-char SHA-256 hex digest (default: `1f899b269c3138cf05373d5f4e49d53822bb61a34ca990b6104e3b5b6581b459`)

### Training Locally (Optional / If Rebuilding Weights)

Place the PlantVillage dataset under `PlantVillage/` with one subdirectory per disease class and image files directly inside each class folder, then run:

```bash
python -m src.ml.train --data-dir PlantVillage --artifacts-dir artifacts --epochs 5 --unfreeze-epochs 2
```

Training uses ImageNet-pretrained EfficientNetV2-S weights by default, so the first run may download backbone weights and requires a compatible PyTorch environment. It writes `plant_disease_model.pth`, `class_names.json`, and `eval_metrics.json` to `artifacts/`.

### Launch & Test Commands

Start the app (accepts JPEG/PNG uploads up to 10 MB validated by file content):

```bash
streamlit run app.py
```

Run the test suite:

```bash
python -m pytest -q
```

Some inference tests require `artifacts/plant_disease_model.pth`. Without it, `tests/test_inference.py` skips real-checkpoint tests and `tests/test_app.py` falls back to `_MockPredictor`; passing tests without the checkpoint present does not verify real model inference.

## Deployment Notes

- **Why Vercel is not supported as-is:** Streamlit relies on a stateful long-lived Python/Tornado WebSocket server, and PyTorch + torchvision exceed Vercel serverless bundle and timeout limits. Deploying on Vercel would require splitting the app into a static frontend plus a separate hosted Python inference API (outside this repository's scope).
- **Recommended hosting target (Streamlit Community Cloud):** Native support for `streamlit run app.py`.
  - **Main file path:** `app.py`
  - **Python version:** `3.12`
  - **Optional Secrets / Environment Variables:**
    - `DATABASE_URL` (e.g. Supabase or Neon PostgreSQL connection string for durable user/scan/feedback metadata)
    - `MODEL_WEIGHTS_URL` and `MODEL_WEIGHTS_SHA256` (defaults already point to the verified GitHub Release asset)
  - **Storage caveat:** Streamlit Community Cloud containers have ephemeral local filesystems. Without `DATABASE_URL`, SQLite resets on redeploy; even with `DATABASE_URL`, image thumbnails saved to `uploads/` do not persist across container restarts unless external object storage is added.

## Project Structure

```text
app.py                         Streamlit entry point
.streamlit/config.toml         Streamlit server settings (10 MB upload cap, headless)
src/app.py                     App UI and scan workflows
src/ml/preprocessing.py        Shared image loading and transforms
src/ml/weights.py              Model weight download and SHA-256 verification
src/ml/train.py                EfficientNetV2-S training and evaluation
src/ml/inference.py            Inference, upload/quality gates, abstention, Grad-CAM
src/db/database.py             SQLAlchemy users, scans, feedback, and image persistence
artifacts/class_names.json     Tracked class-index mapping
artifacts/eval_metrics.json    Tracked evaluation metadata
artifacts/plant_disease_model.pth  Locally generated/downloaded, ignored model checkpoint
tests/                         Unit and integration tests
requirements.txt               Python dependencies
```
