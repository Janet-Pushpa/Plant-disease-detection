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
| Local automated tests | 25 passed | `python -m pytest -q` passed in my local environment with the trained checkpoint present |

These are not field-performance estimates. Images in the split come from the same dataset source, and a random image-level split does not test generalization to new farms, cameras, or capture conditions. The small test support for some classes also makes their recall estimates less certain. The test suite checks code behavior; it is not an independent validation of agricultural accuracy.

## Limitations

- **Dataset shift:** PlantVillage images do not represent the full range of field backgrounds, lighting, camera quality, multiple leaves, or crop varieties. Performance may be lower on real field photos.
- **No true OOD detector:** Confidence and entropy thresholds can reject some uncertain results, but this is not a dedicated plant/leaf detector. An unsupported or non-plant image can still receive a confident known-class prediction.
- **Uncalibrated scores:** The displayed values are raw softmax scores. They have not been calibrated and should not be interpreted as a reliable probability that the diagnosis is correct.
- **Qualitative Grad-CAM:** The overlay highlights image regions associated with a class score; it is not proof of the model's reasoning or a lesion-severity measurement.
- **Not treatment advice:** The care guidance is general project content, not a substitute for an agronomist or local agricultural extension service.
- **Local persistence:** SQLite and uploaded images are stored on local disk by default. PostgreSQL can be selected with `DATABASE_URL`, but image storage remains local. This setup is not production-ready for stateless/serverless hosting without durable object storage and deployment-specific configuration.
- **Model weights are not in Git:** `artifacts/plant_disease_model.pth` is excluded by `.gitignore`. A fresh clone must train the model or obtain the checkpoint separately before real inference is available. The PlantVillage dataset is also not included in this repository.

## Setup and Run

Use Python 3.10 or newer. From the repository root:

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

To train the model, first place the PlantVillage dataset under `PlantVillage/`, with one class directory per disease and image files directly inside each class directory. Then run:

```bash
python -m src.ml.train --data-dir PlantVillage --artifacts-dir artifacts --epochs 5 --unfreeze-epochs 2
```

Training uses ImageNet-pretrained EfficientNetV2-S weights by default, so the first run may download weights and requires a compatible PyTorch environment. It writes the model checkpoint, class-name mapping, and evaluation metrics to `artifacts/`.

Start the app:

```bash
streamlit run app.py
```

Run the test suite:

```bash
python -m pytest -q
```

Some inference tests require the local trained checkpoint. Without it, those tests are skipped or the UI test uses a mock predictor; passing those tests without the checkpoint does not verify real model inference.

## Project Structure

```text
app.py                         Streamlit entry point
src/app.py                     App UI and scan workflows
src/ml/preprocessing.py        Shared image loading and transforms
src/ml/train.py                EfficientNetV2-S training and evaluation
src/ml/inference.py            Inference, quality gates, abstention, Grad-CAM
src/db/database.py             SQLAlchemy users, scans, feedback, and image persistence
artifacts/class_names.json     Tracked class-index mapping
artifacts/eval_metrics.json    Tracked evaluation metadata
artifacts/plant_disease_model.pth  Locally generated, ignored model checkpoint
tests/                         Unit and integration tests
requirements.txt               Python dependencies
```
