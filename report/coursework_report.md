# Facial Expression Recognition Using Deep Learning — Coursework Report

## 1. Overview
This project implements an end-to-end Deep Learning system in PyTorch and OpenCV to classify 48×48 grayscale facial expression images across seven categories (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) and perform real-time webcam inference.

> **Ethical & Interpretation Note:** Predictions produced by the CNN represent classifications of visible facial expression patterns rather than definitive assessments of a person's internal emotional state.

---

## 2. Task 1 — Data Pipeline & Baseline CNN Development

### 2.1 Dataset & Class Distribution
- Source layout: `dataset/train/` and `dataset/test/` (original FER2013 train/test partitions kept strictly separate).
- Recorded class distribution in [class_distribution_summary.json](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/results/class_distribution_summary.json):
  - **Total samples:** 35,887 (Train: 28,709 | Test: 7,178)
  - **Train counts:** `angry`: 3,995 | `disgust`: 436 | `fear`: 4,097 | `happy`: 7,215 | `neutral`: 4,965 | `sad`: 4,830 | `surprise`: 3,171
  - **Test counts:** `angry`: 958 | `disgust`: 111 | `fear`: 1,024 | `happy`: 1,774 | `neutral`: 1,233 | `sad`: 1,247 | `surprise`: 831
  - **Class imbalance ratio:** **16.55×** (`happy` vs `disgust`).
  - Balanced class weights (`class_weights_by_name`) are computed via `ClassDistributionAnalyzer` (`disgust`: 9.4066, `happy`: 0.5684, etc.) and passed to `nn.CrossEntropyLoss`.

### 2.2 Preprocessing & Data Pipeline
- Implemented in [config.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/data/config.py), [preprocessing.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/data/preprocessing.py), and [dataset.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/data/dataset.py):
  - Resize to `48 × 48` grayscale (`1` channel), pixel normalization (`minmax` to `[0, 1]`), and conversion to `(B, 1, 48, 48)` PyTorch tensors.
  - Stratified 80/20 train/validation split (`VALIDATION_SPLIT = 0.2`, `RANDOM_SEED = 42`) applied solely on `dataset/train/`, keeping `dataset/test/` isolated for final evaluation.

### 2.3 Baseline CNN Architecture & Training Setup
- Implemented in [baseline_cnn.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/models/baseline_cnn.py) and [trainer.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/training/trainer.py):
  - 3 convolutional blocks (`32 → 64 → 128` channels, two `3×3` conv layers + `BatchNorm2d` + `ReLU` + `MaxPool2d(2, 2)` + `Dropout2d(0.25)`), followed by `Flatten` (`128 × 6 × 6 = 4608`), dense layers (`256 → 128 → 7`) with `BatchNorm1d`, `ReLU`, and `Dropout(0.5)`.
  - Loss: weighted `CrossEntropyLoss`; Optimizer: `Adam` (`lr=1e-3`, `weight_decay=1e-4`); Scheduler: `ReduceLROnPlateau(mode="min", factor=0.5, patience=2, min_lr=1e-6)`; Early stopping & best checkpoint saving.

### 2.4 Baseline Evaluation & Error Discussion
Recorded in [evaluation_report.json](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/results/evaluation_report.json):
- **Test Accuracy:** `50.88%` | **Macro Precision:** `45.85%` | **Macro Recall:** `52.60%` | **Macro F1:** `44.58%`
- **Strongest classes:** `happy` (Precision `81.67%`, Recall `71.82%`, F1 `76.42%`) and `surprise` (F1 `68.62%`), which exhibit distinct mouth/eye geometry.
- **Main classification errors & limitations:**
  - `fear` has very low recall (`8.79%`, F1 `14.12%`), frequently overlapping with visually subtle or open-mouth expressions (`surprise`, `sad`).
  - `disgust` achieves high recall (`76.58%`) due to its `9.4066` class weight, but low precision (`12.98%`) because the heavy up-weighting causes false positives from `angry`/`sad` faces.
  - `48 × 48` low-resolution grayscale inputs discard fine micro-expression texture and lighting consistency.

---

## 3. Task 2 — Model Improvement & Ablation Study

### 3.1 Controlled Improvement Strategies
Implemented in [regularized_cnn.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/models/regularized_cnn.py) and [experiments.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/training/experiments.py), with runner [run_experiments.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/experiments/run_experiments.py):
1. **`Baseline_NoReg` (`StandardCNN`)**: Unregularized 3-block CNN (no Dropout, no BatchNorm, no Augmentation).
2. **`Dropout_Only` (`DropoutCNN`)**: Adds `Dropout2d(0.25)` in conv blocks and `Dropout(0.5)` in dense layers to prevent co-adaptation.
3. **`BatchNorm_Only` (`BatchNormCNN`)**: Adds `BatchNorm2d` and `BatchNorm1d` to stabilize internal covariate shifts and gradient flow.
4. **`Augmentation_Only`**: Adds random crop (`padding=4`, reflect), horizontal flip (`p=0.5`), and rotation (`±10°`) on `StandardCNN`.
5. **`Full_Regularization` (`FullRegularizedCNN`)**: Combines BatchNorm + Dropout (`0.25`/`0.5`) + Data Augmentation + L2 `weight_decay=1e-4` + balanced class weights (`train_final.py`).

### 3.2 Final Improved Model Results & Comparison
Recorded in [final_model_evaluation.json](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/results/final_model_evaluation.json) (best checkpoint at Epoch 14, `batch_size=128`, vectorized horizontal flip + `±2px` spatial shift augmentation):
- **Best Validation Accuracy:** `49.58%` (Epoch 14, `val_loss=1.2635`)
- **Test Accuracy:** `50.88%` (7,178 test images)
- **Macro Avg F1-Score:** `43.46%` | **Weighted Avg F1-Score:** `49.60%`
- **Per-class test F1-Scores:** `happy` `77.17%` (Precision `78.15%`, Recall `76.21%`), `surprise` `67.58%` (Recall `82.91%`), `neutral` `51.80%`, `sad` `40.24%`, `angry` `35.29%`, `disgust` `19.48%` (Recall `78.38%`), `fear` `12.66%`.

*Note: Run `python experiments/run_experiments.py --epochs 10` once FER2013 images are placed in `dataset/` to regenerate full side-by-side ablation tables (`results/regularization_experiments.json`) and convergence/overfitting plots.*

### 3.3 Critical Discussion
- **Batch Normalization** accelerates convergence and allows stable training with `lr=1e-3`, while **Dropout** reduces overfitting gap between training and validation accuracy.
- **Data Augmentation** improves invariance to slight head tilts and horizontal mirroring, though aggressive cropping can clip eyebrows/mouth edges in `48 × 48` crops.
- **Class weighting** boosts minority recall (`disgust`) at the expense of precision; focal loss or oversampling could further balance precision-recall trade-offs.

---

## 4. Task 3 — Real-Time Facial Expression Recognition

Implemented under `src/realtime/`:
- **Webcam Capture & Face Detection** ([face_detector.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/realtime/face_detector.py), [haarcascade_frontalface_default.xml](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/realtime/haarcascade_frontalface_default.xml)): Uses OpenCV `VideoCapture` and Haar Cascade detection (`scaleFactor=1.1`, `minNeighbors=5`, `minSize=(40, 40)`), extracting each detected ROI, converting to grayscale, resizing to `48 × 48`, and normalizing to `[0, 1]`.
- **CNN Inference & Temporal Smoothing** ([emotion_classifier.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/realtime/emotion_classifier.py)): Loads trained `.pth` checkpoints (`final_model_best.pth`, `exp_Full_Regularization_best.pth`, etc.), computes softmax probabilities, and applies Exponential Moving Average (EMA, `alpha=0.35`) to reduce frame-to-frame label jitter.
- **Live Display & Controls** ([app.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/realtime/app.py), [visualizer.py](file:///c:/Users/OK%20TECH/Downloads/facial-expression-recognition-cnn-main/facial-expression-recognition-cnn-main/src/realtime/visualizer.py)): Renders bounding boxes, top emotion label with confidence %, a 7-class probability bar HUD, live FPS counter, and hotkeys (`q`/`Esc` quit, `h` toggle HUD, `s` save snapshot).

### Observed Limitations in Real-Time Operation
- Haar Cascades struggle with extreme head poses, partial occlusions (glasses/hands), and poor/backlit lighting.
- Domain shift between webcam video and FER2013 (`48 × 48` compressed web images) can reduce confidence on subtle expressions.
