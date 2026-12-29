# EEG Sleep Stage Classification using CNN–BiGRU

**Five-Epoch Contextual Modelling with Subject-Independent Evaluation**

## Overview

This project implements a CNN–BiGRU deep learning model for classifying EEG signals into five sleep stages using the ISRUC-Sleep Cohort 3 dataset.

The model combines a shared CNN feature encoder with a Bidirectional Gated Recurrent Unit (BiGRU) to learn spatial features from multichannel EEG signals and temporal relationships across consecutive epochs.

A five-epoch context window is used to classify the centre epoch. Model evaluation follows a 10-fold Leave-One-Subject-Out (LOSO) protocol.

## Dataset

- **Dataset:** ISRUC-Sleep Cohort 3
- **Subjects:** 10
- **EEG channels:** 8
- **Sampling frequency:** 200 Hz
- **Epoch duration:** 30 seconds
- **Samples per channel per epoch:** 6,000
- **Total epochs:** 8,889
- **Classification classes:** 5

| Label | Sleep stage |
|---|---|
| 0 | Wake |
| 1 | N1 |
| 2 | N2 |
| 3 | N3 |
| 4 | REM |

### EEG Channels

1. LOC-A2
2. ROC-A1
3. F3-A2
4. C3-A2
5. O1-A2
6. F4-A1
7. C4-A1
8. O2-A1

## Methodology

### 1. EEG Preprocessing

The preprocessing pipeline includes:

- Fourth-order Butterworth band-pass filtering.
- Frequency range: 0.3–35 Hz.
- Zero-phase filtering using `sosfiltfilt`.
- Filtering continuous EEG signals before epoching.
- Per-channel normalization using training-subject statistics.

### 2. Five-Epoch Contextual Modelling

The model receives five consecutive EEG epochs:

- t−2
- t−1
- t (target)
- t+1
- t+2

Each epoch contains 30 seconds of EEG data. The total context window is 150 seconds.

The model predicts the sleep stage of the centre epoch.

### 3. CNN Feature Encoder

A shared CNN encoder extracts features independently from each epoch.

| Layer | Configuration |
|---|---|
| Input | 8 × 6000 |
| Conv1D-1 | 8 → 32, kernel 15, stride 5, padding 7 |
| BatchNorm + GELU + MaxPool | Pool size 2 |
| Conv1D-2 | 32 → 64, kernel 7, stride 2, padding 3 |
| BatchNorm + GELU + MaxPool | Pool size 2 |
| Conv1D-3 | 64 → 128, kernel 5, stride 2, padding 2 |
| BatchNorm + GELU | — |
| Adaptive Average Pooling | Output size 1 |
| Flatten | 128-dimensional feature vector |

The output is a 128-dimensional feature representation for each of the five epochs.

### 4. Bidirectional GRU

The five feature vectors are passed to a single-layer Bidirectional GRU.

| Parameter | Configuration |
|---|---|
| Input dimension | 128 |
| Hidden size per direction | 64 |
| Number of layers | 1 |
| Bidirectional | Yes |
| Sequence length | 5 |
| Output dimension | 128 |

The output corresponding to the centre epoch is selected for classification.

### 5. Classification Head

- Dropout probability: 0.30
- Linear layer: 128 → 5
- Output: Five sleep-stage logits

## Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss function | Class-weighted CrossEntropy |
| Batch size | 8 |
| Maximum epochs | 40 |
| Early stopping patience | 10 |
| LR scheduler | ReduceLROnPlateau |
| Scheduler factor | 0.5 |
| Scheduler patience | 3 |
| Gradient clipping | 1.0 |
| Checkpoint selection | Validation macro-F1 |

## Evaluation Protocol

The model is evaluated using **10-fold Leave-One-Subject-Out (LOSO)** cross-validation.

For each fold:

- 8 subjects are used for training.
- 1 subject is used for validation.
- 1 subject is held out for testing.

Normalization statistics are estimated using training subjects only.

This protocol evaluates generalization to subjects excluded from model training and validation.

## Experimental Results

The current best baseline is the original CNN–BiGRU model with early stopping patience of 10.

### Overall Performance

| Metric | Result |
|---|---:|
| Pooled Accuracy | 78.57% |
| Pooled Macro-F1 | 77.35% |
| Pooled Cohen's Kappa | 0.7257 |
| Mean-subject Accuracy | 78.55% |
| Mean-subject Macro-F1 | 75.42% |
| Mean-subject Cohen's Kappa | 0.7176 |

### Per-Stage F1-Score

| Sleep Stage | F1-Score |
|---|---:|
| Wake | 87.55% |
| N1 | 56.74% |
| N2 | 76.58% |
| N3 | 85.72% |
| REM | 80.14% |

N1 remains the most challenging sleep stage to classify.

## Repository Structure

```text
EEG-Sleep-Stage-Classification-CNN-BiGRU/
│
├── src/
│   ├── run_cnn_gru_loso.py
│   └── preprocess_cohort3.py
│
├── results/
│   ├── summary.json
│   ├── pooled_metrics.csv
│   ├── fold_metrics.csv
│   ├── per_stage_fold_metrics.csv
│   ├── cohort3_loso_manifest.csv
│   ├── confusion_matrix_counts.csv
│   ├── confusion_matrix_normalized.csv
│   ├── per_stage_metrics.csv
│   └── subject_wise_metrics.csv
│
└── figures/
    ├── 01_pooled_confusion_matrix_counts.png
    ├── 02_pooled_confusion_matrix_normalized.png
    ├── 03_per_stage_precision_recall_f1.png
    ├── 04_subject_wise_performance.png
    ├── 05_training_loss_curves.png
    └── 06_validation_macro_f1_curves.png
```

## Results and Visualizations

The `figures/` directory contains:

1. Pooled confusion matrix.
2. Row-normalized confusion matrix.
3. Per-stage precision, recall and F1-score.
4. Subject-wise performance across all ten test folds.
5. Training loss curves.
6. Validation macro-F1 curves.

The `results/` directory contains the corresponding evaluation metrics and fold-level results.

## Limitations and Future Work

- N1 classification remains the main performance bottleneck.
- Model performance varies across held-out subjects.
- The current BiGRU uses both preceding and following epochs, making the architecture non-causal and unsuitable for strictly real-time prediction without modification.
- Further work will investigate N1 classification errors and subject-level performance differences.
- Future architectural improvements will be evaluated using the same LOSO protocol.

## Reproducibility Note

The published source files retain their original experiment configuration and local paths. The original ISRUC dataset, preprocessing caches and model checkpoints are not included in this repository.

Running the scripts may therefore require adapting the local data and output paths and preparing the expected data files.

## Author

**G. Sriman Narayana**  
Roll No: 23BCS094

Course: Pattern Recognition & Machine Learning (EC8004)  
Course Instructor: Dr. Amit Vishwakarma

---

**Repository:** [EEG-Sleep-Stage-Classification-CNN-BiGRU](https://github.com/sriman-06/EEG-Sleep-Stage-Classification-CNN-BiGRU)
