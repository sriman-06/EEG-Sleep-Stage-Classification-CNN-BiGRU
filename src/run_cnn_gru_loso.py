from pathlib import Path
import json
import random
import gc

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    classification_report, confusion_matrix
)

ROOT = Path(r"D:\sleep")
CACHE = ROOT / "preprocessed_npy_cache"
MANIFEST_PATH = ROOT / "cohort3_loso_manifest.csv"
OUT = ROOT / "cnn_gru_loso_v1"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
CONTEXT = 5
RADIUS = CONTEXT // 2
PATIENCE_VALUES = [5, 10]
STAGES = ["Wake", "N1", "N2", "N3", "REM"]
LABELS = np.arange(5)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_subject(sid):
    X = np.load(CACHE / f"subject_{sid:02d}_X.npy", mmap_mode="r")
    y = np.load(CACHE / f"subject_{sid:02d}_y.npy", mmap_mode="r")
    return X, y

def calculate_normalization(train_sids):
    total_sum = np.zeros(8, dtype=np.float64)
    total_sq = np.zeros(8, dtype=np.float64)
    count = 0

    for sid in train_sids:
        X, _ = load_subject(sid)
        total_sum += np.sum(X, axis=(0, 2), dtype=np.float64)
        total_sq += np.sum(
            np.square(X, dtype=np.float64), axis=(0, 2), dtype=np.float64
        )
        count += X.shape[0] * X.shape[2]

    mean = total_sum / count
    var = np.maximum(total_sq / count - mean**2, 1e-12)
    std = np.sqrt(var)
    std[std < 1e-6] = 1.0
    return mean, std

def calculate_class_weights(train_sids):
    counts = np.zeros(5, dtype=np.int64)
    for sid in train_sids:
        _, y = load_subject(sid)
        counts += np.bincount(np.asarray(y), minlength=5)

    if np.any(counts == 0):
        raise ValueError(f"Training split missing class: {counts}")

    weights = counts.sum() / (5.0 * counts.astype(np.float64))
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32), counts

class WindowDataset(Dataset):
    def __init__(self, subject_ids, mean, std):
        self.subject_ids = list(subject_ids)
        self.arrays = {}
        self.labels = {}
        self.index = []
        self.mean = mean.astype(np.float32).reshape(8, 1)
        self.std = std.astype(np.float32).reshape(8, 1)

        for sid in self.subject_ids:
            X, y = load_subject(sid)
            self.arrays[sid] = X
            self.labels[sid] = y
            self.index.extend((sid, i) for i in range(len(y)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sid, center = self.index[idx]
        X = self.arrays[sid]
        y = self.labels[sid]
        n = len(y)

        # Clamp indices within this subject: no cross-subject windows.
        indices = [
            min(max(center + offset, 0), n - 1)
            for offset in range(-RADIUS, RADIUS + 1)
        ]

        # Shape: context x channels x samples
        window = np.stack([
            np.array(X[j], dtype=np.float32, copy=True)
            for j in indices
        ])

        window -= self.mean[None, :, :]
        window /= self.std[None, :, :]

        return torch.from_numpy(window), int(y[center])

class CNNGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(8, 32, kernel_size=15, stride=5, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.30)
        self.classifier = nn.Linear(128, 5)

    def forward(self, x):
        # x: batch x context x channels x samples
        b, t, c, length = x.shape
        x = x.reshape(b * t, c, length)
        features = self.encoder(x).reshape(b, t, 128)
        sequence, _ = self.gru(features)
        center_features = sequence[:, RADIUS, :]
        return self.classifier(self.dropout(center_features))

def evaluate(model, loader, criterion=None):
    model.eval()
    ys, ps = [], []
    total_loss, total_n = 0.0, 0

    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            logits = model(xb)

            if criterion is not None:
                loss = criterion(logits, yb)
                total_loss += loss.item() * len(yb)
                total_n += len(yb)

            ps.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            ys.extend(yb.cpu().numpy().tolist())

    result = {
        "accuracy": float(accuracy_score(ys, ps)),
        "macro_f1": float(f1_score(
            ys, ps, labels=LABELS, average="macro", zero_division=0
        )),
        "kappa": float(cohen_kappa_score(ys, ps)),
    }
    if criterion is not None:
        result["loss"] = total_loss / max(total_n, 1)

    return result, np.asarray(ys), np.asarray(ps)

def main():
    seed_everything(SEED)
    manifest = pd.read_csv(MANIFEST_PATH)
    if len(manifest) != 10:
        raise ValueError("Expected ten LOSO folds")

    print("CNN-GRU SLEEP STAGING — LOSO")
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Context:", CONTEXT, "epochs; target is centre epoch")
    print("Patience settings:", PATIENCE_VALUES)
    print("Output:", OUT)

    for patience in PATIENCE_VALUES:
        arm = OUT / f"patience_{patience}"
        arm.mkdir(parents=True, exist_ok=True)
        fold_rows = []
        stage_rows = []
        pooled_y, pooled_p = [], []

        print("\n" + "=" * 72)
        print(f"STARTING PATIENCE = {patience}")

        for _, fold in manifest.sort_values("fold").iterrows():
            fold_id = int(fold["fold"])
            test_sid = int(fold["test_subject"])
            val_sid = int(fold["validation_subject"])
            train_sids = [
                int(s) for s in str(fold["train_subjects"]).split(";")
            ]

            if (len(train_sids) != 8 or test_sid in train_sids
                    or val_sid in train_sids or test_sid == val_sid):
                raise ValueError(f"Invalid split in fold {fold_id}")

            seed = SEED + fold_id
            seed_everything(seed)

            mean, std = calculate_normalization(train_sids)
            class_weights, train_counts = calculate_class_weights(train_sids)

            train_ds = WindowDataset(train_sids, mean, std)
            val_ds = WindowDataset([val_sid], mean, std)
            test_ds = WindowDataset([test_sid], mean, std)

            generator = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(
                train_ds, batch_size=BATCH_SIZE, shuffle=True,
                num_workers=NUM_WORKERS,
                pin_memory=(DEVICE.type == "cuda"), generator=generator
            )
            val_loader = DataLoader(
                val_ds, batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
            )
            test_loader = DataLoader(
                test_ds, batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
            )

            model = CNNGRU().to(DEVICE)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
            )
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3
            )

            best_f1 = -1.0
            best_epoch = 0
            stale = 0
            history = []
            ckpt_path = arm / f"fold_{fold_id:02d}_best.pt"

            print(
                f"\nFold {fold_id}/10 | train subjects={train_sids} "
                f"| validation={val_sid} | test={test_sid}"
            )
            print(
                f"Train windows: {len(train_ds)} | "
                f"Validation: {len(val_ds)} | Test: {len(test_ds)}"
            )

            for epoch in range(1, EPOCHS + 1):
                model.train()
                running_loss, n_seen = 0.0, 0

                for xb, yb in train_loader:
                    xb = xb.to(DEVICE, non_blocking=True)
                    yb = yb.to(DEVICE, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=1.0
                    )
                    optimizer.step()

                    running_loss += loss.item() * len(yb)
                    n_seen += len(yb)

                val_metrics, _, _ = evaluate(model, val_loader, criterion)
                scheduler.step(val_metrics["macro_f1"])
                train_loss = running_loss / max(n_seen, 1)

                history.append({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": val_metrics["loss"],
                    "validation_accuracy": val_metrics["accuracy"],
                    "validation_macro_f1": val_metrics["macro_f1"],
                    "validation_kappa": val_metrics["kappa"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                })

                print(
                    f"Epoch {epoch:02d}/{EPOCHS} | "
                    f"train loss={train_loss:.4f} | "
                    f"val macro-F1={val_metrics['macro_f1']:.4f}"
                )

                if val_metrics["macro_f1"] > best_f1 + 1e-6:
                    best_f1 = val_metrics["macro_f1"]
                    best_epoch = epoch
                    stale = 0
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "fold": fold_id,
                        "patience": patience,
                        "best_epoch": best_epoch,
                        "best_validation_macro_f1": best_f1,
                        "normalization_mean": mean.tolist(),
                        "normalization_std": std.tolist(),
                        "training_class_counts": train_counts.tolist(),
                        "class_weights": class_weights.tolist(),
                        "channels": [
                            "LOC-A2", "ROC-A1", "F3-A2", "C3-A2",
                            "O1-A2", "F4-A1", "C4-A1", "O2-A1"
                        ],
                        "label_names": STAGES,
                        "context_epochs": CONTEXT,
                        "seed": seed,
                    }, ckpt_path)
                else:
                    stale += 1

                if stale >= patience:
                    print(
                        f"Early stopping at epoch {epoch}; "
                        f"best epoch={best_epoch}"
                    )
                    break

            pd.DataFrame(history).to_csv(
                arm / f"fold_{fold_id:02d}_history.csv", index=False
            )

            # Held-out test evaluated only after validation checkpoint selection.
            ckpt = torch.load(
                ckpt_path, map_location=DEVICE, weights_only=False
            )
            model.load_state_dict(ckpt["model_state_dict"])
            test_metrics, y_true, y_pred = evaluate(model, test_loader)

            report = classification_report(
                y_true, y_pred, labels=LABELS, target_names=STAGES,
                output_dict=True, zero_division=0
            )
            cm = confusion_matrix(y_true, y_pred, labels=LABELS)

            fold_rows.append({
                "patience": patience,
                "fold": fold_id,
                "test_subject": test_sid,
                "validation_subject": val_sid,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_f1,
                "test_epochs": len(y_true),
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "kappa": test_metrics["kappa"],
            })
            pooled_y.extend(y_true.tolist())
            pooled_p.extend(y_pred.tolist())

            for stage in STAGES:
                stage_rows.append({
                    "patience": patience,
                    "fold": fold_id,
                    "test_subject": test_sid,
                    "stage": stage,
                    "precision": report[stage]["precision"],
                    "recall": report[stage]["recall"],
                    "f1": report[stage]["f1-score"],
                    "support": report[stage]["support"],
                })

            pd.DataFrame(cm, index=STAGES, columns=STAGES).rename_axis(
                "true_stage"
            ).to_csv(arm / f"fold_{fold_id:02d}_confusion_matrix.csv")

            pd.DataFrame({
                "epoch_index": np.arange(len(y_true)),
                "true_label_id": y_true,
                "predicted_label_id": y_pred,
            }).to_csv(
                arm / f"fold_{fold_id:02d}_predictions.csv", index=False
            )

            with open(
                arm / f"fold_{fold_id:02d}_report.json",
                "w", encoding="utf-8"
            ) as f:
                json.dump(report, f, indent=2)

            print(
                f"TEST | patience={patience} | subject={test_sid:02d} | "
                f"Acc={test_metrics['accuracy']:.4f} | "
                f"Macro-F1={test_metrics['macro_f1']:.4f} | "
                f"Kappa={test_metrics['kappa']:.4f}"
            )

            del model, optimizer, scheduler, criterion, ckpt
            del train_ds, val_ds, test_ds
            del train_loader, val_loader, test_loader
            gc.collect()
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        folds_df = pd.DataFrame(fold_rows)
        stages_df = pd.DataFrame(stage_rows)
        folds_df.to_csv(arm / "fold_metrics.csv", index=False)
        stages_df.to_csv(arm / "per_stage_fold_metrics.csv", index=False)

        pooled_y = np.asarray(pooled_y)
        pooled_p = np.asarray(pooled_p)
        pooled_report = classification_report(
            pooled_y, pooled_p, labels=LABELS, target_names=STAGES,
            output_dict=True, zero_division=0
        )
        pooled_cm = confusion_matrix(pooled_y, pooled_p, labels=LABELS)

        pd.DataFrame(pooled_cm, index=STAGES, columns=STAGES).rename_axis(
            "true_stage"
        ).to_csv(arm / "pooled_confusion_matrix.csv")

        pd.DataFrame([{
            "patience": patience,
            "accuracy": accuracy_score(pooled_y, pooled_p),
            "macro_f1": f1_score(
                pooled_y, pooled_p, labels=LABELS,
                average="macro", zero_division=0
            ),
            "kappa": cohen_kappa_score(pooled_y, pooled_p),
            "epochs": len(pooled_y),
        }]).to_csv(arm / "pooled_metrics.csv", index=False)

        with open(arm / "pooled_classification_report.json",
                  "w", encoding="utf-8") as f:
            json.dump(pooled_report, f, indent=2)

        summary = {
            "patience": patience,
            "folds": len(folds_df),
            "total_test_epochs": int(len(pooled_y)),
            "pooled_accuracy": float(accuracy_score(pooled_y, pooled_p)),
            "pooled_macro_f1": float(f1_score(
                pooled_y, pooled_p, labels=LABELS,
                average="macro", zero_division=0
            )),
            "pooled_kappa": float(cohen_kappa_score(pooled_y, pooled_p)),
            "mean_subject_accuracy": float(folds_df["accuracy"].mean()),
            "sd_subject_accuracy_population": float(
                folds_df["accuracy"].std(ddof=0)
            ),
            "mean_subject_macro_f1": float(folds_df["macro_f1"].mean()),
            "sd_subject_macro_f1_population": float(
                folds_df["macro_f1"].std(ddof=0)
            ),
            "mean_subject_kappa": float(folds_df["kappa"].mean()),
            "sd_subject_kappa_population": float(
                folds_df["kappa"].std(ddof=0)
            ),
            "model": "CNN encoder + bidirectional GRU over five epochs",
            "protocol": "8 train subjects, 1 validation, 1 held-out test",
            "boundary_handling": "Edge epochs repeated within each subject",
            "normalization": "Training-subject channel statistics only",
        }

        with open(arm / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print("\nPOOLED OUT-OF-FOLD RESULTS")
        print(f"(PATIENCE = {patience})")
        print(
            f"Accuracy: {summary['pooled_accuracy']:.6f} | "
            f"Kappa: {summary['pooled_kappa']:.6f} | "
            f"Macro-F1: {summary['pooled_macro_f1']:.6f}"
        )
        print("\nPOOLED PER-STAGE REPORT")
        print(pd.DataFrame(pooled_report).T.to_string())
        print("\nMean subject-level results:")
        print(
            f"Accuracy: {summary['mean_subject_accuracy']:.6f} "
            f"+/- {summary['sd_subject_accuracy_population']:.6f}"
        )
        print(
            f"Macro-F1: {summary['mean_subject_macro_f1']:.6f} "
            f"+/- {summary['sd_subject_macro_f1_population']:.6f}"
        )
        print(
            f"Kappa: {summary['mean_subject_kappa']:.6f} "
            f"+/- {summary['sd_subject_kappa_population']:.6f}"
        )

    print("\nCNN-GRU EXPERIMENT COMPLETE.")
    print("Results:", OUT)

if __name__ == "__main__":
    main()
