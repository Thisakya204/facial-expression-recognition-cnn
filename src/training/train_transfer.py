"""
Two-Stage Transfer Learning Training Pipeline (ImageNet ResNet-18) for FER-2013.
Produces a significantly higher-accuracy model (models/transfer_resnet18_best.pth)
while remaining 100% compatible with the real-time webcam pipeline.
"""
import os
import sys
import time
import json
import gc
from pathlib import Path
from typing import Dict, Any, cast
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import CLASSES, NUM_CLASSES, RESULTS_DIR, GRAPHS_DIR, CONFUSION_MATRIX_DIR
from src.data.distribution import ClassDistributionAnalyzer
from src.models.transfer_cnn import TransferFERResNet
from src.training.train_final import FastTensorDataset, _load_dataset_cached, _augment_batch

num_cores = min(8, os.cpu_count() or 4)
torch.set_num_threads(num_cores)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    train: bool,
) -> tuple[float, float]:
    model.train(train)
    running_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            if train:
                bx = _augment_batch(bx)
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            out = model(bx)
            loss = criterion(out, by)

            if train:
                assert optimizer is not None
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * bx.size(0)
            _, preds = torch.max(out, 1)
            correct += (preds == by).sum().item()
            total += by.size(0)

    return running_loss / max(total, 1), (correct / max(total, 1)) * 100.0


def train_transfer_resnet(
    warmup_epochs: int = 2,
    finetune_epochs: int = 8,
    batch_size: int = 128,
    head_lr: float = 1e-3,
    backbone_lr: float = 2.5e-4,
    weight_decay: float = 1e-4,
    input_size: int = 96,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pretrained_path = models_dir / "pretrained_resnet18.pth"
    best_path = models_dir / "transfer_resnet18_best.pth"

    print("=" * 78)
    print("      TRANSFER LEARNING RESNET-18 TRAINING (FER-2013)")
    print("=" * 78)
    print(f" Device          : {device} (PyTorch CPU Threads: {torch.get_num_threads()})")
    print(f" Warmup Epochs   : {warmup_epochs} | Fine-tune Epochs: {finetune_epochs}")
    print(f" Input Size      : {input_size}x{input_size} | Batch Size: {batch_size}")
    print(f" Pretrained Path : {pretrained_path} (exists={pretrained_path.exists()})")
    print("=" * 78)

    t0 = time.time()
    cache_path = PROJECT_ROOT / "dataset" / "fer2013_eq_cache.npz"
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = _load_dataset_cached(cache_path)

    train_loader = DataLoader(FastTensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).long()), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(FastTensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long()), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(FastTensorDataset(torch.from_numpy(X_te).float(), torch.from_numpy(y_te).long()), batch_size=batch_size, shuffle=False)
    print(f"[1/4] Loaded dataset cache in {time.time() - t0:.1f}s (Train={len(X_tr):,}, Val={len(X_val):,}, Test={len(X_te):,})")

    analyzer = ClassDistributionAnalyzer()
    stats = analyzer.analyze()
    raw_weights = np.array([stats["class_weights_by_idx"][i] for i in range(len(CLASSES))], dtype=np.float32)
    soft_weights = np.sqrt(raw_weights)
    soft_weights[0] *= 1.15  # Gentle angry boost
    soft_weights[1] *= 1.10  # Gentle disgust boost
    soft_weights = soft_weights / soft_weights.mean()
    class_weights = torch.tensor(soft_weights, dtype=torch.float32).to(device)
    print(f"[2/4] Class Weights: {[round(float(w), 2) for w in soft_weights]}")

    model = TransferFERResNet(
        num_classes=NUM_CLASSES,
        input_size=input_size,
        dropout=0.4,
        pretrained_path=pretrained_path if pretrained_path.exists() else None,
    ).to(device)
    trainable_p, total_p = model.get_num_params()
    print(f"[3/4] TransferFERResNet ready (Total params: {total_p:,}, Trainable: {trainable_p:,})")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)
    best_val_acc = 0.0
    best_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "duration": []}
    train_start = time.time()

    # Stage 1: Frozen backbone head warm-up
    model.set_backbone_frozen(True)
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt_head = optim.AdamW(head_params, lr=head_lr, weight_decay=weight_decay)

    print("\n--- Stage 1: Classifier Head Warm-up (Backbone Frozen) ---")
    for ep in range(1, warmup_epochs + 1):
        ep_t0 = time.time()
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, opt_head, device, train=True)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, None, device, train=False)
        dt = time.time() - ep_t0
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        history["duration"].append(round(dt, 1))

        tag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep
            tag = " --> [BEST SAVED]"
            torch.save({
                "arch": "TransferFERResNet",
                "input_size": input_size,
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "classes": CLASSES,
            }, best_path)
        print(f"Warmup [{ep:02d}/{warmup_epochs:02d}] Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% ({dt:.1f}s){tag}")

    # Stage 2: Full fine-tuning with differential learning rates
    model.set_backbone_frozen(False)
    backbone_params = [p for n, p in model.backbone.named_parameters() if not n.startswith("fc.")]
    fc_params = list(model.backbone.fc.parameters())
    opt_full = optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": fc_params, "lr": head_lr * 0.5},
        ],
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt_full, T_max=finetune_epochs, eta_min=1e-5)

    print("\n--- Stage 2: Full Network Fine-Tuning ---")
    for ep in range(1, finetune_epochs + 1):
        global_ep = warmup_epochs + ep
        ep_t0 = time.time()
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, opt_full, device, train=True)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, None, device, train=False)
        scheduler.step()
        dt = time.time() - ep_t0

        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        history["duration"].append(round(dt, 1))

        tag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = global_ep
            tag = " --> [BEST SAVED]"
            torch.save({
                "arch": "TransferFERResNet",
                "input_size": input_size,
                "epoch": global_ep,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "classes": CLASSES,
            }, best_path)
        print(f"Finetune [{ep:02d}/{finetune_epochs:02d}] Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% ({dt:.1f}s){tag}")
        gc.collect()

    total_time = time.time() - train_start
    print(f"\n[4/4] Evaluating Best Checkpoint (Epoch {best_epoch}, Val Acc: {best_val_acc:.2f}%) on Test Set (with TTA)...")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            p1 = torch.softmax(model(bx), dim=1)
            p2 = torch.softmax(model(torch.flip(bx, dims=[-1])), dim=1)
            preds = torch.argmax(0.5 * (p1 + p2), dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(by.numpy())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    test_acc = accuracy_score(y_true, y_pred) * 100.0
    cls_report = cast(Dict[str, Any], classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 75)
    print("      TRANSFER RESNET-18 - TEST SET CLASSIFICATION REPORT (TTA)")
    print("=" * 75)
    print(f" Final Test Accuracy  : {float(test_acc):.2f}%")
    print(f" Macro Avg F1-Score   : {float(macro_f1) * 100:.2f}%")
    print(f" Weighted Avg F1-Score: {float(weighted_f1) * 100:.2f}%")
    print("-" * 75)
    for c in CLASSES:
        m = cls_report[c]
        print(f"{c:<12} P:{m['precision']*100:6.2f}%  R:{m['recall']*100:6.2f}%  F1:{m['f1-score']*100:6.2f}%  (n={int(m['support'])})")
    print("=" * 75)

    # Save plots & evaluation JSON
    sns.set_theme(style="whitegrid")
    cm_norm = np.nan_to_num(cm.astype("float") / cm.sum(axis=1)[:, np.newaxis])
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})"
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Transfer ResNet-18 - Confusion Matrix (Test Acc: {test_acc:.2f}%)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("True Emotion")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_DIR / "final_confusion_matrix.png", dpi=250, bbox_inches="tight")
    plt.close()

    summary = {
        "model_name": "TransferFERResNet",
        "checkpoint": "models/transfer_resnet18_best.pth",
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 2),
        "test_accuracy": round(float(test_acc), 2),
        "macro_precision": round(float(macro_p) * 100, 2),
        "macro_recall": round(float(macro_r) * 100, 2),
        "macro_f1": round(float(macro_f1) * 100, 2),
        "weighted_f1": round(float(weighted_f1) * 100, 2),
        "training_time_seconds": round(total_time, 1),
        "history": history,
        "per_class_metrics": {c: {k: round(v, 4) for k, v in cls_report[c].items()} for c in CLASSES},
    }
    with open(RESULTS_DIR / "final_model_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"[+] Saved evaluation report to: {RESULTS_DIR / 'final_model_evaluation.json'}")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Transfer Learning ResNet-18 on FER-2013")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    train_transfer_resnet(
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
    )
