"""
End-to-End Training & Evaluation Script for Baseline CNN (Task 1).
Uses in-memory tensor caching for fast execution on CPU/GPU.
"""
import argparse
import os
import time
import torch
from torch.utils.data import Dataset, DataLoader

from ..data.config import BATCH_SIZE
from ..data.dataset import FERDataset
from ..data.distribution import ClassDistributionAnalyzer
from ..models.baseline_cnn import build_baseline_cnn
from .trainer import ModelTrainer
from ..evaluation.evaluate import ModelEvaluator


num_cores = min(4, os.cpu_count() or 4)
torch.set_num_threads(num_cores)


class _InMemoryTensorDataset(Dataset):
    """Fast memory-resident tensor dataset for (N, 1, 48, 48) images."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def parse_args():
    parser = argparse.ArgumentParser(description="Train Baseline CNN for Facial Expression Recognition")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 Regularization weight decay")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (default: 5)")
    parser.add_argument("--use_class_weights", action="store_true", default=False, help="Use balanced class weights in loss")
    parser.add_argument("--model_name", type=str, default="baseline_cnn", help="Model name prefix for checkpoints")
    return parser.parse_args()


def train_baseline(
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    use_class_weights: bool = False,
    model_name: str = "baseline_cnn",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device} (CPU threads: {torch.get_num_threads()})")

    # 1. Load Data into RAM once (avoids slow per-epoch disk I/O)
    t0 = time.time()
    print("Loading FER-2013 dataset into RAM (Train, Val, Test)...")
    ds = FERDataset(validation_split=0.2)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = ds.load_all_to_memory(grayscale=True)

    train_loader = DataLoader(
        _InMemoryTensorDataset(torch.from_numpy(X_tr).permute(0, 3, 1, 2).float().contiguous(), torch.from_numpy(y_tr).long()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        _InMemoryTensorDataset(torch.from_numpy(X_val).permute(0, 3, 1, 2).float().contiguous(), torch.from_numpy(y_val).long()),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        _InMemoryTensorDataset(torch.from_numpy(X_te).permute(0, 3, 1, 2).float().contiguous(), torch.from_numpy(y_te).long()),
        batch_size=batch_size,
        shuffle=False,
    )
    print(f"Dataset ready in {time.time() - t0:.1f}s (Train={len(X_tr):,}, Val={len(X_val):,}, Test={len(X_te):,})")

    # 2. Optional Class Weights for CrossEntropyLoss
    class_weights_tensor = None
    if use_class_weights:
        analyzer = ClassDistributionAnalyzer()
        stats = analyzer.analyze()
        raw_weights = [stats["class_weights_by_idx"][i] for i in range(len(stats["class_weights_by_idx"]))]
        class_weights_tensor = torch.tensor(raw_weights, dtype=torch.float32).to(device)
        print(f"Applied balanced class weights to loss function: {raw_weights}")

    # 3. Instantiate Model
    model = build_baseline_cnn(in_channels=1, num_classes=7, device=device)
    model.summary()

    # 4. Train Model
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        class_weights=class_weights_tensor,
        lr=lr,
        weight_decay=weight_decay,
    )

    trainer.fit(
        epochs=epochs,
        early_stopping_patience=patience,
        model_name=model_name,
        save_artifacts=True,
    )

    # 5. Evaluate Best Model on Test Set
    print("\nRunning Evaluation on Test Set...")
    evaluator = ModelEvaluator(model=model, test_loader=test_loader, device=device)
    evaluator.evaluate()
    evaluator.print_report()
    evaluator.plot_confusion_matrix()
    evaluator.plot_per_class_f1()
    evaluator.save_summary_json()

    print("\nAll artifacts (checkpoints, metrics, curves, confusion matrix) saved successfully!")
    return trainer, evaluator


if __name__ == "__main__":
    args = parse_args()
    train_baseline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        use_class_weights=args.use_class_weights,
        model_name=args.model_name,
    )
