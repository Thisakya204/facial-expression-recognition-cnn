"""
Controlled Model Improvement & Ablation Experiments Suite (Task 2):
Evaluates Baseline (No Reg), Dropout + Weight Decay, Batch Normalization, Data Augmentation,
Full Regularization, and Improved 4-Block GAP Architecture + Class Balancing.
"""
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import gc
import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from ..data.config import GRAPHS_DIR, RESULTS_DIR, CLASSES
from ..data.dataset import FERDataset
from ..models.regularized_cnn import (
    StandardCNN,
    DropoutCNN,
    BatchNormCNN,
    FullRegularizedCNN,
    ImprovedFERCNN,
)
from .train_final import apply_batch_augmentation, compute_dampened_class_weights
from ..evaluation.evaluate import ModelEvaluator


num_cores = min(4, os.cpu_count() or 4)
torch.set_num_threads(num_cores)


class FastTensorDataset(Dataset):
    """Memory-resident tensor dataset."""

    def __init__(self, tensors_x: torch.Tensor, tensors_y: torch.Tensor):
        self.tensors_x = tensors_x
        self.tensors_y = tensors_y

    def __len__(self) -> int:
        return self.tensors_x.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.tensors_x[idx], self.tensors_y[idx]


class RegularizationExperimentSuite:
    """
    Orchestrates controlled comparative experiments against Baseline_NoReg:
    1. Baseline_NoReg (StandardCNN: No Dropout, No BatchNorm, No Augmentation)
    2. Dropout_WeightDecay (DropoutCNN + L2 Weight Decay)
    3. BatchNorm_Only (BatchNormCNN)
    4. Augmentation_Only (StandardCNN + Vectorized Facial Augmentation)
    5. Full_Regularization (FullRegularizedCNN: BN + Dropout + Augmentation + L2)
    6. Improved_Architecture_Balanced (ImprovedFERCNN 4-Block GAP + AdamW + CosineLR + Dampened Class Weights)
    """

    EXPERIMENT_CONFIGS = {
        "Baseline_NoReg": {
            "name": "1. Baseline (No Reg)",
            "model_builder": lambda: StandardCNN(),
            "use_augmentation": False,
            "lr": 5e-4,
            "weight_decay": 0.0,
            "optimizer": "adam",
            "use_balanced_loss": False,
            "description": "3-Block CNN, No Dropout, No BatchNorm, No Augmentation",
            "color": "#e74c3c",
        },
        "Dropout_WeightDecay": {
            "name": "2. Dropout + Weight Decay",
            "model_builder": lambda: DropoutCNN(conv_dropout=0.25, dense_dropout=0.5),
            "use_augmentation": False,
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "optimizer": "adam",
            "use_balanced_loss": False,
            "description": "Dropout (0.25/0.5) + L2 Weight Decay (1e-4)",
            "color": "#9b59b6",
        },
        "BatchNorm_Only": {
            "name": "3. BatchNorm Only",
            "model_builder": lambda: BatchNormCNN(),
            "use_augmentation": False,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "optimizer": "adam",
            "use_balanced_loss": False,
            "description": "BatchNorm2d & BatchNorm1d, No Dropout, No Augmentation",
            "color": "#3498db",
        },
        "Augmentation_Only": {
            "name": "4. Augmentation Only",
            "model_builder": lambda: StandardCNN(),
            "use_augmentation": True,
            "lr": 5e-4,
            "weight_decay": 0.0,
            "optimizer": "adam",
            "use_balanced_loss": False,
            "description": "Flip + Reflect Crop + Jitter + Cutout, No Dropout/BN",
            "color": "#e67e22",
        },
        "Full_Regularization": {
            "name": "5. Full Regularization",
            "model_builder": lambda: FullRegularizedCNN(conv_dropout=0.25, dense_dropout=0.5),
            "use_augmentation": True,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "optimizer": "adam",
            "use_balanced_loss": False,
            "description": "BatchNorm + Dropout + Data Augmentation + Weight Decay",
            "color": "#16a085",
        },
        "Improved_Architecture_Balanced": {
            "name": "6. 4-Block GAP + Balanced Loss",
            "model_builder": lambda: ImprovedFERCNN(conv_dropout=0.15, dense_dropout=0.4),
            "use_augmentation": True,
            "lr": 1.5e-3,
            "weight_decay": 2e-4,
            "optimizer": "adamw",
            "use_balanced_loss": True,
            "description": "4-Block GAP CNN + AdamW + CosineLR + Dampened Class Weights + Label Smoothing",
            "color": "#27ae60",
        },
    }

    def __init__(
        self,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
        use_class_weights: bool = False,
    ):
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_class_weights = use_class_weights

        self.results: Dict[str, Any] = {}

        print("Preloading FER-2013 dataset into system memory for controlled ablation...")
        t_load = time.time()
        ds = FERDataset(validation_split=0.2)
        (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = ds.load_all_to_memory(grayscale=True)

        train_x = torch.from_numpy(X_tr).permute(0, 3, 1, 2).float().contiguous()
        train_y = torch.from_numpy(y_tr).long()
        val_x = torch.from_numpy(X_val).permute(0, 3, 1, 2).float().contiguous()
        val_y = torch.from_numpy(y_val).long()
        test_x = torch.from_numpy(X_te).permute(0, 3, 1, 2).float().contiguous()
        test_y = torch.from_numpy(y_te).long()

        self.train_loader = DataLoader(FastTensorDataset(train_x, train_y), batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(FastTensorDataset(val_x, val_y), batch_size=self.batch_size, shuffle=False)
        self.test_loader = DataLoader(FastTensorDataset(test_x, test_y), batch_size=self.batch_size, shuffle=False)
        print(f"Dataset cached in RAM in {time.time() - t_load:.1f}s! DataLoaders ready.")

        self.dampened_weights = compute_dampened_class_weights(power=0.5).to(self.device)

    def _train_experiment_loop(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        exp_key: str,
        epochs: int,
        patience: int,
    ) -> Dict[str, List[float]]:
        """Memory-safe controlled training loop with optional batch augmentation."""
        models_dir = RESULTS_DIR.parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        best_path = models_dir / f"exp_{exp_key}_best.pth"

        if cfg["use_balanced_loss"] or self.use_class_weights:
            criterion = nn.CrossEntropyLoss(weight=self.dampened_weights, label_smoothing=0.05)
        else:
            criterion = nn.CrossEntropyLoss()

        exp_lr = cfg.get("lr", self.lr)
        exp_wd = cfg.get("weight_decay", self.weight_decay)

        if cfg.get("optimizer") == "adamw":
            optimizer = optim.AdamW(model.parameters(), lr=exp_lr, weight_decay=exp_wd)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
            is_plateau = False
        else:
            optimizer = optim.Adam(model.parameters(), lr=exp_lr, weight_decay=exp_wd)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
            is_plateau = True

        history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "learning_rates": [], "epoch_times": [],
        }

        best_val_acc = -1.0
        best_val_loss = float("inf")
        no_improve = 0
        use_aug = cfg["use_augmentation"]

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss, tr_correct, tr_total = 0.0, 0, 0

            for bx, by in self.train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                if use_aug:
                    bx = apply_batch_augmentation(bx)

                optimizer.zero_grad(set_to_none=True)
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                tr_loss += loss.item() * bx.size(0)
                _, preds = torch.max(out, 1)
                tr_correct += (preds == by).sum().item()
                tr_total += by.size(0)

            model.eval()
            va_loss, va_correct, va_total = 0.0, 0, 0
            with torch.no_grad():
                for bx, by in self.val_loader:
                    bx, by = bx.to(self.device), by.to(self.device)
                    out = model(bx)
                    loss = criterion(out, by)
                    va_loss += loss.item() * bx.size(0)
                    _, preds = torch.max(out, 1)
                    va_correct += (preds == by).sum().item()
                    va_total += by.size(0)

            ep_tr_loss = tr_loss / tr_total
            ep_tr_acc = (tr_correct / tr_total) * 100.0
            ep_va_loss = va_loss / va_total
            ep_va_acc = (va_correct / va_total) * 100.0
            curr_lr = optimizer.param_groups[0]["lr"]

            if is_plateau:
                scheduler.step(ep_va_loss)
            else:
                scheduler.step()

            ep_time = time.time() - t0
            history["train_loss"].append(round(ep_tr_loss, 4))
            history["train_acc"].append(round(ep_tr_acc, 2))
            history["val_loss"].append(round(ep_va_loss, 4))
            history["val_acc"].append(round(ep_va_acc, 2))
            history["learning_rates"].append(round(curr_lr, 6))
            history["epoch_times"].append(round(ep_time, 1))

            is_best = (ep_va_acc > best_val_acc) or (ep_va_acc == best_val_acc and ep_va_loss < best_val_loss)
            tag = ""
            if is_best:
                best_val_acc = ep_va_acc
                best_val_loss = ep_va_loss
                no_improve = 0
                tag = " --> [BEST]"
                torch.save({
                    "arch": model.__class__.__name__,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": ep_va_loss,
                    "val_acc": ep_va_acc,
                    "classes": CLASSES,
                }, best_path)
            else:
                no_improve += 1

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] "
                f"Train Loss: {ep_tr_loss:.4f} | Train Acc: {ep_tr_acc:.2f}% | "
                f"Val Loss: {ep_va_loss:.4f} | Val Acc: {ep_va_acc:.2f}% | "
                f"LR: {curr_lr:.6f} ({ep_time:.1f}s){tag}"
            )
            gc.collect()

            if no_improve >= patience:
                print(f"[!] Early stopping at epoch {epoch} (best Val Acc: {best_val_acc:.2f}%)")
                break

        if best_path.exists():
            ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])

        del optimizer, scheduler
        gc.collect()
        return history

    def run_single_experiment(
        self,
        exp_key: str,
        epochs: int = 8,
        patience: int = 5,
    ) -> Dict[str, Any]:
        """Runs a single controlled experiment and frees memory afterward."""
        cfg = self.EXPERIMENT_CONFIGS[exp_key]
        print("\n" + "#" * 78)
        print(f"  RUNNING EXPERIMENT: {cfg['name']}")
        print(f"  Description: {cfg['description']}")
        print("#" * 78)

        model = cfg["model_builder"]().to(self.device)
        model.summary()

        start_time = time.time()
        history = self._train_experiment_loop(model, cfg, exp_key, epochs=epochs, patience=patience)
        train_duration = time.time() - start_time

        evaluator = ModelEvaluator(model=model, test_loader=self.test_loader, device=self.device)
        eval_metrics = evaluator.evaluate()

        final_train_acc = history["train_acc"][-1]
        best_val_acc = max(history["val_acc"])
        final_val_acc = history["val_acc"][-1]
        test_acc = eval_metrics["test_accuracy"]
        overfitting_gap = round(final_train_acc - final_val_acc, 2)

        exp_result = {
            "key": exp_key,
            "name": cfg["name"],
            "description": cfg["description"],
            "color": cfg["color"],
            "epochs_run": len(history["train_loss"]),
            "train_duration_sec": round(train_duration, 1),
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "final_train_acc": final_train_acc,
            "best_val_acc": best_val_acc,
            "final_val_acc": final_val_acc,
            "overfitting_gap": overfitting_gap,
            "test_accuracy": test_acc,
            "test_macro_precision": eval_metrics["macro_precision"],
            "test_macro_recall": eval_metrics["macro_recall"],
            "test_macro_f1": eval_metrics["macro_f1"],
            "test_weighted_f1": eval_metrics["weighted_f1"],
            "history": history,
        }

        self.results[exp_key] = exp_result
        self.save_summary_json()

        del model, evaluator
        gc.collect()
        return exp_result

    def run_all(
        self,
        epochs: int = 8,
        patience: int = 5,
        keys: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Runs the complete ablation suite and saves comparison tables and charts."""
        target_keys = keys or list(self.EXPERIMENT_CONFIGS.keys())

        print("\n" + "=" * 80)
        print("          STARTING CONTROLLED ABLATION EXPERIMENTS SUITE")
        print(f"  Target Experiments: {', '.join(target_keys)}")
        print(f"  Epochs per Experiment: {epochs} | Patience: {patience}")
        print("=" * 80)

        for k in target_keys:
            self.run_single_experiment(k, epochs=epochs, patience=patience)

        self.save_summary_json()
        self.plot_all_comparisons()
        self.print_summary_table()
        return self.results

    def get_summary_dataframe(self) -> pd.DataFrame:
        rows = []
        for k, res in self.results.items():
            rows.append({
                "Experiment": res["name"],
                "Final Train Acc (%)": res["final_train_acc"],
                "Best Val Acc (%)": res["best_val_acc"],
                "Overfitting Gap (%)": res["overfitting_gap"],
                "Test Accuracy (%)": res["test_accuracy"],
                "Test Macro F1 (%)": res["test_macro_f1"],
                "Epochs": res["epochs_run"],
                "Time (s)": res["train_duration_sec"],
            })
        return pd.DataFrame(rows)

    def print_summary_table(self) -> None:
        df = self.get_summary_dataframe()
        print("\n" + "=" * 95)
        print("           CONTROLLED ABLATION EXPERIMENTS - COMPARATIVE SUMMARY")
        print("=" * 95)
        print(df.to_string(index=False))
        print("=" * 95)

    def save_summary_json(self, output_path: Optional[Path] = None) -> Path:
        if output_path is None:
            output_path = RESULTS_DIR / "regularization_experiments.json"

        serializable = {}
        for k, v in self.results.items():
            serializable[k] = {
                "name": v["name"],
                "description": v["description"],
                "final_train_acc": v["final_train_acc"],
                "best_val_acc": v["best_val_acc"],
                "overfitting_gap": v["overfitting_gap"],
                "test_accuracy": v["test_accuracy"],
                "test_macro_precision": v["test_macro_precision"],
                "test_macro_recall": v["test_macro_recall"],
                "test_macro_f1": v["test_macro_f1"],
                "test_weighted_f1": v["test_weighted_f1"],
                "epochs_run": v["epochs_run"],
                "train_duration_sec": v["train_duration_sec"],
                "history": v["history"],
            }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=4)

        print(f"Saved ablation experiment results to: {output_path}")
        return output_path

    def plot_all_comparisons(self) -> None:
        if not self.results:
            return

        sns.set_theme(style="whitegrid")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for k, res in self.results.items():
            history = res["history"]
            ep = range(1, len(history["train_loss"]) + 1)
            color = res["color"]
            name = res["name"]

            axes[0].plot(ep, history["val_loss"], "-", lw=2, label=f"{name} (Val)", color=color)
            axes[0].plot(ep, history["train_loss"], ":", lw=1.5, alpha=0.7, color=color)

            axes[1].plot(ep, history["val_acc"], "-", lw=2, label=f"{name} (Val)", color=color)
            axes[1].plot(ep, history["train_acc"], ":", lw=1.5, alpha=0.7, color=color)

        axes[0].set_title("Validation Loss Comparison (Dotted = Train Loss)", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Epoch", fontsize=11, fontweight="bold")
        axes[0].set_ylabel("Loss", fontsize=11, fontweight="bold")
        axes[0].legend(fontsize=8, frameon=True)

        axes[1].set_title("Validation Accuracy Comparison (Dotted = Train Acc)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Epoch", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
        axes[1].legend(fontsize=8, frameon=True)

        plt.suptitle("Controlled Ablation Study: Convergence & Generalization Curves", fontsize=14, fontweight="bold")
        plt.tight_layout()
        curve_path = GRAPHS_DIR / "regularization_convergence_curves.png"
        plt.savefig(curve_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved convergence curves to: {curve_path}")

        fig2, axes2 = plt.subplots(1, 2, figsize=(16, 5.5))
        df = self.get_summary_dataframe()

        bar1 = sns.barplot(
            data=df,
            x="Experiment",
            y="Overfitting Gap (%)",
            hue="Experiment",
            palette="Reds_r",
            legend=False,
            ax=axes2[0],
        )
        for p in bar1.patches:
            h = p.get_height()
            axes2[0].annotate(
                f"{h:.1f}%",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                xytext=(0, 3),
                textcoords="offset points",
            )
        axes2[0].set_title("Overfitting Gap: Train Acc - Val Acc (Lower is Better)", fontsize=12, fontweight="bold")
        axes2[0].tick_params(axis="x", rotation=25)
        axes2[0].set_ylabel("Gap (%)", fontsize=10, fontweight="bold")

        bar2 = sns.barplot(
            data=df,
            x="Experiment",
            y="Test Accuracy (%)",
            hue="Experiment",
            palette="Greens_d",
            legend=False,
            ax=axes2[1],
        )
        for p in bar2.patches:
            h = p.get_height()
            axes2[1].annotate(
                f"{h:.1f}%",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                xytext=(0, 3),
                textcoords="offset points",
            )
        axes2[1].set_title("Final Test Accuracy Comparison (Higher is Better)", fontsize=12, fontweight="bold")
        axes2[1].tick_params(axis="x", rotation=25)
        axes2[1].set_ylabel("Test Accuracy (%)", fontsize=10, fontweight="bold")

        plt.tight_layout()
        bar_path = GRAPHS_DIR / "regularization_overfitting_comparison.png"
        plt.savefig(bar_path, dpi=200, bbox_inches="tight")
        plt.close(fig2)
        print(f"Saved overfitting comparison to: {bar_path}")
