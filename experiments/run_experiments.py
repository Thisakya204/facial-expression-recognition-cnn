"""
CLI Runner for Regularization Experiments (Dropout, Batch Normalization, and Data Augmentation).
"""
import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.experiments import RegularizationExperimentSuite


def parse_args():
    parser = argparse.ArgumentParser(description="Run Regularization Experiments for Facial Expression Recognition")
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=[
            "all",
            "Baseline_NoReg",
            "Dropout_WeightDecay",
            "BatchNorm_Only",
            "Augmentation_Only",
            "Full_Regularization",
            "Improved_Architecture_Balanced",
        ],
        help="Experiment to run: 'all' or specific experiment key",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Number of epochs per experiment (default: 8)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Default learning rate (default: 0.001)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (default: 5)")
    return parser.parse_args()


def main():
    args = parse_args()
    suite = RegularizationExperimentSuite(
        batch_size=args.batch_size,
        lr=args.lr,
    )

    if args.experiment == "all":
        suite.run_all(epochs=args.epochs, patience=args.patience)
    else:
        suite.run_single_experiment(args.experiment, epochs=args.epochs, patience=args.patience)
        suite.save_summary_json()
        suite.print_summary_table()


if __name__ == "__main__":
    main()
