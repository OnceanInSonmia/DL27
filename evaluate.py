"""Evaluation and plotting script for saved experiment JSONs in `results/`.

CLI usage:
    python evaluate.py
    python evaluate.py --results_dir results --output_dir results/plots

JupyterLab usage:
    from run import load_results
    from evaluate import plot_ablation_comparison, plot_learning_curves, plot_confusion_matrix
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from run import load_results


def load_raw_results(results_dir: str = "results") -> List[dict]:
    """Load all raw JSON result dicts including training curves (`history`)."""
    path = Path(results_dir)
    if not path.exists():
        return []

    records = []
    for json_file in sorted(path.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["result_file"] = str(json_file)
        records.append(data)
    return records


def plot_ablation_comparison(
    df: pd.DataFrame,
    ablation: str,
    dataset: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot a grouped bar chart (test mean ± std) across variants and models."""
    sub = df[(df["ablation"] == ablation) & (df["dataset"] == dataset)]
    if sub.empty:
        print(f"No results found for ablation='{ablation}', dataset='{dataset}'.")
        return

    pivot_mean = sub.pivot_table(index="variant", columns="model", values="test_mean", aggfunc="mean")
    pivot_std = sub.pivot_table(index="variant", columns="model", values="test_std", aggfunc="mean")

    ax = pivot_mean.plot(
        kind="bar",
        yerr=pivot_std,
        capsize=4,
        figsize=(9, 4.5),
        rot=25,
    )
    metric_label = sub["metric"].iloc[0].upper()
    ax.set_title(f"{ablation.capitalize()} Ablation — {dataset}")
    ax.set_ylabel(f"Test {metric_label} (Mean ± Std)")
    ax.set_xlabel("Variant")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_learning_curves(
    result_file: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot fold-averaged train vs. validation loss and score (for overfitting analysis)."""
    with open(result_file, "r", encoding="utf-8") as f:
        res = json.load(f)

    hist = res["history"]
    epochs = range(1, len(hist["train_loss_mean"]) + 1)
    model_name = res.get("model_tag", res["config"]["model"]).upper()
    metric_label = res["metrics"].get("metric_name", "score").upper()
    has_train_score = "train_score_mean" in hist

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, hist["train_loss_mean"], label="Train Loss (Mean)")
    axes[0].plot(epochs, hist["val_loss_mean"], label="Val Loss (Mean)")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    if has_train_score:
        axes[1].plot(epochs, hist["train_score_mean"], label=f"Train {metric_label} (Mean)")
    axes[1].plot(epochs, hist["val_score_mean"], label=f"Val {metric_label} (Mean)")
    axes[1].set_title(metric_label)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(metric_label)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(f"Learning Curves: {model_name} | {res['config']['dataset']} | {res['variant']}")
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(
    result_file: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot the aggregated out-of-fold test confusion matrix for a saved run."""
    with open(result_file, "r", encoding="utf-8") as f:
        res = json.load(f)

    cm = res["metrics"].get("confusion_matrix")
    if cm is None:
        print(f"No confusion matrix stored in '{result_file}'.")
        return

    cm_arr = np.array(cm)
    model_name = res.get("model_tag", res["config"]["model"]).upper()
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_arr)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix: {model_name} | {res['config']['dataset']}\n({res['variant']})")
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all saved experiment results")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--output_dir", type=str, default="results/plots")
    args = parser.parse_args()

    df = load_results(args.results_dir)
    if df.empty:
        print(f"No result files (*.json) found in '{args.results_dir}'.")
        return

    summary_cols = [
        "ablation",
        "dataset",
        "model",
        "variant",
        "test_mean",
        "test_std",
        "test_f1_mean",
        "test_f1_std",
        "val_mean",
        "num_params",
        "avg_epoch_time_sec",
    ]
    print("\n=== Experiment Summary ===")
    print(df[summary_cols].to_string(index=False))

    summary_csv = Path(args.results_dir) / "summary.csv"
    df.to_csv(summary_csv, index=False)
    print(f"\nSaved summary table to: {summary_csv}")

    for (ablation, dataset), _group in df.groupby(["ablation", "dataset"]):
        if ablation == "single":
            continue
        plot_path = Path(args.output_dir) / f"{ablation}__{dataset}.png"
        plot_ablation_comparison(df, ablation=ablation, dataset=dataset, save_path=str(plot_path))
        print(f"Saved plot to: {plot_path}")


if __name__ == "__main__":
    main()
