"""Central entry point for training, evaluation, and ablation runs.

CLI usage:
    python run.py --dataset PROTEINS --model gcn
    python run.py --dataset PROTEINS --model gcn --ablation pooling
    python run.py --dataset MUTAG --model gcn --pooling sum --num_layers 5

JupyterLab usage:
    from run import run_experiment, run_ablation, load_results
    res = run_experiment(dataset="MUTAG", model="gcn")
    df = run_ablation(dataset="PROTEINS", model="gcn", ablation="pooling")
"""

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from ablations import ABLATION_REGISTRY, get_ablation_configs
from config import DEFAULT_CONFIG, get_config
from data import get_splits, load_dataset, make_dataloaders
from models import MODEL_REGISTRY, build_model


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str) -> torch.device:
    """Select CUDA if available, otherwise fall back to CPU (stable for PyG)."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._=-]+", "_", text).strip("_")


def _compute_loss_and_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    task_type: str,
) -> tuple[torch.Tensor, float]:
    """Compute loss and primary metric (accuracy for TUDataset, ROC-AUC for OGB)."""
    if task_type == "binary_rocauc":
        targets_f = targets.float().view_as(logits)
        valid_mask = ~torch.isnan(targets_f)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits[valid_mask], targets_f[valid_mask]
        )
        probs = torch.sigmoid(logits[valid_mask]).detach().cpu().numpy()
        y_true = targets_f[valid_mask].detach().cpu().numpy()
        score = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
        return loss, score

    targets_l = targets.long().view(-1)
    loss = nn.functional.cross_entropy(logits, targets_l)
    preds = logits.argmax(dim=-1)
    acc = float((preds == targets_l).float().mean().item())
    return loss, acc


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    task_type: str,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Evaluate a model on a DataLoader and return (loss, score, f1_macro, y_true, y_pred)."""
    model.eval()
    all_logits = []
    all_targets = []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        all_logits.append(logits.detach().cpu())
        all_targets.append(batch.y.detach().cpu())

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    loss, score = _compute_loss_and_score(logits_cat, targets_cat, task_type)

    if task_type == "binary_rocauc":
        targets_f = targets_cat.float().view_as(logits_cat)
        valid_mask = ~torch.isnan(targets_f)
        y_true = targets_f[valid_mask].long().numpy()
        y_pred = (torch.sigmoid(logits_cat[valid_mask]) >= 0.5).long().numpy()
    else:
        y_true = targets_cat.long().view(-1).numpy()
        y_pred = logits_cat.argmax(dim=-1).numpy()

    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return float(loss.item()), float(score), f1_macro, y_true, y_pred


def _train_one_fold(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    cfg: Dict[str, Any],
    device: torch.device,
    task_type: str,
) -> Dict[str, Any]:
    """Train a single fold with early stopping on validation loss."""
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    best_val_loss = float("inf")
    best_val_score = 0.0
    best_state = None
    epochs_no_improve = 0
    patience = cfg["patience"]

    train_losses: List[float] = []
    train_scores: List[float] = []
    val_losses: List[float] = []
    val_scores: List[float] = []
    epoch_times: List[float] = []

    for _epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_score = 0.0
        num_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss, batch_score = _compute_loss_and_score(logits, batch.y, task_type)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * batch.num_graphs
            running_score += float(batch_score) * batch.num_graphs
            num_graphs += batch.num_graphs

        epoch_time = time.perf_counter() - t0
        epoch_times.append(epoch_time)

        train_loss = running_loss / max(num_graphs, 1)
        train_score = running_score / max(num_graphs, 1)
        val_loss, val_score, _, _, _ = _evaluate_loader(model, val_loader, device, task_type)

        train_losses.append(train_loss)
        train_scores.append(train_score)
        val_losses.append(val_loss)
        val_scores.append(val_score)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_val_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    test_loss, test_score, test_f1, y_true, y_pred = _evaluate_loader(
        model, test_loader, device, task_type
    )

    return {
        "val_score": best_val_score,
        "test_score": test_score,
        "test_f1": test_f1,
        "test_loss": test_loss,
        "test_y_true": y_true.tolist(),
        "test_y_pred": y_pred.tolist(),
        "epochs_run": len(train_losses),
        "avg_epoch_time_sec": float(np.mean(epoch_times)),
        "train_losses": train_losses,
        "train_scores": train_scores,
        "val_losses": val_losses,
        "val_scores": val_scores,
    }


def _pad_and_mean(curves: List[List[float]]) -> List[float]:
    """Average learning curves across folds (handling variable early-stopping lengths)."""
    max_len = max(len(c) for c in curves)
    arr = np.full((len(curves), max_len), np.nan, dtype=float)
    for i, c in enumerate(curves):
        arr[i, : len(c)] = c
    return [float(x) for x in np.nanmean(arr, axis=0)]


def run_experiment(
    config: Optional[Dict[str, Any]] = None,
    *,
    model_cls: Optional[Type[nn.Module]] = None,
    ablation_name: str = "single",
    variant_name: Optional[str] = None,
    save: bool = True,
    verbose: bool = True,
    **overrides: Any,
) -> Dict[str, Any]:
    """Run a full k-fold experiment and save a uniform JSON result file.

    Tips:
    - Override individual parameters via keyword arguments:
      `run_experiment(dataset="MUTAG", model="gcn", pooling="sum")`
    - For quick notebook prototyping, pass a custom model class via `model_cls=MyModel`.
    """
    cfg = get_config(**(config or {}))
    if overrides:
        cfg = get_config(**{**cfg, **overrides})

    device = resolve_device(cfg["device"])
    set_seed(cfg["seed"])

    data_list, meta = load_dataset(
        dataset_name=cfg["dataset"],
        feature_mode=cfg["feature_mode"],
        data_dir=cfg["data_dir"],
    )
    splits = get_splits(
        data_list=data_list,
        meta=meta,
        num_folds=cfg["num_folds"],
        val_ratio=cfg["val_ratio"],
        seed=cfg["seed"],
    )

    fold_results: List[Dict[str, Any]] = []
    num_params = None
    t_total_start = time.perf_counter()

    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(splits):
        fold_seed = cfg["seed"] + fold_idx
        set_seed(fold_seed)

        train_loader, val_loader, test_loader = make_dataloaders(
            data_list=data_list,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            batch_size=cfg["batch_size"],
            seed=fold_seed,
        )

        if model_cls is not None:
            model = model_cls(meta["in_channels"], meta["out_channels"], cfg)
        else:
            model = build_model(cfg["model"], meta["in_channels"], meta["out_channels"], cfg)

        if num_params is None:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        fold_res = _train_one_fold(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
            task_type=meta["task_type"],
        )
        fold_results.append(fold_res)

    total_time = time.perf_counter() - t_total_start
    val_scores = [r["val_score"] for r in fold_results]
    test_scores = [r["test_score"] for r in fold_results]
    test_f1s = [r["test_f1"] for r in fold_results]
    all_y_true = [y for r in fold_results for y in r["test_y_true"]]
    all_y_pred = [y for r in fold_results for y in r["test_y_pred"]]
    num_classes = 2 if meta["task_type"] == "binary_rocauc" else meta["out_channels"]
    conf_mat = confusion_matrix(all_y_true, all_y_pred, labels=list(range(num_classes))).tolist()
    metric_name = "roc_auc" if meta["task_type"] == "binary_rocauc" else "accuracy"

    if variant_name is None:
        variant_name = (
            f"pool={cfg['pooling']}_L={cfg['num_layers']}_H={cfg['hidden_dim']}"
            f"_feat={cfg['feature_mode']}_do={cfg['dropout']}_bn={int(cfg['use_bn'])}_res={int(cfg['use_residual'])}"
        )

    model_tag = model_cls.__name__.lower() if model_cls is not None else cfg["model"]

    result = {
        "ablation": ablation_name,
        "variant": variant_name,
        "model_tag": model_tag,
        "config": cfg,
        "dataset_meta": {
            "dataset_name": meta["dataset_name"],
            "source": meta["source"],
            "task_type": meta["task_type"],
            "in_channels": meta["in_channels"],
            "out_channels": meta["out_channels"],
            "num_graphs": meta["num_graphs"],
        },
        "metrics": {
            "metric_name": metric_name,
            "val_mean": float(np.mean(val_scores)),
            "val_std": float(np.std(val_scores)),
            "test_mean": float(np.mean(test_scores)),
            "test_std": float(np.std(test_scores)),
            "test_f1_mean": float(np.mean(test_f1s)),
            "test_f1_std": float(np.std(test_f1s)),
            "fold_val_scores": [float(s) for s in val_scores],
            "fold_test_scores": [float(s) for s in test_scores],
            "fold_test_f1": [float(s) for s in test_f1s],
            "confusion_matrix": conf_mat,
        },
        "efficiency": {
            "num_params": int(num_params or 0),
            "avg_epoch_time_sec": float(np.mean([r["avg_epoch_time_sec"] for r in fold_results])),
            "avg_epochs_run": float(np.mean([r["epochs_run"] for r in fold_results])),
            "total_time_sec": float(total_time),
            "device": str(device),
        },
        "history": {
            "train_loss_mean": _pad_and_mean([r["train_losses"] for r in fold_results]),
            "train_score_mean": _pad_and_mean([r["train_scores"] for r in fold_results]),
            "val_loss_mean": _pad_and_mean([r["val_losses"] for r in fold_results]),
            "val_score_mean": _pad_and_mean([r["val_scores"] for r in fold_results]),
        },
    }

    if save:
        results_dir = Path(cfg["results_dir"])
        results_dir.mkdir(parents=True, exist_ok=True)
        filename = _slugify(f"{ablation_name}__{cfg['dataset']}__{model_tag}__{variant_name}") + ".json"
        out_path = results_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        result["result_file"] = str(out_path)

    if verbose:
        print(
            f"[{ablation_name} | {cfg['dataset']} | {model_tag} | {variant_name}] "
            f"Val {metric_name}: {result['metrics']['val_mean']:.4f} ± {result['metrics']['val_std']:.4f} | "
            f"Test {metric_name}: {result['metrics']['test_mean']:.4f} ± {result['metrics']['test_std']:.4f} | "
            f"Macro-F1: {result['metrics']['test_f1_mean']:.4f} ± {result['metrics']['test_f1_std']:.4f} | "
            f"Params: {result['efficiency']['num_params']:,} | Time: {total_time:.1f}s"
        )

    return result


def result_to_row(res: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a result dict into a single row for Pandas analysis."""
    cfg = res["config"]
    m = res["metrics"]
    e = res["efficiency"]
    return {
        "ablation": res["ablation"],
        "variant": res["variant"],
        "dataset": cfg["dataset"],
        "model": res.get("model_tag", cfg["model"]),
        "pooling": cfg["pooling"],
        "num_layers": cfg["num_layers"],
        "hidden_dim": cfg["hidden_dim"],
        "feature_mode": cfg["feature_mode"],
        "dropout": cfg["dropout"],
        "use_bn": cfg["use_bn"],
        "use_residual": cfg["use_residual"],
        "metric": m["metric_name"],
        "val_mean": m["val_mean"],
        "val_std": m["val_std"],
        "test_mean": m["test_mean"],
        "test_std": m["test_std"],
        "test_f1_mean": m.get("test_f1_mean", float("nan")),
        "test_f1_std": m.get("test_f1_std", float("nan")),
        "num_params": e["num_params"],
        "avg_epoch_time_sec": e["avg_epoch_time_sec"],
        "total_time_sec": e["total_time_sec"],
        "result_file": res.get("result_file", ""),
    }


def run_ablation(
    ablation: str,
    dataset: str = DEFAULT_CONFIG["dataset"],
    model: str = DEFAULT_CONFIG["model"],
    *,
    model_cls: Optional[Type[nn.Module]] = None,
    save: bool = True,
    verbose: bool = True,
    **base_overrides: Any,
) -> pd.DataFrame:
    """Run all variants of a registered ablation and return a Pandas summary DataFrame."""
    base_cfg = get_config(dataset=dataset, model=model, **base_overrides)
    variants = get_ablation_configs(ablation, base_cfg)

    rows = []
    for variant_name, variant_cfg in variants:
        res = run_experiment(
            variant_cfg,
            model_cls=model_cls,
            ablation_name=ablation,
            variant_name=variant_name,
            save=save,
            verbose=verbose,
        )
        rows.append(result_to_row(res))

    return pd.DataFrame(rows)


def load_results(results_dir: str = "results") -> pd.DataFrame:
    """Load all saved JSON result files from `results_dir` into a Pandas DataFrame."""
    path = Path(results_dir)
    if not path.exists():
        return pd.DataFrame()

    rows = []
    for json_file in sorted(path.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            res = json.load(f)
        res["result_file"] = str(json_file)
        rows.append(result_to_row(res))

    return pd.DataFrame(rows)


def sanity_check(
    dataset: str = "MUTAG",
    model: str = DEFAULT_CONFIG["model"],
    *,
    model_cls: Optional[Type[nn.Module]] = None,
    num_graphs: int = 8,
    overfit_epochs: int = 60,
    **overrides: Any,
) -> Dict[str, Any]:
    """Run a fast 3-step debugging check (inspired by Lecture Exercise 3):
    1. Forward pass & output shape / NaN check
    2. Backward pass & gradient flow check
    3. Tiny-subset overfit check (can the model memorize a handful of graphs?)
    """
    from torch_geometric.loader import DataLoader

    cfg = get_config(dataset=dataset, model=model, **overrides)
    device = resolve_device(cfg["device"])
    set_seed(cfg["seed"])

    data_list, meta = load_dataset(
        dataset_name=cfg["dataset"],
        feature_mode=cfg["feature_mode"],
        data_dir=cfg["data_dir"],
    )

    # Pick a small balanced subset when possible
    subset = data_list[:num_graphs]
    if meta["task_type"] == "multiclass_acc":
        by_class: Dict[int, List[Any]] = {}
        for g in data_list:
            by_class.setdefault(int(g.y.item()), []).append(g)
        balanced = []
        per_class = max(1, num_graphs // max(len(by_class), 1))
        for cls_graphs in by_class.values():
            balanced.extend(cls_graphs[:per_class])
        subset = balanced[:num_graphs]

    loader = DataLoader(subset, batch_size=len(subset), shuffle=False)
    batch = next(iter(loader)).to(device)

    def _make_model(model_cfg: Dict[str, Any]) -> nn.Module:
        if model_cls is not None:
            return model_cls(meta["in_channels"], meta["out_channels"], model_cfg).to(device)
        return build_model(model_cfg["model"], meta["in_channels"], meta["out_channels"], model_cfg).to(device)

    model_tag = model_cls.__name__ if model_cls is not None else cfg["model"].upper()
    print(f"\n=== Sanity Check: {model_tag} on {cfg['dataset']} ({len(subset)} graphs) ===")

    # 1. Forward pass & output shape check
    net = _make_model(cfg)
    net.train()
    logits = net(batch.x, batch.edge_index, batch.batch)
    expected_shape = (batch.num_graphs, meta["out_channels"])
    assert tuple(logits.shape) == expected_shape, (
        f"Output shape mismatch: got {tuple(logits.shape)}, expected {expected_shape}"
    )
    assert torch.isfinite(logits).all(), "Forward pass produced NaN or Inf values!"
    print(f"[PASS] 1. Forward pass: output shape {tuple(logits.shape)}, all values finite.")

    # 2. Backward pass & gradient flow check
    loss, _ = _compute_loss_and_score(logits, batch.y, meta["task_type"])
    loss.backward()
    trainable_params = [p for p in net.parameters() if p.requires_grad]
    grads_present = sum(1 for p in trainable_params if p.grad is not None and p.grad.abs().sum() > 0)
    grads_finite = all(torch.isfinite(p.grad).all() for p in trainable_params if p.grad is not None)
    assert grads_present > 0, "No non-zero gradients flowed during backward pass!"
    assert grads_finite, "Backward pass produced NaN or Inf gradients!"
    print(
        f"[PASS] 2. Backward pass: {grads_present}/{len(trainable_params)} parameter tensors "
        "received finite non-zero gradients."
    )

    # 3. Tiny-subset overfit check (disable dropout / weight decay for pure capacity check)
    overfit_cfg = {**cfg, "dropout": 0.0, "weight_decay": 0.0}
    set_seed(cfg["seed"])
    overfit_net = _make_model(overfit_cfg)
    optimizer = torch.optim.Adam(overfit_net.parameters(), lr=0.01)

    initial_loss = None
    final_loss = None
    final_score = 0.0
    for _ in range(overfit_epochs):
        overfit_net.train()
        optimizer.zero_grad()
        out = overfit_net(batch.x, batch.edge_index, batch.batch)
        step_loss, step_score = _compute_loss_and_score(out, batch.y, meta["task_type"])
        if initial_loss is None:
            initial_loss = float(step_loss.item())
        step_loss.backward()
        optimizer.step()
        final_loss = float(step_loss.item())
        final_score = float(step_score)

    overfit_ok = (final_loss is not None and initial_loss is not None and final_loss < initial_loss * 0.6)
    status = "PASS" if overfit_ok else "WARN"
    print(
        f"[{status}] 3. Tiny-subset overfit ({overfit_epochs} epochs): "
        f"loss {initial_loss:.4f} -> {final_loss:.4f}, train score = {final_score:.4f}"
    )

    return {
        "model": model_tag,
        "dataset": cfg["dataset"],
        "output_shape": tuple(logits.shape),
        "grads_present": grads_present,
        "num_param_tensors": len(trainable_params),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "final_score": final_score,
        "overfit_ok": overfit_ok,
    }


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: '{v}'")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GNN Graph Classification Pipeline (Project 27)"
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_CONFIG["dataset"])
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_CONFIG["model"],
        choices=sorted(MODEL_REGISTRY.keys()),
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default=None,
        choices=sorted(list(ABLATION_REGISTRY.keys()) + ["all"]),
        help="Optional: run a registered ablation study (or 'all').",
    )
    parser.add_argument(
        "--sanity_check",
        action="store_true",
        help="Run fast forward/backward/tiny-overfit debugging checks and exit.",
    )
    parser.add_argument("--pooling", type=str, default=DEFAULT_CONFIG["pooling"])
    parser.add_argument("--num_layers", type=int, default=DEFAULT_CONFIG["num_layers"])
    parser.add_argument("--hidden_dim", type=int, default=DEFAULT_CONFIG["hidden_dim"])
    parser.add_argument("--feature_mode", type=str, default=DEFAULT_CONFIG["feature_mode"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    parser.add_argument("--use_bn", type=_str2bool, default=DEFAULT_CONFIG["use_bn"])
    parser.add_argument("--use_residual", type=_str2bool, default=DEFAULT_CONFIG["use_residual"])
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_CONFIG["weight_decay"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["patience"])
    parser.add_argument("--num_folds", type=int, default=DEFAULT_CONFIG["num_folds"])
    parser.add_argument("--val_ratio", type=float, default=DEFAULT_CONFIG["val_ratio"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--device", type=str, default=DEFAULT_CONFIG["device"])
    parser.add_argument("--data_dir", type=str, default=DEFAULT_CONFIG["data_dir"])
    parser.add_argument("--results_dir", type=str, default=DEFAULT_CONFIG["results_dir"])
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    overrides = {
        "dataset": args.dataset,
        "model": args.model,
        "pooling": args.pooling,
        "num_layers": args.num_layers,
        "hidden_dim": args.hidden_dim,
        "feature_mode": args.feature_mode,
        "dropout": args.dropout,
        "use_bn": args.use_bn,
        "use_residual": args.use_residual,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "num_folds": args.num_folds,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "device": args.device,
        "data_dir": args.data_dir,
        "results_dir": args.results_dir,
    }

    if args.sanity_check:
        sanity_check(**overrides)
    elif args.ablation == "all":
        for name in sorted(ABLATION_REGISTRY.keys()):
            print(f"\n=== Running ablation: {name} ===")
            run_ablation(ablation=name, **overrides)
    elif args.ablation is not None:
        run_ablation(ablation=args.ablation, **overrides)
    else:
        run_experiment(**overrides)


if __name__ == "__main__":
    main()
