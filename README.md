# Project 27: Graph Neural Networks for Graph Classification

---

## Repository Structure

```text
DL27/
├── run.py                  # Main entry point (training, evaluation, ablations, JSON logging)
├── config.py               # Shared default hyperparameters for fair comparisons
├── data.py                 # TUDataset & OGB loaders, feature modes, deterministic k-fold splits
├── pooling.py              # Shared global pooling helper (mean / sum / max / attention)
├── evaluate.py             # Loads results/*.json -> summary CSV & comparison plots
├── models/                 # One file per GNN model (no merge conflicts)
│   ├── __init__.py         # MODEL_REGISTRY: "gcn", "sage", "gin"
│   ├── gcn.py              # GCN template
│   ├── graphsage.py        # GraphSAGE template
│   └── gin.py              # GIN template
├── ablations/              # One file per ablation study (config variants)
│   ├── __init__.py         # ABLATION_REGISTRY: "pooling", "depth", "features", "regularization"
│   ├── pooling.py
│   ├── depth.py
│   ├── features.py
│   └── regularization.py
├── notebooks/              # Working notebooks for JupyterLab
│   └── demo.ipynb          # Starter template for running experiments & plotting
└── results/                # Uniform JSON result files per run
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

*(Optional: if we later evaluate on `ogbg-molhiv`, install `pip install ogb`.)*

---

## Quickstart

### From the Terminal
```bash
# Fast debugging sanity check (forward shape, backward gradients, tiny-subset overfit)
python run.py --dataset MUTAG --model gcn --sanity_check

# Single experiment with default config (logs Accuracy, Macro-F1, Confusion Matrix & curves)
python run.py --dataset MUTAG --model gcn

# Run a full ablation study (pooling | depth | features | regularization | all)
python run.py --dataset PROTEINS --model gcn --ablation pooling

# Override individual hyperparameters
python run.py --dataset PROTEINS --model gcn --pooling sum --num_layers 5 --use_residual true

# Generate summary table (results/summary.csv) and comparison plots (results/plots/)
python evaluate.py
```

### From JupyterLab
```bash
jupyter lab
```
Open `notebooks/demo.ipynb` or duplicate it as your own analysis notebook (e.g., `notebooks/exp_gin.ipynb`).

---

## Team Workflow

### 1. Implementing a Model (`models/gcn.py`, `models/graphsage.py`, `models/gin.py`)
Each model class implements the same interface so `run.py` and all ablations work out of the box:
- `__init__(self, in_channels: int, out_channels: int, config: dict)`
  - Should respect `num_layers`, `hidden_dim`, `pooling` (using `GlobalPooling` from `pooling.py`), `dropout`, `use_bn`, and `use_residual`.
- `forward(self, x, edge_index, batch) -> Tensor` returning graph-level logits of shape `[batch_size, out_channels]`.

Test immediately with:
```bash
python run.py --dataset MUTAG --model gcn --sanity_check
python run.py --dataset MUTAG --model gcn   # or sage / gin
```

### 2. Customizing & Running Ablations (`ablations/*.py`)
Each file in `ablations/` defines `get_variants(base_config)` returning a list of `(variant_name, config)` pairs. Once all three models are merged, each ablation can be run across all models with identical splits and hyperparameters:
```bash
python run.py --dataset PROTEINS --model gcn  --ablation pooling
python run.py --dataset PROTEINS --model sage --ablation pooling
python run.py --dataset PROTEINS --model gin  --ablation pooling
```

### 3. Git Guidelines (Avoiding Merge Conflicts)
- Each team member edits only their own file in `models/` and `ablations/`, plus their **own notebook** under `notebooks/`.
- Datasets (`data/`), virtual environments (`.venv/`), and checkpoints (`*.pt`) are ignored via `.gitignore`.
- Result JSONs in `results/` are small text files and can be committed for shared analysis.
