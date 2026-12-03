import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import psutil
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Note on VS Code / Matplotlib backend:
# If running directly in Python on Windows 11, TkAgg provides an interactive window.
# Close all 4 plot windows when finished so plt.show() returns control to PowerShell.
try:
    matplotlib.use("TkAgg")
except Exception:
    pass

# Set PyTorch intra-op threads to 1 per worker so workers don't thrash CPU cores
torch.set_num_threads(1)

SEED = 1969
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV = BASE_DIR / "dataset" / "mirichoi0218" / "insurance.csv"


# -------------------------------------------------------------------------
# 1. Dynamic MLP Architecture (Adapted from COSC 3337 Week 11 Notebook)
# -------------------------------------------------------------------------
class DynamicMLP(nn.Module):
    def __init__(self, num_inputs: int, num_hidden_layers: int, nodes_per_layer: int):
        super().__init__()
        if num_hidden_layers not in (1, 2):
            raise ValueError("num_hidden_layers must be 1 or 2.")

        layers = []
        in_features = num_inputs
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_features, nodes_per_layer))
            layers.append(nn.ReLU())
            in_features = nodes_per_layer

        # Regression output layer (1 continuous target: charges)
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# -------------------------------------------------------------------------
# 2. Data Loading & Dummy/Skeleton Preprocessing for insurance.csv
# -------------------------------------------------------------------------
def load_and_prepare_data(csv_path: str | Path = DEFAULT_CSV, test_ratio: float = 0.2):
    resolved_path = Path(csv_path)
    if not resolved_path.is_absolute():
        resolved_path = BASE_DIR / resolved_path

    df = pd.read_csv(resolved_path)

    # Skeleton encoding (replace with your external machine's preprocessed CSV when ready)
    df_encoded = pd.get_dummies(df, columns=["sex", "smoker", "region"], drop_first=True, dtype=np.float32)

    X = df_encoded.drop(columns=["charges"]).values.astype(np.float32)
    y = df_encoded["charges"].values.astype(np.float32).reshape(-1, 1)

    # Train/test split
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(X))
    split_idx = int(len(X) * (1 - test_ratio))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Standardize features & target based on training statistics (prevents gradient explosion with lr=1.0)
    x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8
    y_mean, y_std = y_train.mean(), y_train.std() + 1e-8

    X_train_norm = (X_train - x_mean) / x_std
    X_test_norm = (X_test - x_mean) / x_std
    y_train_norm = (y_train - y_mean) / y_std

    return (
        torch.tensor(X_train_norm),
        torch.tensor(y_train_norm),
        torch.tensor(X_test_norm),
        y_test,
        float(y_mean),
        float(y_std),
        X_train.shape[1],
    )


# -------------------------------------------------------------------------
# 3. Worker Function for Concurrent Training & Evaluation
# -------------------------------------------------------------------------
def train_and_evaluate_instance(config: dict, data_bundle: tuple, epochs: int = 150, batch_size: int = 64) -> dict:
    X_train, y_train, X_test, y_test_raw, y_mean, y_std, num_inputs = data_bundle
    lr = config["lr"]
    hidden_layers = config["hidden_layers"]
    nodes = config["nodes"]

    # Local generator per thread for deterministic reproducibility
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)

    model = DynamicMLP(num_inputs=num_inputs, num_hidden_layers=hidden_layers, nodes_per_layer=nodes)
    criterion = nn.MSELoss()
    # Using SGD as seen in Week 11 notebook (with gradient clipping for stability at high LRs)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    train_dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=gen)

    loss_history = []
    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item() * len(batch_y)
        loss_history.append(epoch_loss / len(train_dataset))

    # Evaluation on held-out test set
    model.eval()
    with torch.inference_mode():
        preds_norm = model(X_test).numpy()

    # Inverse-transform predictions back to dollar scale
    preds_raw = preds_norm * y_std + y_mean

    # Metrics: RMSE, MAE, R2
    residuals = y_test_raw - preds_raw
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_test_raw - np.mean(y_test_raw)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot))

    return {
        "name": f"Layers={hidden_layers} | LR={lr}",
        "hidden_layers": hidden_layers,
        "lr": lr,
        "nodes": nodes,
        "model": model,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "y_true": y_test_raw.flatten(),
        "y_pred": preds_raw.flatten(),
        "loss_history": loss_history,
    }


# -------------------------------------------------------------------------
# 4. Ordered Output & Plotting Function (4 Separate Figures)
# -------------------------------------------------------------------------
def _create_loss_figure(results_registry: dict, group_keys: list, layer_label: str, ncols: int = 2):
    n_items = len(group_keys)
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.4 * nrows), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.125, wspace=0.01, hspace=0.01)
    fig.suptitle(f"{layer_label} — Training MSE Loss", fontsize=13, fontweight="bold")

    axes_flat = np.atleast_1d(axes).ravel()

    for idx, key in enumerate(group_keys):
        res = results_registry[key]
        ax = axes_flat[idx]
        ax.plot(res["loss_history"], color="#1f77b4", linewidth=1.6)
        ax.set_title(f"LR={res['lr']} — Training MSE Loss", fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized MSE")
        ax.grid(True, alpha=0.3)

    for j in range(n_items, len(axes_flat)):
        axes_flat[j].set_visible(False)

    print(fig)
    return fig


def _create_pred_figure(results_registry: dict, group_keys: list, layer_label: str, ncols: int = 2):
    n_items = len(group_keys)
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.6 * nrows), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.125, wspace=0.01, hspace=0.01)
    fig.suptitle(f"{layer_label} — Actual vs. Predicted Charges", fontsize=13, fontweight="bold")

    axes_flat = np.atleast_1d(axes).ravel()

    for idx, key in enumerate(group_keys):
        res = results_registry[key]
        ax = axes_flat[idx]
        ax.scatter(res["y_true"], res["y_pred"], alpha=0.55, s=16, color="#2ca02c")
        min_val = min(res["y_true"].min(), res["y_pred"].min())
        max_val = max(res["y_true"].max(), res["y_pred"].max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.3, label="Ideal Fit")
        ax.set_title(f"LR={res['lr']} — Actual vs. Predicted (R2={res['r2']:.3f})", fontsize=10)
        ax.set_xlabel("Actual Charges ($)")
        ax.set_ylabel("Predicted Charges ($)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    for j in range(n_items, len(axes_flat)):
        axes_flat[j].set_visible(False)

    print(fig)
    return fig


def display_results_in_order(results_registry: dict, ordered_keys: list):
    print("\n" + "=" * 76)
    print(f"Python {sys.version.split()[0]} | GIL Enabled: {getattr(sys, '_is_gil_enabled', lambda: True)()}")
    print("ORDERED MODEL EVALUATION SUMMARY (COSC 3337 MLP TEST SKELETON)")
    print("=" * 76)

    for idx, key in enumerate(ordered_keys, start=1):
        res = results_registry[key]
        print(
            f"[{idx:2d}/{len(ordered_keys)}] {res['name']:20s} | "
            f"RMSE: ${res['rmse']:10,.2f} | "
            f"MAE: ${res['mae']:10,.2f} | "
            f"R2: {res['r2']:7.4f}"
        )

    layer_1_keys = [k for k in ordered_keys if results_registry[k]["hidden_layers"] == 1]
    layer_2_keys = [k for k in ordered_keys if results_registry[k]["hidden_layers"] == 2]

    print("\nGenerating 4 separate figures...")
    _create_loss_figure(results_registry, layer_1_keys, "1 Hidden Layer")
    _create_pred_figure(results_registry, layer_1_keys, "1 Hidden Layer")
    _create_loss_figure(results_registry, layer_2_keys, "2 Hidden Layers")
    _create_pred_figure(results_registry, layer_2_keys, "2 Hidden Layers")

    plt.show()


# -------------------------------------------------------------------------
# 5. Main Execution: Memory-Aware Multi-Threading (16 Cases)
# -------------------------------------------------------------------------
if __name__ == "__main__":
    data_bundle = load_and_prepare_data(DEFAULT_CSV)

    learning_rates = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125]
    layer_options = [1, 2]
    nodes_per_hidden_layer = 32  # Matches Week 11 MLP hidden unit count

    # Ordered list of all 16 configurations (2 layer counts x 8 learning rates)
    configurations = [
        {"hidden_layers": h, "lr": lr, "nodes": nodes_per_hidden_layer}
        for h in layer_options
        for lr in learning_rates
    ]
    ordered_keys = [f"L{cfg['hidden_layers']}_LR{cfg['lr']}" for cfg in configurations]

    # Check available system RAM and scale worker count across tiers
    avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    logical_cpus = os.cpu_count() or 16
    worker_cap = min(16, logical_cpus)

    if avail_ram_gb >= 4.0:
        max_workers = worker_cap                  # Full ceiling (up to 16)
    elif avail_ram_gb >= 2.5:
        max_workers = max(1, worker_cap // 2)     # Half ceiling (up to 8)
    elif avail_ram_gb >= 1.5:
        max_workers = max(1, worker_cap // 4)     # Quarter ceiling (up to 4)
    else:
        max_workers = max(1, worker_cap // 8)     # Eighth ceiling (up to 2)

    print(
        f"Available RAM: {avail_ram_gb:.2f} GB | Logical CPUs: {logical_cpus} -> "
        f"Running {len(configurations)} models with {max_workers} concurrent threads."
    )

    # Dictionary housing all model results keyed deterministically
    model_directory = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            f"L{cfg['hidden_layers']}_LR{cfg['lr']}": executor.submit(
                train_and_evaluate_instance, cfg, data_bundle
            )
            for cfg in configurations
        }
        for key, future in futures.items():
            model_directory[key] = future.result()

    # Print metrics and render all 4 plots in strict order
    display_results_in_order(model_directory, ordered_keys)