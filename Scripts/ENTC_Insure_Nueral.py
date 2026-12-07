import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from contextlib import redirect_stdout
from datetime import datetime

import tkinter as tk
from tkinter import ttk

import psutil
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Note on VS Code / Matplotlib backend:
# If running directly in Python on Windows 11, TkAgg provides an interactive window.
# Close the tabbed figure window when finished so plt.show() / mainloop returns control to PowerShell.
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
PREPARED_DIR = BASE_DIR / "prepared_data"


# -------------------------------------------------------------------------
# 1. Dynamic MLP Architecture (Adapted from COSC 3337 Week 11 Notebook)
# -------------------------------------------------------------------------
class DynamicMLP(nn.Module):
    def __init__(self, num_inputs: int, num_hidden_layers: int, nodes_per_layer: int):
        super().__init__()
        if num_hidden_layers not in (1, 2, 3):
            raise ValueError("num_hidden_layers must be 1, 2, or 3.")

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
# 2. Load Preprocessed Train / Validation / Test Splits from prepared_data
# -------------------------------------------------------------------------
def load_prepared_data(prepared_dir: str | Path = PREPARED_DIR):
    resolved_dir = Path(prepared_dir)
    if not resolved_dir.is_absolute():
        resolved_dir = BASE_DIR / resolved_dir

    X_train_df = pd.read_csv(resolved_dir / "X_train.csv", index_col="row_id")
    y_train_s = pd.read_csv(resolved_dir / "y_train.csv", index_col="row_id")["charges"]

    X_val_df = pd.read_csv(resolved_dir / "X_val.csv", index_col="row_id")
    y_val_s = pd.read_csv(resolved_dir / "y_val.csv", index_col="row_id")["charges"]

    X_test_df = pd.read_csv(resolved_dir / "X_test.csv", index_col="row_id")
    y_test_s = pd.read_csv(resolved_dir / "y_test.csv", index_col="row_id")["charges"]

    assert X_train_df.columns.equals(X_val_df.columns)
    assert X_train_df.columns.equals(X_test_df.columns)

    # X splits are already scaled from training data; keep exact column order
    X_train = X_train_df.values.astype(np.float32)
    X_val = X_val_df.values.astype(np.float32)
    X_test = X_test_df.values.astype(np.float32)

    # Targets remain in raw dollars; standardize y strictly using training target statistics
    y_train_raw = y_train_s.values.astype(np.float32).reshape(-1, 1)
    y_val_raw = y_val_s.values.astype(np.float32).reshape(-1, 1)
    y_test_raw = y_test_s.values.astype(np.float32).reshape(-1, 1)

    y_mean = float(y_train_raw.mean())
    y_std = float(y_train_raw.std()) + 1e-8
    y_train_norm = (y_train_raw - y_mean) / y_std

    return (
        torch.tensor(X_train),
        torch.tensor(y_train_norm),
        torch.tensor(X_val),
        y_val_raw,
        torch.tensor(X_test),
        y_test_raw,
        y_mean,
        y_std,
        X_train.shape[1],
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    residuals = y_t - y_p
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


# -------------------------------------------------------------------------
# 3. Worker Function: Train on Train, Select via Validation, Evaluate Test
# -------------------------------------------------------------------------
def train_and_evaluate_instance(config: dict, data_bundle: tuple, epochs: int = 150, batch_size: int = 64) -> dict:
    (
        X_train,
        y_train_norm,
        X_val,
        y_val_raw,
        X_test,
        y_test_raw,
        y_mean,
        y_std,
        num_inputs,
    ) = data_bundle

    lr = config["lr"]
    hidden_layers = config["hidden_layers"]
    nodes = config["nodes"]

    # Local generator per thread for deterministic reproducibility
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)

    model = DynamicMLP(num_inputs=num_inputs, num_hidden_layers=hidden_layers, nodes_per_layer=nodes)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    train_dataset = TensorDataset(X_train, y_train_norm)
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

    # Validation evaluation for candidate model selection
    model.eval()
    with torch.inference_mode():
        val_preds_norm = model(X_val).numpy()
        test_preds_norm = model(X_test).numpy()

    val_preds_raw = (val_preds_norm * y_std + y_mean).flatten()
    test_preds_raw = (test_preds_norm * y_std + y_mean).flatten()

    val_metrics = compute_metrics(y_val_raw, val_preds_raw)
    test_metrics = compute_metrics(y_test_raw, test_preds_raw)

    return {
        "name": f"Layers={hidden_layers} | Nodes={nodes} | LR={lr}",
        "hidden_layers": hidden_layers,
        "nodes": nodes,
        "lr": lr,
        "model": model,
        "val_rmse": val_metrics["rmse"],
        "val_mae": val_metrics["mae"],
        "val_r2": val_metrics["r2"],
        "test_rmse": test_metrics["rmse"],
        "test_mae": test_metrics["mae"],
        "test_r2": test_metrics["r2"],
        "y_val_true": y_val_raw.flatten(),
        "y_val_pred": val_preds_raw,
        "y_test_true": y_test_raw.flatten(),
        "y_test_pred": test_preds_raw,
        "loss_history": loss_history,
    }


# -------------------------------------------------------------------------
# 4. Ordered Output & Plotting Function (Grouped Figures)
# -------------------------------------------------------------------------

OUTPUT_FIG_MLPNN_DIR = BASE_DIR / "figures" / "Nueral Network Graphs"


def _save_figure(
    fig: matplotlib.figure.Figure,
    group_label: str,
    plot_kind: str,
    formats: tuple[str, ...] = ("pdf", "svg", "png"),
    output_dir: Path = OUTPUT_FIG_MLPNN_DIR,
    dpi: int = 300,
) -> list[Path]:
    """Save a Matplotlib figure to one or more vector/raster file formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = (
        f"{group_label}_{plot_kind}"
        .lower()
        .replace("|", "")
        .replace("/", "_per_")
        .replace(" ", "_")
    )
    safe_stem = "_".join(filter(None, safe_stem.split("_")))

    saved_paths = []
    for ext in formats:
        ext_clean = ext.lstrip(".").lower()
        out_path = output_dir / f"{safe_stem}.{ext_clean}"
        fig.savefig(out_path, format=ext_clean, dpi=dpi, bbox_inches="tight")
        saved_paths.append(out_path)
    return saved_paths


def _create_loss_figure(results_registry: dict, group_keys: list, group_label: str, ncols: int = 2):
    n_items = len(group_keys)
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.4 * nrows), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.125, wspace=0.01, hspace=0.01)
    fig.suptitle(f"{group_label} — Training MSE Loss", fontsize=13, fontweight="bold")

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

    _save_figure(fig, group_label, "training_mse_loss", formats=("pdf", "svg", "png"))
    print(fig)
    return fig


def _create_pred_figure(results_registry: dict, group_keys: list, group_label: str, ncols: int = 2):
    n_items = len(group_keys)
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.6 * nrows), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.125, wspace=0.01, hspace=0.01)
    fig.suptitle(f"{group_label} — Validation Actual vs. Predicted Charges", fontsize=13, fontweight="bold")

    axes_flat = np.atleast_1d(axes).ravel()

    for idx, key in enumerate(group_keys):
        res = results_registry[key]
        ax = axes_flat[idx]
        ax.scatter(res["y_val_true"], res["y_val_pred"], alpha=0.55, s=16, color="#2ca02c")
        min_val = min(res["y_val_true"].min(), res["y_val_pred"].min())
        max_val = max(res["y_val_true"].max(), res["y_val_pred"].max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.3, label="Ideal Fit")
        ax.set_title(f"LR={res['lr']} — Val Actual vs. Pred (R2={res['val_r2']:.3f})", fontsize=10)
        ax.set_xlabel("Actual Charges ($)")
        ax.set_ylabel("Predicted Charges ($)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    for j in range(n_items, len(axes_flat)):
        axes_flat[j].set_visible(False)

    _save_figure(fig, group_label, "val_actual_vs_pred", formats=("pdf", "svg", "png"))
    print(fig)
    return fig


def show_figures_in_tabs(
    named_figures: list[tuple[str, matplotlib.figure.Figure]],
    window_title: str = "MLP Grid Search Figures",
):
    """Display multiple Matplotlib figures inside a single MATLAB-style tabbed Tk window."""
    if not named_figures:
        return

    root = tk.Tk()
    root.title(window_title)
    root.geometry("1360x860")

    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True)

    for tab_title, fig in named_figures:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text=tab_title)

        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()

        toolbar = NavigationToolbar2Tk(canvas, tab)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _on_close():
        for _, fig in named_figures:
            plt.close(fig)
        root.quit()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


LOG_DIR = BASE_DIR / "logs"


class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _print_group_stats(heading: str, subset_results: list[dict]):
    """Print Avg, Avg (w/o LR=1), Highest, Highest (w/o LR = 1), Lowest, and Lowest (w/o LR=1) per metric."""
    filtered_results = [r for r in subset_results if r["lr"] != 1.0]
    print(f"\n{heading} (n={len(subset_results)}, n={len(filtered_results)})")
    if not subset_results:
        print("  No runs available for this group.")
        return

    metric_specs = [
        ("Val RMSE", "val_rmse", "$"),
        ("Val MAE", "val_mae", "$"),
        ("Val R2", "val_r2", ""),
        ("Test RMSE", "test_rmse", "$"),
        ("Test MAE", "test_mae", "$"),
        ("Test R2", "test_r2", ""),
    ]

    for label, field, prefix in metric_specs:
        vals = np.asarray([r[field] for r in subset_results], dtype=np.float64)
        avg_val = float(np.mean(vals))
        high_val = float(np.max(vals))
        low_val = float(np.min(vals))

        if filtered_results:
            f_vals = np.asarray([r[field] for r in filtered_results], dtype=np.float64)
            f_avg_val = float(np.mean(f_vals))
            f_max_val = float(np.max(f_vals))
            f_low_val = float(np.min(f_vals))
        else:
            f_avg_val = float("nan")
            f_max_val = float("nan")
            f_low_val = float("nan")

        if prefix == "$":
            print(
                f"  {label:10s} -> Avg: ${avg_val:10,.2f} | "
                f"Avg (w/o LR=1): ${f_avg_val:10,.2f} | "
                f"Highest: ${high_val:10,.2f} | "
                f"Highest (w/o LR=1): ${f_max_val:10,.2f} | "
                f"Lowest: ${low_val:10,.2f} | "
                f"Lowest (w/o LR=1): ${f_low_val:10,.2f}"
            )
        else:
            print(
                f"  {label:10s} -> Avg: {avg_val:7.4f}  | "
                f"Avg (w/o LR=1): {f_avg_val:7.4f}  | "
                f"Highest: {high_val:7.4f}  | "
                f"Highest (w/o LR=1): {f_max_val:7.4f}  | "
                f"Lowest: {low_val:7.4f}  | "
                f"Lowest (w/o LR=1): {f_low_val:7.4f}"
            )


def display_results_in_order(
    results_registry: dict,
    ordered_keys: list,
    layer_options: list,
    node_options: list,
    y_mean: float,
    y_val_raw: np.ndarray,
    y_test_raw: np.ndarray,
    runtime_summary: str = "",
    Plot_Print: bool = True,
    save_log: bool = True,
):
    val_baseline = compute_metrics(y_val_raw, np.full_like(y_val_raw, y_mean))
    test_baseline = compute_metrics(y_test_raw, np.full_like(y_test_raw, y_mean))

    # Select best candidate strictly by lowest Validation RMSE (tie-breaker: Validation MAE, then higher R2)
    best_key = min(
        ordered_keys,
        key=lambda k: (
            results_registry[k]["val_rmse"],
            results_registry[k]["val_mae"],
            -results_registry[k]["val_r2"],
        ),
    )
    best_res = results_registry[best_key]

    run_dt = datetime.now()
    run_stamp_file = run_dt.strftime("%Y-%m-%d_%H-%M-%S")
    run_stamp_text = run_dt.strftime("%Y-%m-%d %H:%M:%S")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"mlp_validation_results_{run_stamp_file}.txt"
    log_handle = open(log_file, "w", encoding="utf-8") if save_log else None
    target_stream = _TeeStream(sys.stdout, log_handle) if log_handle else sys.stdout

    try:
        with redirect_stdout(target_stream):
            if runtime_summary:
                print(runtime_summary)

            print("\n" + "=" * 96)
            print(f"Python {sys.version.split()[0]} | GIL Enabled: {getattr(sys, '_is_gil_enabled', lambda: True)()}")
            print("VALIDATION MODEL SELECTION SUMMARY (PREPROCESSED DATA)")
            print("=" * 96 + "\n")
            print(
                f"Naïve Mean Baseline (Train Mean=${y_mean:,.2f}) | "
                f"Val RMSE: ${val_baseline['rmse']:10,.2f}, MAE: ${val_baseline['mae']:10,.2f}, R2: {val_baseline['r2']:7.4f} | "
                f"Test RMSE: ${test_baseline['rmse']:10,.2f}, MAE: ${test_baseline['mae']:10,.2f}, R2: {test_baseline['r2']:7.4f}"
            )
            print("-" * 96)

            for idx, key in enumerate(ordered_keys, start=1):
                res = results_registry[key]
                marker = " <-- SELECTED (Best Val RMSE)" if key == best_key else ""
                print(
                    f"[{idx:2d}/{len(ordered_keys)}] {res['name']:32s} | "
                    f"Val RMSE: ${res['val_rmse']:10,.2f} | "
                    f"Val MAE: ${res['val_mae']:10,.2f} | "
                    f"Val R2: {res['val_r2']:7.4f}{marker}"
                )

            print("-" * 96)
            print(
                f"FINAL HELD-OUT TEST EVALUATION ({best_res['name']}) -> "
                f"Test RMSE: ${best_res['test_rmse']:10,.2f} | "
                f"Test MAE: ${best_res['test_mae']:10,.2f} | "
                f"Test R2: {best_res['test_r2']:7.4f}"
            )

            print("\n" + "=" * 96)
            print("METRIC SUMMARY BY CHANGED VARIABLE (AVG / AVG W/O LR=1 / HIGHEST / HIGHEST W/O LR=1 / LOWEST / LOWEST W/O LR=1)")
            print("=" * 96)

            all_results = [results_registry[k] for k in ordered_keys]

            for h in layer_options:
                layer_results = [r for r in all_results if r["hidden_layers"] == h]
                _print_group_stats(f"Layer {h} overall stats:", layer_results)

                for n in node_options:
                    layer_node_results = [r for r in layer_results if r["nodes"] == n]
                    _print_group_stats(f"Layer {h} Node = {n} overall stats:", layer_node_results)

            total_figs = len(layer_options) * len(node_options) * 2
            print(f"\nGenerating {total_figs} separate figures (Layer -> Node -> Loss / Actual vs. Pred)...")
            print(f"Run completed at: {run_stamp_text}")

            if save_log:
                print(f"Saved results log to: {log_file}")
    finally:
        if log_handle:
            log_handle.close()

    tabbed_figs = []

    for h in layer_options:
        layer_word = "1 Hidden Layer" if h == 1 else f"{h} Hidden Layers"
        for n in node_options:
            subset_keys = [
                k
                for k in ordered_keys
                if results_registry[k]["hidden_layers"] == h and results_registry[k]["nodes"] == n
            ]
            group_label = f"{layer_word} | {n} Nodes/Layer"
            loss_fig = _create_loss_figure(results_registry, subset_keys, group_label)
            pred_fig = _create_pred_figure(results_registry, subset_keys, group_label)

            short_tag = f"{h}L-{n}N"
            tabbed_figs.append((f"{short_tag} Loss", loss_fig))
            tabbed_figs.append((f"{short_tag} Pred", pred_fig))

    if Plot_Print:
        show_figures_in_tabs(tabbed_figs)
    else:
        for _, fig in tabbed_figs:
            plt.close(fig)


# -------------------------------------------------------------------------
# 5. Main Execution: Memory-Aware Multi-Threading
# -------------------------------------------------------------------------
if __name__ == "__main__":
    data_bundle = load_prepared_data(PREPARED_DIR)
    _, _, _, y_val_raw, _, y_test_raw, y_mean, _, _ = data_bundle

    learning_rates = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125]
    layer_options = [1, 2, 3]
    node_options = [2, 4, 8, 16, 32, 64]  # number of nodes per layer

    # Ordered list of all configurations across layers, nodes, and learning rates
    configurations = [
        {"hidden_layers": h, "nodes": n, "lr": lr}
        for h in layer_options
        for n in node_options
        for lr in learning_rates
    ]
    ordered_keys = [
        f"L{cfg['hidden_layers']}_N{cfg['nodes']}_LR{cfg['lr']}" for cfg in configurations
    ]

    # Check available system RAM and scale worker count across tiers (up to 32 CPUs and 5.0 GB)
    # Main be different to different machines if less like 16 and the smallest could used is 1 core.
    avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    logical_cpus = os.cpu_count() or 32
    worker_cap = min(32, logical_cpus)

    if avail_ram_gb >= 5.0:
        max_workers = worker_cap                     # Full ceiling (up to 32; 16; 8; 6)
    elif avail_ram_gb >= 3.5:
        max_workers = max(1, worker_cap // 2)        # Half ceiling (up to 16; 8; 4; 3)
    elif avail_ram_gb >= 2.5:
        max_workers = max(1, worker_cap // 4)        # Quarter ceiling (up to 8; 4; 2; 2/1)
    elif avail_ram_gb >= 1.5:
        max_workers = max(1, worker_cap // 8)        # Eighth ceiling (up to 4; 2; 1; 1)
    else:
        max_workers = max(1, worker_cap // 16)       # Sixteenth ceiling (up to 2; 1; 1; 1)

    runtime_summary = (
        f"Available RAM: {avail_ram_gb:.2f} GB | Logical CPUs: {logical_cpus} -> "
        f"Running {len(configurations)} models with {max_workers} concurrent threads."
    )
    print(runtime_summary)

    # Dictionary housing all model results keyed deterministically
    model_directory = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            f"L{cfg['hidden_layers']}_N{cfg['nodes']}_LR{cfg['lr']}": executor.submit(
                train_and_evaluate_instance, cfg, data_bundle
            )
            for cfg in configurations
        }
        for key, future in futures.items():
            model_directory[key] = future.result()

    # Select best model on validation set, report held-out test metrics, and render grouped plots
    display_results_in_order(
        model_directory,
        ordered_keys,
        layer_options,
        node_options,
        y_mean,
        y_val_raw,
        y_test_raw,
        runtime_summary=runtime_summary,
    )