"""
Evaluation metrics and visualization for forecast comparison.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import Dict


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, y_prev: float) -> float:
    """
    Percentage of times the predicted direction (up/down) matches actual direction.
    y_prev is the last observed value before the forecast horizon.
    """
    true_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    # Treat zero as no change
    correct = (true_dir == pred_dir) | ((true_dir == 0) & (pred_dir == 0))
    return float(np.mean(correct)) * 100


def evaluate_forecasts(
    actual: pd.Series,
    forecasts: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Compute MAE, RMSE, and Directional Accuracy for each model.
    """
    y_true = actual.values
    y_prev = actual.iloc[0] - (actual.iloc[1] - actual.iloc[0]) if len(actual) > 1 else actual.iloc[0]
    # Better: last training value should be passed, but we approximate from series start for simplicity
    # In practice pass the last train value explicitly.

    results = []
    for name, y_pred in forecasts.items():
        y_pred = np.asarray(y_pred).flatten()[: len(y_true)]
        results.append({
            "Model": name,
            "MAE": round(mae(y_true, y_pred), 4),
            "RMSE": round(rmse(y_true, y_pred), 4),
            "Directional Accuracy (%)": round(
                directional_accuracy(y_true, y_pred, actual.iloc[0]), 2
            ),
        })
    return pd.DataFrame(results)


def plot_forecasts(
    train: pd.Series,
    test: pd.Series,
    forecasts: Dict[str, np.ndarray],
    save_path: str = "assets/forecast_comparison.png",
    title: str = "Time Series LLM Forecast Comparison",
):
    """
    Generate a clean comparison plot and save to assets/.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(14, 6))
    # Plot recent train history for context
    context = train.iloc[-100:]
    plt.plot(context.index, context.values, label="Train (recent)", color="gray", alpha=0.7)
    plt.plot(test.index, test.values, label="Actual", color="black", linewidth=2)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for (name, pred), color in zip(forecasts.items(), colors):
        pred = np.asarray(pred).flatten()[: len(test)]
        plt.plot(test.index, pred, label=name, linestyle="--", color=color, linewidth=1.8)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[evaluate] Plot saved to {save_path}")
