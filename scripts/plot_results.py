"""推定結果を可視化する補助関数。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from src.power_basis_kalman import power_basis


def plot_results(
    x: ArrayLike,
    y: ArrayLike,
    initial_size: int,
    true_coefficients: ArrayLike,
    initial_coefficients: ArrayLike,
    final_coefficients: ArrayLike,
    coefficient_history: Sequence[ArrayLike],
    output_path: str | Path,
) -> None:
    x_values, y_values = np.asarray(x), np.asarray(y)
    true_coefficients = np.asarray(true_coefficients)
    if true_coefficients.ndim == 1:
        true_coefficient_history = np.broadcast_to(
            true_coefficients, (x_values.size, true_coefficients.size)
        )
    elif true_coefficients.ndim == 2 and true_coefficients.shape[0] == x_values.size:
        true_coefficient_history = true_coefficients
    else:
        raise ValueError(
            "true_coefficients は係数ベクトルまたはサンプルごとの係数履歴にしてください。"
        )
    degree = true_coefficient_history.shape[1] - 1
    grid = np.linspace(x_values.min(), x_values.max(), 400)
    design = power_basis(grid, degree)
    sample_design = power_basis(x_values, degree)
    true_y = np.einsum("ij,ij->i", sample_design, true_coefficient_history)
    coefficients_vary = not np.allclose(
        true_coefficient_history, true_coefficient_history[0]
    )

    figure, axes = plt.subplots(2, 1, figsize=(9, 8), constrained_layout=True)
    axes[0].scatter(
        x_values[:initial_size], y_values[:initial_size], s=18, label="initial data"
    )
    axes[0].scatter(
        x_values[initial_size:],
        y_values[initial_size:],
        s=12,
        alpha=0.5,
        label="stream",
    )
    if coefficients_vary:
        axes[0].scatter(
            x_values,
            true_y,
            marker="x",
            s=18,
            linewidths=1,
            alpha=0.7,
            label="true at each step",
        )
    else:
        order = np.argsort(x_values)
        axes[0].plot(
            x_values[order], true_y[order], label="true signal", linewidth=2
        )
    axes[0].plot(
        grid, design @ np.asarray(initial_coefficients), "--", label="initial fit"
    )
    axes[0].plot(grid, design @ np.asarray(final_coefficients), label="final estimate")
    axes[0].set(
        xlabel="x", ylabel="y", title="Power-basis fitting and sequential update"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    history = np.asarray(coefficient_history)
    true_stream_history = true_coefficient_history[initial_size - 1 :]
    for index in range(history.shape[1]):
        axes[1].plot(history[:, index], label=f"estimated c{index}")
        axes[1].plot(
            true_stream_history[:, index],
            color=f"C{index}",
            linestyle=":",
            alpha=0.8,
            label=f"true c{index}",
        )
    axes[1].set(
        xlabel="update step", ylabel="coefficient", title="Coefficient estimates"
    )
    axes[1].legend(ncol=min(history.shape[1], 4))
    axes[1].grid(alpha=0.25)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
