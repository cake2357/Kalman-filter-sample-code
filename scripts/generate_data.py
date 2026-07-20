"""動作確認用の1次元信号を生成する。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.power_basis_kalman import power_basis


def _make_base_coefficients(
    degree: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    if degree < 0:
        raise ValueError("degree は0以上である必要があります。")
    default = np.array([1.0, -0.8, 1.6], dtype=float)
    coefficients = np.zeros(degree + 1, dtype=float)
    coefficients[: min(default.size, degree + 1)] = default[: degree + 1]
    if degree >= default.size:
        coefficients[default.size :] = rng.uniform(-0.4, 0.4, degree + 1 - default.size)
    return coefficients


def _validate_generation_parameters(
    degree: int, n_samples: int, noise_std: float
) -> None:
    if degree < 0:
        raise ValueError("degree は0以上である必要があります。")
    if n_samples < degree + 1:
        raise ValueError("n_samples は degree + 1 以上必要です。")
    if noise_std < 0:
        raise ValueError("noise_std は非負である必要があります。")


def generate_polynomial_stream(
    degree: int,
    n_samples: int,
    noise_std: float,
    seed: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """時間によらず一定の係数を持つ多項式データを生成する。"""
    _validate_generation_parameters(degree, n_samples, noise_std)
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n_samples)
    coefficients = _make_base_coefficients(degree, rng)
    y = power_basis(x, degree) @ coefficients + rng.normal(0.0, noise_std, n_samples)
    return x, y, coefficients


def generate_time_varying_polynomial_stream(
    degree: int,
    n_samples: int,
    noise_std: float,
    seed: int | None = None,
    drift_scale: float = 1.0,
    drift_start: int = 0,
    randomize_x: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """係数がサンプルごとに少しずつ線形変化する多項式データを生成する。

    3つ目の戻り値は ``(n_samples, degree + 1)`` の係数履歴であり、各行が
    同じ行の ``x`` と ``y`` を生成した時点の真の係数を表す。

    ``drift_start`` 番目までは係数を固定し、その次のサンプルからドリフト
    させる。``randomize_x=True`` では x と時刻の完全な相関を避けるため、
    [-1, 1] の等間隔点をランダムな順序で観測する。
    """
    _validate_generation_parameters(degree, n_samples, noise_std)
    if drift_scale < 0:
        raise ValueError("drift_scale は非負である必要があります。")
    if not 0 <= drift_start < n_samples:
        raise ValueError("drift_start は 0 以上 n_samples 未満にしてください。")

    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n_samples)
    if randomize_x:
        x = rng.permutation(x)
    initial_coefficients = _make_base_coefficients(degree, rng)

    # 低次係数には再現可能な変化量を与え、高次係数はシード付きで生成する。
    default_drift = np.array([0.8, 1.2, -0.9], dtype=float)
    coefficient_drift = np.empty(degree + 1, dtype=float)
    known_size = min(default_drift.size, degree + 1)
    coefficient_drift[:known_size] = default_drift[:known_size]
    if degree + 1 > known_size:
        coefficient_drift[known_size:] = rng.uniform(-0.6, 0.6, degree + 1 - known_size)
    coefficient_drift *= drift_scale

    # drift_start 自身を進捗0、最終サンプルを進捗1とする。
    denominator = max(n_samples - 1 - drift_start, 1)
    progress = (
        np.clip(np.arange(n_samples) - drift_start, 0, None) / denominator
    )[:, np.newaxis]
    coefficient_history = initial_coefficients + progress * coefficient_drift
    design = power_basis(x, degree)
    noiseless_y = np.einsum("ij,ij->i", design, coefficient_history)
    y = noiseless_y + rng.normal(0.0, noise_std, n_samples)
    return x, y, coefficient_history
