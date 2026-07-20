"""べき基底回帰と、その係数を推定する線形カルマンフィルター。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _covariance_from_value(
    value: float | ArrayLike, size: int, name: str
) -> FloatArray:
    """スカラー・対角成分・行列から共分散行列を作る。"""
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} には有限値を指定してください。")
    if array.ndim == 0:
        if float(array) < 0:
            raise ValueError(f"{name} は非負である必要があります。")
        return np.eye(size) * float(array)
    if array.shape == (size,):
        if np.any(array < 0):
            raise ValueError(f"{name} は非負である必要があります。")
        return np.diag(array)
    if array.shape == (size, size):
        return array.copy()
    raise ValueError(f"{name} はスカラー、ベクトル、または共分散行列にしてください。")


def power_basis(x: ArrayLike, degree: int) -> FloatArray:
    """x から [1, x, x**2, ..., x**degree] の計画行列を作る。"""
    if degree < 0:
        raise ValueError("degree は0以上である必要があります。")
    values = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("x には有限値を指定してください。")
    return np.vander(values.reshape(-1), N=degree + 1, increasing=True)


@dataclass(frozen=True)
class FitResult:
    """一括最小二乗フィットの結果。"""

    coefficients: FloatArray
    covariance: FloatArray
    residual_variance: float
    degree: int

    def predict(self, x: ArrayLike) -> FloatArray:
        return power_basis(x, self.degree) @ self.coefficients


def fit_power_basis(x: ArrayLike, y: ArrayLike, degree: int) -> FitResult:
    """べき基底を使って y = sum(c_i * x**i) を最小二乗フィットする。"""
    x_values = np.asarray(x, dtype=float).reshape(-1)
    y_values = np.asarray(y, dtype=float).reshape(-1)
    if x_values.size != y_values.size:
        raise ValueError("x と y の要素数は同じである必要があります。")
    if x_values.size < degree + 1:
        raise ValueError("データ点数は degree + 1 以上必要です。")
    if not np.all(np.isfinite(y_values)):
        raise ValueError("y には有限値を指定してください。")

    design = power_basis(x_values, degree)
    coefficients, _, rank, _ = np.linalg.lstsq(design, y_values, rcond=None)
    if rank < degree + 1:
        raise ValueError(
            "計画行列がランク落ちしています。異なる x を追加してください。"
        )

    residuals = y_values - design @ coefficients
    degrees_of_freedom = max(x_values.size - (degree + 1), 1)
    residual_variance = float(residuals @ residuals / degrees_of_freedom)
    # 完全フィット時にも後続フィルターが過信しすぎないよう、微小な下限を置く。
    residual_variance = max(residual_variance, np.finfo(float).eps)
    covariance = residual_variance * np.linalg.pinv(design.T @ design)
    return FitResult(coefficients, covariance, residual_variance, degree)


class PowerBasisKalmanFilter:
    """逐次観測 (x, y) からべき基底の係数を更新するカルマンフィルター。

    状態は係数 c とその変化速度 dc を連結した [c, dc] とする。状態モデルは
    c_k = F @ c_(k-1) + dt * dc_(k-1) + w_c、
    dc_k = dc_(k-1) + w_dc、観測モデルは y_k = power_basis(x_k) @ c_k + v_k
    とする。
    """

    def __init__(
        self,
        degree: int,
        initial_coefficients: ArrayLike,
        initial_covariance: ArrayLike,
        measurement_variance: float,
        process_variance: float | ArrayLike = 0.0,
        state_transition: ArrayLike | None = None,
        initial_coefficient_velocities: ArrayLike | None = None,
        initial_velocity_covariance: float | ArrayLike = 0.0,
        velocity_process_variance: float | ArrayLike = 0.0,
        time_step: float = 1.0,
    ) -> None:
        self.degree = degree
        state_size = degree + 1
        self.coefficients = (
            np.asarray(initial_coefficients, dtype=float).reshape(-1).copy()
        )
        self.covariance = np.asarray(initial_covariance, dtype=float).copy()
        if self.coefficients.shape != (state_size,):
            raise ValueError(
                "initial_coefficients の長さは degree + 1 にしてください。"
            )
        if self.covariance.shape != (state_size, state_size):
            raise ValueError("initial_covariance の形状が正しくありません。")
        if measurement_variance <= 0:
            raise ValueError("measurement_variance は正である必要があります。")
        self.measurement_variance = float(measurement_variance)

        if initial_coefficient_velocities is None:
            self.coefficient_velocities = np.zeros(state_size)
        else:
            velocities = np.asarray(
                initial_coefficient_velocities, dtype=float
            ).reshape(-1)
            if velocities.shape != (state_size,):
                raise ValueError(
                    "initial_coefficient_velocities の長さは degree + 1 にしてください。"
                )
            if not np.all(np.isfinite(velocities)):
                raise ValueError(
                    "initial_coefficient_velocities には有限値を指定してください。"
                )
            self.coefficient_velocities = velocities.copy()
        if not np.isfinite(time_step) or time_step <= 0:
            raise ValueError("time_step は正の有限値である必要があります。")
        self.time_step = float(time_step)

        if state_transition is None:
            coefficient_transition = np.eye(state_size)
            self.state_transition = np.block(
                [
                    [coefficient_transition, self.time_step * np.eye(state_size)],
                    [np.zeros((state_size, state_size)), np.eye(state_size)],
                ]
            )
        else:
            transition = np.asarray(state_transition, dtype=float)
            if not np.all(np.isfinite(transition)):
                raise ValueError("state_transition には有限値を指定してください。")
            if transition.shape == (state_size, state_size):
                self.state_transition = np.block(
                    [
                        [transition, self.time_step * np.eye(state_size)],
                        [np.zeros((state_size, state_size)), np.eye(state_size)],
                    ]
                )
            elif transition.shape == (2 * state_size, 2 * state_size):
                self.state_transition = transition.copy()
            else:
                raise ValueError(
                    "state_transition の形状は (degree + 1, degree + 1) または"
                    " (2 * (degree + 1), 2 * (degree + 1)) にしてください。"
                )

        coefficient_process_covariance = _covariance_from_value(
            process_variance, state_size, "process_variance"
        )
        velocity_covariance = _covariance_from_value(
            initial_velocity_covariance, state_size, "initial_velocity_covariance"
        )
        velocity_process_covariance = _covariance_from_value(
            velocity_process_variance, state_size, "velocity_process_variance"
        )
        self.process_covariance = np.block(
            [
                [coefficient_process_covariance, np.zeros((state_size, state_size))],
                [np.zeros((state_size, state_size)), velocity_process_covariance],
            ]
        )
        self.state = np.concatenate([self.coefficients, self.coefficient_velocities])
        self.state_covariance = np.block(
            [
                [self.covariance, np.zeros((state_size, state_size))],
                [np.zeros((state_size, state_size)), velocity_covariance],
            ]
        )

    @classmethod
    def from_fit(
        cls,
        fit: FitResult,
        measurement_variance: float | None = None,
        process_variance: float | ArrayLike = 0.0,
        state_transition: ArrayLike | None = None,
        initial_coefficient_velocities: ArrayLike | None = None,
        initial_velocity_covariance: float | ArrayLike = 0.0,
        velocity_process_variance: float | ArrayLike = 0.0,
        time_step: float = 1.0,
    ) -> "PowerBasisKalmanFilter":
        """最小二乗フィット結果を初期状態にして生成する。"""
        return cls(
            degree=fit.degree,
            initial_coefficients=fit.coefficients,
            initial_covariance=fit.covariance,
            measurement_variance=(
                fit.residual_variance
                if measurement_variance is None
                else measurement_variance
            ),
            process_variance=process_variance,
            state_transition=state_transition,
            initial_coefficient_velocities=initial_coefficient_velocities,
            initial_velocity_covariance=initial_velocity_covariance,
            velocity_process_variance=velocity_process_variance,
            time_step=time_step,
        )

    def predict_state(self) -> FloatArray:
        """係数とその変化速度を1ステップ予測し、予測係数を返す。"""
        self.state = self.state_transition @ self.state
        self.state_covariance = (
            self.state_transition @ self.state_covariance @ self.state_transition.T
            + self.process_covariance
        )
        self.state_covariance = (self.state_covariance + self.state_covariance.T) / 2.0
        self._sync_public_state()
        return self.coefficients.copy()

    def update(self, x: float, y: float) -> FloatArray:
        """新しい1観測で状態を予測・更新し、更新後の係数を返す。"""
        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError("x と y には有限値を指定してください。")
        self.predict_state()
        coefficient_observation = power_basis([x], self.degree).reshape(-1)
        observation = np.concatenate(
            [coefficient_observation, np.zeros(self.degree + 1)]
        )
        innovation = float(y - observation @ self.state)
        innovation_variance = float(
            observation @ self.state_covariance @ observation
            + self.measurement_variance
        )
        gain = self.state_covariance @ observation / innovation_variance
        self.state = self.state + gain * innovation

        # Joseph形式は単純な P=(I-KH)P より数値的に対称・半正定値を保ちやすい。
        identity = np.eye(2 * (self.degree + 1))
        correction = identity - np.outer(gain, observation)
        self.state_covariance = (
            correction @ self.state_covariance @ correction.T
            + self.measurement_variance * np.outer(gain, gain)
        )
        self.state_covariance = (self.state_covariance + self.state_covariance.T) / 2.0
        self._sync_public_state()
        return self.coefficients.copy()

    def _sync_public_state(self) -> None:
        """拡張状態から後方互換な係数属性を更新する。"""
        state_size = self.degree + 1
        self.coefficients = self.state[:state_size].copy()
        self.coefficient_velocities = self.state[state_size:].copy()
        self.covariance = self.state_covariance[:state_size, :state_size].copy()

    def predict_observation(self, x: ArrayLike) -> FloatArray:
        """現在の係数で任意の x に対する信号値を予測する。"""
        return power_basis(x, self.degree) @ self.coefficients
