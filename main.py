"""べき基底回帰と逐次カルマンフィルター更新の実行例。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.generate_data import (
    generate_polynomial_stream,
    generate_time_varying_polynomial_stream,
)
from src.power_basis_kalman import PowerBasisKalmanFilter, fit_power_basis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="べき基底で初期フィットし、逐次データで係数を更新します。"
    )
    parser.add_argument("--degree", type=int, default=2, help="多項式の次数")
    parser.add_argument("--initial-size", type=int, default=30, help="初期フィット点数")
    parser.add_argument("--stream-size", type=int, default=1000, help="逐次更新点数")
    parser.add_argument(
        "--noise-std", type=float, default=0.35, help="観測ノイズ標準偏差"
    )
    parser.add_argument(
        "--process-variance", type=float, default=1e-5, help="係数ごとのプロセス分散"
    )
    parser.add_argument(
        "--initial-velocity-variance",
        type=float,
        default=None,
        help=(
            "各係数の初期変化速度に対する分散"
            "（省略時: time-varying は 1e-4、stationary は 0）"
        ),
    )
    parser.add_argument(
        "--velocity-process-variance",
        type=float,
        default=0.0,
        help="各係数の変化速度に対するプロセス分散",
    )
    parser.add_argument(
        "--time-step", type=float, default=1.0, help="逐次観測間の時間間隔"
    )
    parser.add_argument(
        "--dataset",
        choices=("stationary", "time-varying"),
        default="stationary",
        help="データセット種別（stationary: 固定係数、time-varying: 時間変化係数）",
    )
    parser.add_argument(
        "--drift-scale",
        type=float,
        default=1.0,
        help="time-varying データの係数変化量の倍率",
    )
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument(
        "--output", default="results/kalman_result.png", help="グラフ保存先"
    )
    parser.add_argument("--no-plot", action="store_true", help="グラフを作成しない")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generation_arguments = {
        "degree": args.degree,
        "n_samples": args.initial_size + args.stream_size,
        "noise_std": args.noise_std,
        "seed": args.seed,
    }
    if args.dataset == "time-varying":
        x, y, true_coefficient_history = generate_time_varying_polynomial_stream(
            **generation_arguments,
            drift_scale=args.drift_scale,
            drift_start=args.initial_size - 1,
        )
    else:
        x, y, true_coefficients = generate_polynomial_stream(**generation_arguments)
        true_coefficient_history = np.broadcast_to(
            true_coefficients, (x.size, true_coefficients.size)
        ).copy()
    x_initial, y_initial = x[: args.initial_size], y[: args.initial_size]
    x_stream, y_stream = x[args.initial_size :], y[args.initial_size :]

    initial_fit = fit_power_basis(x_initial, y_initial, degree=args.degree)
    initial_velocity_variance = args.initial_velocity_variance
    if initial_velocity_variance is None:
        initial_velocity_variance = (
            1e-4 if args.dataset == "time-varying" else 0.0
        )
    kalman = PowerBasisKalmanFilter.from_fit(
        initial_fit,
        measurement_variance=args.noise_std**2,
        process_variance=args.process_variance,
        initial_velocity_covariance=initial_velocity_variance,
        velocity_process_variance=args.velocity_process_variance,
        time_step=args.time_step,
    )

    coefficient_history = [kalman.coefficients.copy()]
    for x_new, y_new in zip(x_stream, y_stream):
        kalman.update(x_new, y_new)
        coefficient_history.append(kalman.coefficients.copy())

    print(f"データセット : {args.dataset}")
    print(f"開始時の真値 : {true_coefficient_history[0]}")
    print(f"終了時の真値 : {true_coefficient_history[-1]}")
    print(f"初期推定係数 : {initial_fit.coefficients}")
    print(f"最終推定係数 : {kalman.coefficients}")
    print(f"推定変化速度 : {kalman.coefficient_velocities}")

    if not args.no_plot:
        # 描画しない用途では matplotlib の読み込みコストを避ける。
        from scripts.plot_results import plot_results

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plot_results(
            x=x,
            y=y,
            initial_size=args.initial_size,
            true_coefficients=true_coefficient_history,
            initial_coefficients=initial_fit.coefficients,
            final_coefficients=kalman.coefficients,
            coefficient_history=coefficient_history,
            output_path=output_path,
        )
        print(f"グラフを {output_path} に保存しました。")


if __name__ == "__main__":
    main()
