生成AI（Codex, GPT-5.6 Solで実装しています。）
```
prompt

ある一次元の信号に対して、べき関数の基底関数でフィッティングし、係数を求める。求めた後に、逐次入ってくるデータに対して、カルマンフィルターで係数を更新するpythonコードを書いてください。

コアな関数やクラスはsrc/以下に配置し、補助的なスクリプトはscripts/以下に配置するようにしてください。それらの関数をmain.pyで呼び出して実行するようにしてください。
```

後々、人間による実装と理論の検証を行います。

# Power-basis Kalman filter

1 次元信号を `1, x, x², ...` のべき基底で近似し、逐次観測によって多項式係数を更新するサンプルです。初期区間を最小二乗法でフィットしてから、係数とその変化速度を状態に持つ線形カルマンフィルターで追跡します。

```bash
uv sync
uv run python main.py
```

係数が一定速度で変化するデータセットを追跡するには、次を実行します。

```bash
uv run python main.py --dataset time-varying \
  --initial-velocity-variance 1e-4
```

既定値では `stationary`（固定係数）を使用します。`time-varying` では初期フィット区間の後から係数が線形に変化し、`--drift-scale` でその総変化量を調整できます（既定値: `1.0`）。

時間変化データでは、係数ドリフトと x による形状変化を区別できるよう、x を時刻と独立なランダム順序で生成します。実データでも、初期フィット区間と逐次観測の x を対象範囲全体に分散させてください。

## 使い方

主な CLI オプションは次のとおりです。全オプションは `uv run python main.py --help` で確認できます。

| オプション | 役割 | 既定値 |
| --- | --- | --- |
| `--degree` | 多項式の次数 | `2` |
| `--initial-size` / `--stream-size` | 初期フィット／逐次更新に使う点数 | `100` / `1000` |
| `--noise-std` | 生成する観測ノイズの標準偏差 | `0.35` |
| `--dataset` | `stationary` または `time-varying` | `stationary` |
| `--process-variance` | 係数のプロセス分散 | `1e-5` |
| `--initial-velocity-variance` | 初期の係数変化速度の分散 | stationary は `0`、time-varying は `1e-4` |
| `--velocity-process-variance` | 係数変化速度のプロセス分散 | `0` |
| `--time-step` | 観測間の時間間隔 | `1.0` |

`process_variance` は速度を明示的にモデル化しないランダムウォークとして係数の追従性を上げます。線形ドリフトには `initial_velocity_covariance` を正にし、速度自体も変化する場合のみ `velocity_process_variance` に小さな正値を設定してください。

対話的な実行例は `notebooks/power_basis_kalman_example.ipynb` にあります。
IDE で開き、`uv sync` で作成した環境のカーネルを選択して実行できます。

## ライブラリとして使う

実データでは `fit_power_basis(x_initial, y_initial, degree)` で初期推定し、返された `FitResult` から `PowerBasisKalmanFilter.from_fit(...)` を作成します。以後は観測ごとに `update(x_new, y_new)` を呼び出します。

```python
kalman = PowerBasisKalmanFilter.from_fit(
    fit,
    measurement_variance=noise_std**2,
    process_variance=1e-5,
    initial_velocity_covariance=1e-4,
    velocity_process_variance=0.0,
    time_step=1.0,
)
```

| 属性・メソッド | 内容 |
| --- | --- |
| `coefficients` / `covariance` | 現在の係数とその共分散 |
| `coefficient_velocities` | 推定した各係数の変化速度 |
| `state` / `state_covariance` | `[coefficients, coefficient_velocities]` の拡張状態と共分散 |
| `predict_state()` | 1 ステップ分の状態予測を実行する |
| `predict_observation(x)` | 現在の係数で任意の x を予測する |

係数間の既知の遷移を組み込むには、`state_transition` に係数用の `(degree + 1, degree + 1)` 行列を渡します。拡張状態全体を指定する場合は `(2 * (degree + 1), 2 * (degree + 1))` 行列を渡せます。

詳細な状態方程式、入力制約、チューニングの考え方は [docs/algorithm.md](docs/algorithm.md) を参照してください。テストは `uv run pytest -q` で実行できます。
