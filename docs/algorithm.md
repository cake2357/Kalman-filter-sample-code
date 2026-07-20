# べき基底カルマンフィルターのアルゴリズム

## 1. 目的と全体構成

本実装は、1 次元の観測列 `(x_k, y_k)` に対して、信号を多項式

$$
f(x) = c_0 + c_1x + c_2x^2 + \cdots + c_dx^d
$$

で表し、その係数 `c = [c_0, ..., c_d]` を推定する。処理は次の 2 段階で構成される。

1. 初期データに対してべき基底の最小二乗フィットを行う。
2. 初期フィットの係数と共分散をカルマンフィルターの初期状態とし、新しい観測を 1 点ずつ取り込む。

対応する実装は `src/power_basis_kalman.py` にある。

## 2. べき基底と観測モデル

次数を `d` とすると、1 点 `x_k` に対する観測ベクトルは

$$
H_k = [1, x_k, x_k^2, \ldots, x_k^d]
$$

である。したがって観測モデルは

$$
y_k = H_k c_k + v_k,
\qquad v_k \sim (0, R)
$$

となる。`R` は `measurement_variance` であり、正のスカラーで指定する。

`power_basis(x, degree)` は、入力 `x` を行ごとに並べた計画行列

$$
X =
\begin{bmatrix}
1 & x_1 & \cdots & x_1^d\\
1 & x_2 & \cdots & x_2^d\\
\vdots & \vdots & & \vdots
\end{bmatrix}
$$

を返す。列の順序は常に `[1, x, x**2, ...]` である。

## 3. 初期最小二乗フィット

初期データ `(X, y)` に対して、次の最小二乗問題を解く。

$$
\hat c = \arg\min_c \|y - Xc\|_2^2
$$

係数は `numpy.linalg.lstsq` で求める。計画行列のランクが `d + 1` 未満の場合は、係数を一意に決められないためエラーにする。

残差

$$
r = y - X\hat c
$$

から残差分散を

$$
\hat\sigma^2 = \frac{r^Tr}{\max(n-(d+1), 1)}
$$

として計算する。完全フィットの場合も後続フィルターが観測を過信しすぎないよう、残差分散には `np.finfo(float).eps` の下限を設ける。

初期係数の共分散は

$$
P_0 = \hat\sigma^2 (X^TX)^+
$$

である。`+` は Moore–Penrose 擬似逆行列を表し、実装では `numpy.linalg.pinv` を使う。

## 4. 状態モデル

係数と各係数の変化速度を連結した拡張状態を使用する。

$$
z_k =
\begin{bmatrix}c_k\\ \dot c_k\end{bmatrix}
$$

係数間の遷移を `F`、観測間隔を $\Delta t$ とすると、状態モデルは次のようになる。

$$
\begin{bmatrix}c_k\\ \dot c_k\end{bmatrix}
=
\underbrace{\begin{bmatrix}F & \Delta t I\\ 0 & I\end{bmatrix}}_A
\begin{bmatrix}c_{k-1}\\ \dot c_{k-1}\end{bmatrix}
+
\begin{bmatrix}w_{c,k}\\ w_{\dot c,k}\end{bmatrix}
$$

`state_transition` に `(d + 1) × (d + 1)` 行列を指定すると係数部分の `F` として
使用する。省略時は `F = I` である。拡張状態全体を独自にモデル化する場合は、
`2(d + 1) × 2(d + 1)` の行列 `A` を直接指定することもできる。`time_step` が
$\Delta t$ に対応する。

係数ノイズの共分散 `Q_c` は `process_variance`、速度ノイズの共分散 `Q_v` は
`velocity_process_variance` から作られ、拡張状態のプロセス共分散は

$$
Q = \begin{bmatrix}Q_c & 0\\0 & Q_v\end{bmatrix}
$$

となる。`process_variance`、`velocity_process_variance`、および初期速度共分散
`initial_velocity_covariance` は、次の形式で指定できる。

- スカラー: `Q = process_variance * I`
- 長さ `d + 1` のベクトル: 各係数に対する対角成分として使用
- `(d + 1) × (d + 1)` 行列: 指定行列をそのまま使用

初期速度は `initial_coefficient_velocities`、その共分散は
`initial_velocity_covariance` に指定する。速度を観測から推定するには、
`initial_velocity_covariance` または `velocity_process_variance` に正の値を設定する。
これらを省略すると初期速度とその不確実性はゼロになる。ただし状態は常に拡張状態であり、
`time_step` が正なら既知の初期速度は次の予測で係数に反映される。

## 5. 1 観測ごとの更新

`update(x_k, y_k)` は、まず予測、続いて観測更新を行う。

### 5.1 状態予測

拡張状態を状態遷移行列によって予測する。

$$
\hat z_k^- = A\hat z_{k-1}
$$

共分散も状態遷移で伝播し、プロセス不確実性を加える。

$$
P_k^- = AP_{k-1}A^T + Q
$$

これは `predict_state()` が実行する処理である。

### 5.2 イノベーションとカルマンゲイン

予測誤差（イノベーション）とその分散を計算する。

$$
e_k = y_k - H_k\hat c_k^-
$$

$$
S_k = \bar H_kP_k^-\bar H_k^T + R,
\qquad \bar H_k = [H_k, 0]
$$

カルマンゲインは

$$
K_k = \frac{P_k^-\bar H_k^T}{S_k}
$$

である。観測ノイズが小さいほど、また対象係数の不確実性が大きいほど、観測を強く反映する。

### 5.3 係数と共分散の更新

係数を更新する。

$$
\hat z_k = \hat z_k^- + K_ke_k
$$

共分散は Joseph 形式で更新する。

$$
P_k = (I-K_k\bar H_k)P_k^-(I-K_k\bar H_k)^T + R K_kK_k^T
$$

単純な `P = (I-KH)P` よりも、浮動小数点演算における対称性と半正定値性を保ちやすい。更新後には

$$
P_k \leftarrow \frac{P_k + P_k^T}{2}
$$

として、丸め誤差による非対称性も除去する。

## 6. 実行時のデータフロー

```text
初期観測 (x, y)
       │
       ▼
power_basis → 計画行列 X
       │
       ▼
fit_power_basis
       │ 係数 c0、共分散 P0、残差分散
       ▼
PowerBasisKalmanFilter.from_fit
       │
       ▼
新しい観測 (xk, yk) ごとに update
       ├─ z ← Az, P ← APAᵀ + Q
       ├─ イノベーションとゲインを計算
       ├─ 係数 c を更新
       └─ 共分散 P を Joseph 形式で更新
       │
       ▼
predict_observation(x) で現在の信号値を予測
```

## 7. 実装上の前提と制約

- `degree` は 0 以上である必要がある。
- `x` と `y` は有限値で、初期フィットでは要素数が一致し、データ点数が `degree + 1` 以上必要である。
- 初期計画行列はフルランクでなければならない。異なる `x` が不足するとランク落ちする。
- `measurement_variance` は正でなければならない。観測ノイズの分散として指定するため、標準偏差を使う場合は二乗する。
- `process_variance`、`velocity_process_variance`、`initial_velocity_covariance` は、スカラー、長さ `degree + 1` のベクトル、または `(degree + 1, degree + 1)` 行列で指定する。入力値は有限値でなければならず、スカラーとベクトルは非負でなければならない。行列では対称性や半正定値性の検証は行わない。
- `state_transition` は係数用の `(degree + 1, degree + 1)` 行列、または拡張状態用の `2(degree + 1) × 2(degree + 1)` 行列で指定する。
- `time_step` は正の有限値でなければならない。
- `initial_coefficient_velocities` は長さ `degree + 1` の有限値ベクトルで指定する。
- 高次数や `|x|` の大きな値では、べき基底の列がスケールしにくく数値的に不安定になり得る。必要に応じて `x` を正規化する。
- `predict_state()` は共分散を更新するため、同じ時刻に不要に複数回呼び出さない。

## 8. 利用例

```python
import numpy as np

from src.power_basis_kalman import PowerBasisKalmanFilter, fit_power_basis

fit = fit_power_basis(x_initial, y_initial, degree=2)
filter = PowerBasisKalmanFilter.from_fit(
    fit,
    measurement_variance=0.35**2,
    process_variance=1e-5,
    initial_coefficient_velocities=np.zeros(fit.degree + 1),
    initial_velocity_covariance=1e-4,
    velocity_process_variance=0.0,
    time_step=1.0,
)

for x_new, y_new in zip(x_stream, y_stream):
    filter.update(x_new, y_new)

y_estimated = filter.predict_observation(x_query)
estimated_drift = filter.coefficient_velocities
```

この例は一定速度の線形ドリフトを仮定する。速度自体が変化する場合は、変化量に応じて
`velocity_process_variance` に小さな正値を設定する。また、複数係数のドリフトを
観測から分離するには、各時刻の `x` が時間と完全相関せず、観測範囲を十分に覆う必要がある。

`from_fit()` で `measurement_variance` を省略した場合は、初期フィットの `residual_variance` が使用される。実行例では、生成時に既知の観測ノイズ分散を使うため `main.py` が `noise_std**2` を明示的に渡している。

## 9. 計算量

係数数を `m = degree + 1` とすると、拡張状態の次元は `2m` である。初期フィットは計画行列の構築と最小二乗計算を含み、データ数を `n` として少なくとも `O(nm)` の計算を要する。1 観測の更新は密な状態遷移と Joseph 形式の共分散更新を行うため、一般に `O(m^3)`、共分散の保持には `O(m^2)` のメモリを使用する。
