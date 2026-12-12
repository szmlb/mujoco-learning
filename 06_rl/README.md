# 06_rl：並列シミュレーションと強化学習

本章の前半（CPU）では、`mujoco.batch` でベクトル化した環境を自作し、PyTorch で最小構成の PPO を実装して、台車と振り子の振り上げを学習する。後半（GPU、予定）では MuJoCo Playground による大規模並列学習を扱う。

```bash
conda activate ai                                        # gymnasium and torch are in ai
python 06_rl/01_check_envs.py                    # environment sanity checks
python 06_rl/02_train_ppo.py                     # about 70 s on 4 CPUs
MUJOCO_GL=osmesa python 06_rl/03_evaluate.py     # success rate, plots, GIF
python 06_rl/02_train_ppo.py --mass-scale 2.0    # domain randomization
python 06_rl/04_robustness.py                    # nominal vs randomized
```

## 1. 課題の定義

状態は台車位置 $x$、棒の角度 $\theta$（$\theta = 0$ が倒立）とそれらの速度である。行動は台車への力指令 $u \in [-1, 1]$（ギア比 10 で $\pm 10$ N）である。

| 項目 | 設定 |
| --- | --- |
| 観測 | $o = (x,\ \cos\theta,\ \sin\theta,\ \dot{x},\ \dot{\theta})$。$\cos$, $\sin$ で角度の $2\pi$ 不連続を避ける |
| 制御周期 | 物理ステップ 0.01 s を 2 回（`FRAME_SKIP = 2`）、すなわち 50 Hz |
| エピソード長 | 250 ステップ（5 s）。打ち切り（truncation）のみで、失敗による終了（termination）はない |
| 初期状態 | 下向き（$\theta = \pi$）に一様ノイズ $\pm 0.05$ を加えたもの |

報酬は次のとおりである。

$$
r = \underbrace{\tfrac{1}{2}(1 + \cos\theta)}_{\text{upright}} - 0.05\,x^2 - 0.01\,\dot{\theta}^2 \cdot \tfrac{1}{2}(1 + \cos\theta) - 0.01\,u^2
$$

倒立していれば 1 ステップあたり約 1 であり、エピソードの最大リターンは 250 弱になる。振り上げに 1 s 強かかるため、実際の上限は 200 程度である。

## 2. 環境の実装

### 単体環境（`cartpole_env.py`）

Gymnasium の `gym.Env` を継承した参照実装である。1 つの `MjData` を `mj_step(m, d, nstep=FRAME_SKIP)` で進める。観測、報酬、初期状態の関数は配列の先頭に任意の次元を許すように書き、ベクトル化環境と共有している。

### ベクトル化環境（`batch_env.py`）

`BatchCartPoleSwingUp` は、全環境を 1 回の `Batch.step(nstep=FRAME_SKIP)` で進める。強化学習のための工夫は次の 3 点である。

1. **自動リセット**：エピソードが終わった環境だけを `reset(ids=done_ids, stage=mjSTAGE_NONE)` で戻す。直後に状態を乱数で上書きするので、リセット時の順動力学計算を省略している。
2. **最終観測の返却**：リセット前の観測を `info["final_obs"]` で返す。打ち切られたエピソードの価値をブートストラップするのに必要である（4 節）。
3. **エピソードごとのドメインランダム化**：`mass_scale > 1` のとき、リセットのたびにその環境の棒の質量を $[m/s,\ m s]$ から対数一様にサンプルし、`expand("body_mass")` に書き込んで `set_const(ids)` を呼ぶ。

### 環境の検証（`01_check_envs.py`）

学習の前に次を確認する。

- Gymnasium の `check_env` に通ること
- 同じ初期状態と行動列を与えたとき、ベクトル化環境が単体環境と **ビット単位で一致** すること（観測、報酬とも差は 0）
- 速度：単体環境の約 62,000 env-steps/s に対し、ベクトル化環境（256 環境、4 コア）は約 770,000 env-steps/s

強化学習がうまくいかないとき、原因が環境側か学習側かを切り分けるのは難しい。ベクトル化の前後で挙動が変わらないことを先に保証しておく価値は大きい。

## 3. PPO

`ppo.py` に、方策と価値関数、GAE、観測の正規化をまとめた。方策は状態に依存しない標準偏差を持つガウス方策 $\pi_\phi(a \mid s) = \mathcal{N}(\mu_\phi(s),\ \mathrm{diag}(\sigma^2))$ であり、$\mu_\phi$ と価値関数 $V_\psi$ は隠れ層 64 の 2 層 MLP である。

更新には、確率比 $\rho_t = \pi_\phi(a_t \mid s_t) / \pi_{\phi_{\mathrm{old}}}(a_t \mid s_t)$ を用いたクリップ付き目的関数

$$
L^{\mathrm{CLIP}}(\phi) = \mathbb{E}_t \left[ \min\left( \rho_t \hat{A}_t,\ \mathrm{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\, \hat{A}_t \right) \right]
$$

を最大化し、価値関数は二乗誤差で回帰する。

| ハイパーパラメータ | 値 |
| --- | --- |
| 環境数 $N$ × ロールアウト長 $T$ | 64 × 128（1 更新あたり 8,192 サンプル） |
| 総ステップ数 | $3 \times 10^6$ |
| $\gamma$, $\lambda$, $\epsilon$ | 0.99, 0.95, 0.2 |
| エポック数、ミニバッチ | 8, 2,048 |
| 学習率 | $3 \times 10^{-4}$ から線形減衰 |

## 4. 打ち切りとブートストラップ

時間制限による打ち切りは「失敗」ではない。打ち切られた時点の状態にもその先の価値がある。そこで TD 誤差は

$$
\delta_t = r_t + \gamma\,(1 - d^{\mathrm{term}}_t)\, V_\psi(s'_{t}) - V_\psi(s_t)
$$

とし、$s'_t$ には自動リセット後の初期状態ではなく **リセット前の最終観測**（`final_obs`）を使う。一方、GAE の再帰

$$
\hat{A}_t = \delta_t + \gamma \lambda\,(1 - d^{\mathrm{term}}_t \lor d^{\mathrm{trunc}}_t)\, \hat{A}_{t+1}
$$

は、終了と打ち切りのどちらでもエピソード境界で止める。この 2 つを混同すると、学習が遅くなったり不安定になったりする典型的な原因になる。

## 5. 結果

4 コアの CPU で約 70 秒、$3 \times 10^6$ ステップの学習で、平均リターンは約 203 に達した（`outputs/06_learning_curve.png`）。

`03_evaluate.py` で、学習に使っていない乱数シードの 64 個の初期状態から、平均行動（決定的方策）を評価した。

- 成功率（最後の 1 s 間ずっと $|\theta| < 0.2$ rad）：100%
- 初めて倒立に達するまでの時間：中央値 1.36 s

一度反対側に振ってから勢いをつけて振り上げる、という振る舞いを獲得している（`outputs/06_eval_angles.png`, `outputs/06_policy.gif`）。

### 計算時間の内訳

学習ログには、シミュレーションとニューラルネットの時間を分けて表示している。約 69 s のうち、シミュレーションは約 9 s、ニューラルネット（推論と更新）は約 55 s であった。`mujoco.batch` によってシミュレーションは十分に速くなり、CPU 上ではむしろニューラルネットがボトルネックになっている。シミュレーションと学習を同じ GPU 上で完結させる MJX / MuJoCo Warp + Playground の構成が有効になるのは、まさにこの点である（後半で扱う）。

## 6. ドメインランダム化と頑健性

棒の質量をノミナル値から変えたときの成功率を `04_robustness.py` で調べた（各条件 32 エピソード）。

| 質量倍率 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 4.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ノミナルで学習 | 19% | 3% | 100% | 100% | 100% | 81% | 16% | 100% | 31% |
| 質量を $[m/2,\ 2m]$ でランダム化して学習 | 12% | 97% | 100% | 100% | 100% | 100% | 47% | 59% | 100% |

ランダム化した範囲（0.5 から 2.0 倍）の中では、成功率が明確に改善した。範囲の外では結果が不規則である。初期状態のばらつきが小さいため 32 エピソードの結果が互いに強く相関しており、「成功するかしないか」が質量でほぼ決まってしまうためである。範囲外への汎化は保証されない、と読むのが妥当である。

## 7. 後半（GPU、予定）

- MuJoCo Playground の環境定義と、MJX / MuJoCo Warp 上での PPO
- 同じ振り上げ課題を GPU で数千環境並列にしたときの学習時間の比較
- sim-to-real に向けた論点の整理
