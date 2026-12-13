# 07_rl：並列シミュレーションと強化学習

本章の前半（CPU）では、`mujoco.batch` でベクトル化した環境を自作し、PyTorch で最小構成の PPO を実装して、台車と振り子の振り上げを学習する。後半（GPU）では MuJoCo Playground と Brax PPO による大規模並列学習、計算時間の内訳、Unitree Go1 および Unitree G1 の歩行学習、および sim-to-real の論点を扱う。

```bash
pip install -e ".[rl]"                          # gymnasium and torch (see 00_setup)
python 07_rl/01_check_envs.py                    # environment sanity checks
python 07_rl/02_train_ppo.py                     # about 43 s on i7-14700F (70 s on 4 CPUs)
MUJOCO_GL=osmesa python 07_rl/03_evaluate.py     # success rate, plots, GIF
python 07_rl/02_train_ppo.py --mass-scale 2.0    # domain randomization
python 07_rl/04_robustness.py                    # nominal vs randomized
python 07_rl/05_check_playground_env.py          # GPU Playground env check & throughput
python 07_rl/06_train_ppo_gpu.py                 # GPU Brax PPO sweep (3M steps)
python 07_rl/07_evaluate_gpu.py                  # Playground + CPU policy transfer eval
python 07_rl/08_time_breakdown_gpu.py            # GPU env vs policy vs SGD breakdown
MUJOCO_GL=egl python 07_rl/09_go1_playground.py  # Go1JoystickFlatTerrain (200M steps)
MUJOCO_GL=egl python 07_rl/10_g1_playground.py  # G1JoystickFlatTerrain (200M steps)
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

4 コアの CPU で約 70 秒、$3 \times 10^6$ ステップの学習で、平均リターンは約 203 に達した（`outputs/07_learning_curve.png`）。

`03_evaluate.py` で、学習に使っていない乱数シードの 64 個の初期状態から、平均行動（決定的方策）を評価した。

- 成功率（最後の 1 s 間ずっと $|\theta| < 0.2$ rad）：100%
- 初めて倒立に達するまでの時間：中央値 1.36 s

一度反対側に振ってから勢いをつけて振り上げる、という振る舞いを獲得している（`outputs/07_eval_angles.png`, `outputs/07_policy.gif`）。

![CPU PPO 方策による台車と振り子の振り上げ](../media/07_rl/cpu_policy_swingup.gif)

`mujoco.batch` と PyTorch PPO で学習した方策が、下向きから一度勢いをつけて振り上げ倒立を維持する様子である（`07_rl/make_gifs.py` で生成）。

### 計算時間の内訳

学習ログには、シミュレーションとニューラルネットの時間を分けて表示している。約 69 s のうち、シミュレーションは約 9 s、ニューラルネット（推論と更新）は約 55 s であった。`mujoco.batch` によってシミュレーションは十分に速くなり、CPU 上ではむしろニューラルネットがボトルネックになっている。シミュレーションと学習を同じ GPU 上で完結させる MJX / MuJoCo Warp + Playground の構成が有効になるのは、まさにこの点である（後半で扱う）。

## 6. ドメインランダム化と頑健性

棒の質量をノミナル値から変えたときの成功率を `04_robustness.py` で調べた（各条件 32 エピソード）。

| 質量倍率 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 4.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ノミナルで学習 | 19% | 3% | 100% | 100% | 100% | 81% | 16% | 100% | 31% |
| 質量を $[m/2,\ 2m]$ でランダム化して学習 | 12% | 97% | 100% | 100% | 100% | 100% | 47% | 59% | 100% |

ランダム化した範囲（0.5 から 2.0 倍）の中では、成功率が明確に改善した。範囲の外では結果が不規則である。初期状態のばらつきが小さいため 32 エピソードの結果が互いに強く相関しており、「成功するかしないか」が質量でほぼ決まってしまうためである。範囲外への汎化は保証されない、と読むのが妥当である。

![質量倍率に対するノミナル方策とドメインランダム化方策の比較](../media/07_rl/robustness_masses.gif)

ノミナル学習方策（上段）と質量 $[m/2, 2m]$ でドメインランダム化した方策（下段）を質量倍率 0.25・1.0・2.0 で並べた評価である（`07_rl/make_gifs.py` で生成）。

## 7. 後半（GPU）：MuJoCo Playground と Brax PPO

前半では 1 つの CPU プロセス上で `mujoco.batch` と PyTorch を組み合わせた。後半では、**MuJoCo Playground**（`mujoco_playground` 0.2.0）で環境を純粋関数型として定義し、**Brax**（0.14.2）の PPO によってシミュレーションと方策更新を単一 GPU 上で融合実行する。

以下の数値・図はすべて次の環境（CPU: Intel Core i7-14700F 20 コア 28 スレッド、GPU: NVIDIA GeForce RTX 5070 12 GB、MuJoCo / `mujoco-mjx` 4.1.0、JAX 0.12.1、Warp 1.19.0）での実測結果である。なお、JAX 0.12.1 で削除された `jax.device_put_replicated` を Brax 0.14.2 が呼び出すため、各 GPU 学習スクリプトでは `playground_cartpole.ensure_brax_jax_compat()` により `jax.sharding.Mesh` / `NamedSharding` ベースのポリフィルをプロセス内でのみ当てている。また、JAX と Warp の VRAM 競合を避けるため `XLA_PYTHON_CLIENT_PREALLOCATE=false` を `jax` のインポート前に設定している。

### 7.1 Playground 環境の定義（`playground_cartpole.py`）

`PlaygroundCartPoleSwingUp` は `mujoco_playground._src.mjx_env.MjxEnv` を継承し、前半の `CartPoleSwingUpEnv` と同一のモデル（`models/cartpole.xml`）、制御周期（`FRAME_SKIP = 2`、$\Delta t = 0.02\,\mathrm{s}$）、エピソード長（`EPISODE_STEPS = 250`）、初期ノイズ（$\pm 0.05$）、観測 $(x, \cos\theta, \sin\theta, \dot{x}, \dot{\theta})$、報酬式、行動クリップ（$u \in [-1, 1]$）を実装している。

CPU 版との設計上の違いは次の 3 点である。

1. **純粋関数型 `State`**：`reset(rng)` と `step(state, action)` は環境インスタンスの内部状態を書き換えず、`mjx.Data`・観測・報酬・終了フラグ・`metrics`・`info` を保持する不変の `mjx_env.State`（Flax `struct.dataclass`）を `.replace(...)` で新しく返す。これにより `jax.vmap` と `jax.jit` による数千並列化が可能になる。
2. **Brax ラッパと自動リセット（`wrapper.wrap_for_brax_training`）**：`wrap_for_brax_training` は内側環境を順に `VmapWrapper`（または `BraxDomainRandomizationVmapWrapper`）$\rightarrow$ `EpisodeWrapper` $\rightarrow$ `BraxAutoResetWrapper` で包む。`PlaygroundCartPoleSwingUp.step` 自体は常に `done = 0.0` を返し、`EpisodeWrapper` が `steps >= 250` で `done = 1.0` および `state.info["truncation"] = 1.0` を立てる。`BraxAutoResetWrapper` は `done` が立った環境だけを `jp.where(done, reset_data, state.data)` でリセットし、`full_reset=False`（既定）なら初回リセット時の `first_data` / `first_obs` を使い回し、`full_reset=True` なら `env.reset` を再実行して毎回新しい初期状態へ戻す（本節では初期状態の多様性を保つため `full_reset=True` を指定した）。
3. **打ち切りの扱い**：`brax` の標準 `compute_ppo_loss` は `truncation_mask = 1 - truncation` を掛けて時間切れ境界で GAE 再帰と TD 誤差を遮断する（`bootstrap_on_timeout=True` と `state.info["time_out"]` を明示しない限り、時間切れ時の次状態価値ブートストラップは行わない）。

### 7.2 環境の一致検証と単体スループット（`05_check_playground_env.py`）

同一の初期状態と乱数行動列を 4 エピソード（$4 \times 250$ ステップ = $5.0\,\mathrm{s}$）与えて CPU 版 `CartPoleSwingUpEnv` と比較したところ、単精度（`float32`）の GPU 物理と倍精度（`float64`）の CPU 物理の差は小さく抑えられた。

| バックエンド | 最大観測差 $\max |o_{\mathrm{GPU}} - o_{\mathrm{CPU}}|$ | 最大報酬差 $\max |r_{\mathrm{GPU}} - r_{\mathrm{CPU}}|$ |
| --- | ---: | ---: |
| `impl="jax"`（既定） | $2.670 \times 10^{-4}$ | $8.121 \times 10^{-6}$ |
| `impl="warp"` | $2.143 \times 10^{-4}$ | $9.216 \times 10^{-6}$ |

続いて、`jax.vmap` + `jax.jit` + `jax.lax.scan` により `reset` と 250 ステップのランダム行動ロールアウトを並列数 $N \in \{256, 1024, 4096, 8192\}$ で計測した（5 回の中央値、JIT コンパイル時間は分離）。

| `impl` | `num_envs` | JIT 時間 [s] | ロールアウト時間 [ms] | 環境スループット [env-steps/s] |
| --- | ---: | ---: | ---: | ---: |
| `jax` | 256 | 3.76 | 591.63 | 108,176 |
| `jax` | 1,024 | 3.58 | 692.39 | 369,736 |
| `jax` | 4,096 | 3.81 | 811.87 | 1,261,288 |
| `jax` | 8,192 | 3.89 | 911.30 | 2,247,335 |
| `warp` | 256 | 1.02 | 108.50 | 589,836 |
| `warp` | 1,024 | 0.99 | 109.59 | 2,335,942 |
| `warp` | 4,096 | 1.03 | 118.30 | 8,655,935 |
| `warp` | 8,192 | 1.19 | 139.70 | 14,660,294 |

1 環境ステップあたり物理 2 サブステップ（`FRAME_SKIP = 2`）に加え観測・報酬計算・ランダム行動生成を含むため、06 章の物理のみの値より低いが、`impl="warp"` は `num_envs=8192` で約 1,466 万 env-steps/s に達し、小規模モデルでも `impl="jax"` より約 6.5 倍高速かつ JIT も約 1 秒と短い。

### 7.3 GPU 上の PPO と並列数の掃引（`06_train_ppo_gpu.py`）

`mujoco_playground` の `dm_control_suite` 用 `CartpoleSwingup` 設定を出発点とし、250 ステップ課題に合わせて `unroll_length = 25`、`num_minibatches = 16`（`batch_size = num_envs // 16`）、`num_updates_per_batch = 16`、`discounting = 0.995`、`learning_rate = 1e-3`、`entropy_cost = 5e-3`、`reward_scaling = 10.0`、`clipping_epsilon = 0.2`、`max_grad_norm = 0.5`、隠れ層 `(64, 64)` の MLP（`normalize_observations=True`）を用いた。OOM 後の GPU メモリ残留を防ぐため、各 `num_envs` は子プロセス（`--worker`）で独立実行している。

![Brax PPO sweep at 3M steps](../media/07_rl/07_ppo_gpu_curves.png)

#### 予算 $3 \times 10^6$ ステップ（CPU 前半と同等予算）

GPU 上の学習は、同じシードでも実行ごとに結果がわずかに変わる（XLA の並列リダクションの順序が固定されないため）。下表の `num_envs = 1024` を再実行したところ、学習時間は 20.47 s、成功率は 100 % で一致したが、最終評価リターンは 165.9 であった。表のリターンは 1 回の実行の値として読む。

| `num_envs` | 実ステップ数 | JIT 時間 [s] | 学習時間（JIT 除く）[s] | 学習速度 [steps/s] | 最終評価リターン | 成功率（最後 1 s） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 3,008,000 | 17.04 | 63.44 | 47,418 | 140.0 | 76.6% |
| 1,024 | 3,072,000 | 15.87 | 20.41 | 150,503 | 190.1 | 100.0% |
| 4,096 | 3,072,000 | 16.68 | 6.37 | 482,131 | 66.1 | 0.0% |

#### 予算 $2 \times 10^7$ ステップ（大規模並列向け）

`num_envs = 4096` は 1 バッチだけで $4096 \times 25 = 102,400$ ステップを消費するため、$3 \times 10^6$ ステップでは方策更新が 30 回しか行われず振り上げを習得しきれない。そこで予算を $2 \times 10^7$ ステップへ増やした結果（`outputs/07_ppo_gpu_sweep_20m.csv`, `outputs/07_ppo_gpu_curves_20m.png`）は次のとおりである。

| `num_envs` | 実ステップ数 | JIT 時間 [s] | 学習時間（JIT 除く）[s] | 学習速度 [steps/s] | 最終評価リターン | 成功率（最後 1 s） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 20,224,000 | 19.26 | 120.12 | 168,370 | 176.2 | 100.0% |
| 4,096 | 20,480,000 | 18.25 | 36.08 | 567,578 | 173.2 | 100.0% |

![Brax PPO sweep at 20M steps](../media/07_rl/07_ppo_gpu_curves_20m.png)

並列数を増やすと **単位時間あたりのサンプル生成速度（steps/s）** は劇的に上がる一方、**固定ステップ数あたりの更新回数** は減るため、並列数に応じたステップ予算（あるいは `num_updates_per_batch` の調整）が必要になる。4,096 並列では 2,048 万ステップ（約 200 バッチ）の学習本体がわずか 36.08 s で完了し、成功率 100.0% に達した。

### 7.4 CPU 版と GPU 版の比較・方策の転移検証（`07_evaluate_gpu.py`）

同じ環境での CPU 版（前半）と GPU 版（後半）の比較は次のとおりである。

| 実装 | 環境・並列数 | ステップ数 | 学習時間（JIT 除く） | 評価リターン | 成功率（64 試行） |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU（`02_train_ppo.py`、i7-14700F） | `mujoco.batch`（64 環境） | 3,000,000 | 43 s | 約 203 | 100% |
| GPU（`06_train_ppo_gpu.py`、RTX 5070） | Playground JAX（1,024 環境） | 3,072,000 | 20.41 s（JIT 15.87 s） | 190.1 | 100.0% |
| GPU（`06_train_ppo_gpu.py`、RTX 5070） | Playground JAX（4,096 環境） | 20,480,000 | 36.08 s（JIT 18.25 s） | 173.2 | 100.0% |

$3 \times 10^6$ 予算で最良だった GPU 方策（`num_envs=1024`、`outputs/07_ppo_gpu_params`）を読み込み、同一の 64 個の初期状態から `PlaygroundCartPoleSwingUp`（GPU）と `CartPoleSwingUpEnv`（CPU 単体環境、NumPy 観測を JAX 推論器へ渡す）の双方で決定的方策を評価した（`07_evaluate_gpu.py`）。

- **Playground GPU**：成功率 **100.00%**、平均リターン $189.1 \pm 1.5$、初倒立到達の中央値 $1.46\,\mathrm{s}$
- **CPU `CartPoleSwingUpEnv`**：成功率 **100.00%**、平均リターン $189.2 \pm 1.5$、初倒立到達の中央値 $1.46\,\mathrm{s}$
- 全 $64 \times 250$ ステップにわたる角度軌道の最大差 $\max |\theta_{\mathrm{GPU}} - \theta_{\mathrm{CPU}}|$：$2.609 \times 10^{-3}\,\mathrm{rad}$

![GPU policy evaluation on Playground and CPU](../media/07_rl/07_eval_gpu_angles.png)

![Playground PPO 方策による振り上げロールアウト](../media/07_rl/gpu_policy_swingup.gif)

Playground 上の Brax PPO で学習した方策（`num_envs=1024`）の決定的な振り上げロールアウトである（`07_rl/make_gifs.py` で生成）。

同じ環境仕様・観測表現・物理モデルで学習した方策は、実装や浮動小数点精度（`float32` と `float64`）が異なってもそのまま転移できる。

### 7.5 GPU での計算時間の内訳とボトルネックの変化（`08_time_breakdown_gpu.py`）

約 $3 \times 10^6$ ステップについて、(a) Brax ラッパ付き環境のステップのみ（`env_only`）、(b) 方策推論を含むロールアウト（`acting.generate_unroll`）、(c) PPO 学習全体（JIT 除く）の 3 つを個別にウォームアップ後計測し、環境・方策推論・SGD 更新の内訳を比較した（`outputs/07_time_breakdown_gpu.csv`）。GPU の内訳は差分で求めている：方策推論 = (b) − (a)、SGD・GAE 更新 = (c) − (b)。したがって「方策推論」には遷移データの収集（`generate_unroll` が返す配列の積み上げ）も含まれ、GPU の「その他」は定義上 0 になる。CPU の行は前半の学習ログの値で、ニューラルネットの推論と更新を分けて測っていないため、合計（34.0 s）を更新の列に置いた。

| 環境・並列数 | 実ステップ数 | 環境ステップ [s] | 方策推論とデータ収集 [s] | SGD・GAE 更新 [s] | その他（Python 等）[s] | 合計（JIT 除く）[s] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU（i7-14700F, 64 環境） | 3,000,000 | 3.9（9.1%） | — | 34.0（NN 合計 79.1%） | 5.1（11.9%） | 43.0 |
| GPU（RTX 5070, 256 環境） | 3,008,000 | 10.24（16.2%） | 32.67（51.6%） | 20.38（32.2%） | 0.0（0.0%） | 63.29 |
| GPU（RTX 5070, 1,024 環境） | 3,072,000 | 3.23（14.8%） | 8.93（41.0%） | 9.64（44.2%） | 0.0（0.0%） | 21.80 |
| GPU（RTX 5070, 4,096 環境） | 3,072,000 | 0.96（15.2%） | 2.29（36.2%） | 3.07（48.6%） | 0.0（0.0%） | 6.32 |

![CPU vs GPU time breakdown](../media/07_rl/07_time_breakdown_gpu.png)

この内訳から、CPU と GPU の違いが明確に見える。

1. **ホスト–デバイス間コピーと Python ループの消滅**：CPU 版では `mujoco.batch`（20 コア並列）が十分速い一方、PyTorch はシングルスレッドで NumPy 配列との橋渡しや Python の `for` ループ（約 5.1 s）が伴った。GPU 版ではロールアウト（`env.step` + `policy`）と GAE + 16 エポック $\times$ 16 ミニバッチの SGD 更新がすべて単一の XLA `jax.lax.scan` グラフに融合され、データが GPU メモリから出ない。上表の GPU の「その他」が 0 なのは差分の定義によるもので、ホスト側の時間を直接測ったわけではないが、ロールアウトと更新を回す本体のループには、ホストとデバイスの間のコピーが入らない（コピーが起きるのは評価とログ出力の区切りだけである）。
2. **損益分岐点と GPU 占有率**：256 並列の GPU（63.29 s）は CPU（43.0 s）より遅い。06 章で確認したように、`cartpole.xml` 程度の極小モデルでは数千並列未満で RTX 5070 の SM 占有率やカーネル起動・`scan` オーバーヘッドが支配的になるためである（加えて Brax PPO は CPU 版の 11,712 回に対して約 10 倍の 120,320 回 SGD ステップを回している）。1,024 並列で CPU を逆転し（21.80 s）、4,096 並列では環境・推論・更新のすべてが並列に縮んで **6.32 s**（環境 0.96 s、ニューラルネット合計 5.36 s）に達する。
3. **JIT コンパイル時間の固定費**：約 16〜18 s の XLA コンパイル時間が毎回かかるため、$3 \times 10^6$ ステップのような超短時間学習では総実行時間（JIT 込み）に占めるコンパイル費の割合が大きいが、$2 \times 10^7$ 〜 $2 \times 10^8$ ステップの本格学習では完全に無視できる。

### 7.6 Menagerie ロボットの学習：Unitree Go1（`09_go1_playground.py`）

MuJoCo Menagerie の四脚ロボット Unitree Go1 を用いた Playground の既存タスク `Go1JoystickFlatTerrain`（$n_q = 19, n_v = 18$、床接触あり、非対称 Actor-Critic：`state` 48 次元 / `privileged_state` 123 次元、ドメインランダム化有効、`impl="warp"`、`num_envs = 8192`）を、`locomotion_params.brax_ppo_config("Go1JoystickFlatTerrain")` の標準予算 $2 \times 10^8$ ステップで学習した。

なお、`go1_mjx.xml` はスループット優先で `iterations="1"` を指定しているため、MuJoCo Warp 4.1.0 では未収束警告が毎ステップ標準出力へ出力される。`09_go1_playground.py` では `opt._impl.warn_overflow = 0` でこれを抑止した。その結果、RTX 5070 上で定常時 **約 584 万 steps/s**（5,714,475〜5,844,699 steps/s）に達し、**総壁時計時間 407.7 s（約 6.8 分、学習本体 373.0 s）** で $206,438,400$ ステップを完走した。最終評価リターンは **$28.42 \pm 2.15$** であった。

![Go1 learning curve](../media/07_rl/07_go1_curve.png)

学習済み方策に対して前進＋旋回指令（$v_x = 1.0\,\mathrm{m/s},\ v_y = 0,\ \omega_z = 0.2\,\mathrm{rad/s}$）を与え、`MUJOCO_GL=egl` で `env.render(..., camera="track")` により描画した歩行ロールアウトが `media/07_rl/07_go1.gif`（`outputs/07_go1.gif` を縮小）である。

![Go1 walking rollout](../media/07_rl/07_go1.gif)

### 7.7 ヒューマノイドの学習：Unitree G1（`10_g1_playground.py`）

続いて、MuJoCo Menagerie のヒューマノイドロボット Unitree G1 を用いる Playground の `G1JoystickFlatTerrain` を、`locomotion_params.brax_ppo_config("G1JoystickFlatTerrain")` の標準設定（$2 \times 10^8$ ステップ、`num_envs = 8192`、`impl = "warp"`）で学習した（RTX 5070 12 GB 上で `num_envs = 8192` を減らさずに実行できた）。`Go1JoystickFlatTerrain` と共通する学習・描画処理は [`playground_locomotion.py`](playground_locomotion.py) にまとめている。なお、`g1_mjx` は `iterations = 3`、`ls_iterations = 5` を用いるため、Go1 と同様に MuJoCo Warp が毎ステップ未収束警告を出す。`10_g1_playground.py` でも `opt._impl.warn_overflow = 0` で抑止している。

#### 課題の定義（`G1JoystickFlatTerrain`）

環境定義（`mujoco_playground/_src/locomotion/g1/joystick.py` および `randomize.py`）の構成は以下のとおりである。

- **モデルと時間刻み**：自由関節（6 自由度）＋駆動関節 29 自由度（両脚 $6 \times 2$、腰 3、両腕 $7 \times 2$）で $n_q = 36, n_v = 35, n_u = 29$。物理刻み `sim_dt = 0.002 s`、制御周期 `ctrl_dt = 0.02 s`（1 制御ステップあたり 10 サブステップ）、`naconmax = 65536`、`njmax = 90` である。
- **観測（非対称 Actor-Critic）**：方策側の `state` は **103 次元**（骨盤の局所並進速度 3、ジャイロ 3、重力ベクトル 3、速度指令 $[v_x, v_y, \omega_z]$ 3、既定姿勢 `knees_bent` からの関節角偏差 29、関節角速度 29、前回行動 29、歩行位相 $\cos/\sin$ 4 で、いずれも一様ノイズ付き）。価値関数側の `privileged_state` は **216 次元**（`state` 103 次元に加え、ノイズなしのジャイロ・加速度計・重力・局所/世界並進・角速度 15、ノイズなし関節角・速度 58、骨盤高さ 1、アクチュエータ力 29、両足接地フラグ 2、両足先世界速度 6、滞空時間 2）。
- **行動と PD アクチュエータ**：行動 $a \in \mathbb{R}^{29}$ は既定姿勢 `knees_bent` からの目標関節角オフセットとして $q_{\mathrm{target}} = q_{\mathrm{default}} + 0.5\,a$（`action_scale = 0.5`）に変換され、MJCF 側の `position` アクチュエータ（腰・股・膝・肩・肘は `kp = 75`、足首ピッチは `kp = 20`、足首ロールと手首は `kp = 2`、関節粘性は XML の `<joint damping>` 側で付与）の `ctrl` に渡される。
- **報酬項**：目標速度追従（`tracking_lin_vel = 1.0`, `tracking_ang_vel = 0.75`, $\sigma = 0.25$）、歩容と足先（`feet_air_time = 2.0`, `feet_phase = 1.0` で位相に応じた目標足上げ高さ `0.15 m` に追従、`feet_slip = -0.25`）、姿勢維持（`orientation = -2.0` で胴体の上向きとわずかな前傾 `[0.073, 0, 1]` を誘導、`ang_vel_xy = -0.15`, `joint_deviation_hip = -0.25`, `joint_deviation_knee = -0.1`, `dof_pos_limits = -1.0`, `pose = -0.1`）、安全性・接触（`termination = -100.0`, `collision = -0.1` で手と大腿の自己衝突を抑制、`contact_force = -0.01` で $500\,\mathrm{N}$ 超の床反力を抑制、`stand_still = -1.0`）の加重和に `dt = 0.02` を掛ける。
- **終了条件（termination）**：胴体が横転・転倒（`get_gravity(data, "torso")[-1] < 0`）、両足同士または足と脛の自己衝突（`right_foot_left_foot`, `left_foot_right_shin`, `right_foot_left_shin`）、あるいは `qpos`/`qvel` の `NaN` 発生。
- **ドメインランダム化と外乱**：`g1.randomize.domain_randomize` が並列環境ごとに床・足の摩擦係数（$\mathcal{U}(0.4, 1.0)$）、関節摩擦損失（$\times\mathcal{U}(0.5, 2.0)$）、アーマチュア（$\times\mathcal{U}(1.0, 1.05)$）、全リンク質量（$\times\mathcal{U}(0.9, 1.1)$）、胴体追加質量（$+\mathcal{U}(-1.0, 1.0)\,\mathrm{kg}$）、初期関節角 `qpos0`（$+\mathcal{U}(-0.05, 0.05)$）を揺らす。さらに G1 ではエピソード中に 5〜10 s 間隔で速度外乱（`push_config.enable = True`, $0.1\text{〜}2.0\,\mathrm{m/s}$）が加わる（Go1 の平坦課題では `pert_config.enable = False`）。

#### Go1 と比べて二足歩行が難しい理由と計算負荷の違い

1. **支持多角形の狭さと動的安定性**：四脚の Go1 は 2〜4 脚が接地して重心周りの静的な余裕が大きいのに対し、二足の G1 は片脚支持期に支持基底面が足裏 1 枚分に限られ、本質的に倒立振子として絶えず重心移動と着地位置でバランスをとる必要がある（転倒ペナルティ `-100.0`、胴体姿勢 `-2.0`）。
2. **高自由度・自己衝突・歩行位相**：駆動関節が 12 から 29 に増え、腕や腰の振れを含めて協調させつつ両脚・手と腿の自己衝突を避ける必要がある。また `phase`（$1.25\text{〜}1.5\,\mathrm{Hz}$ の左右逆相クロック）と `feet_phase` によって遊脚期と立脚期のリズムを与えている。
3. **1 ステップあたりの物理計算負荷**：`sim_dt = 0.002 s`（制御 1 ステップあたり 10 サブステップ、Go1 の 2 倍）、ソルバ反復 `iterations = 3`（Go1 の 3 倍）、$n_v = 35$（Go1 の約 2 倍）、制約上限 `njmax = 90`（Go1 の 2.25 倍）とメッシュ/カプセル衝突判定のため、同じ 8,192 並列でもスループットは Go1 の約 1/30 になる。

#### Go1 vs G1 の実測比較（RTX 5070 12 GB、`impl="warp"`、`num_envs = 8192`）

| 項目 | Unitree Go1（`09_go1_playground.py`） | Unitree G1（`10_g1_playground.py`） |
| --- | ---: | ---: |
| 自由度（$n_q / n_v / n_u$） | $19 / 18 / 12$ | $36 / 35 / 29$ |
| 観測次元（`state` / `privileged_state`） | $48 / 123$ | $103 / 216$ |
| `sim_dt` / `iterations` | $0.004\,\mathrm{s}$ / $1$ | $0.002\,\mathrm{s}$ / $3$ |
| 実ステップ数 | 206,438,400 | 202,342,400 |
| 定常スループット [steps/s] | 約 584 万（5,714,475〜5,844,699） | 約 19.0 万（187,677〜190,893） |
| 総壁時計時間（うち学習本体） | 407.7 s（373.0 s） | 1197.7 s（1086.7 s） |
| 非学習時間（初期評価 JIT＋評価20回等） | 34.7 s | 110.9 s（初回評価 JIT 18.9 s、初回学習エポックに訓練 JIT 約 16.9 s 含む） |
| 最終評価リターン | $28.42 \pm 2.15$ | $14.29 \pm 8.13$ |

学習開始直後は転倒ペナルティにより評価リターンが $-6.22 \pm 1.88$ から始まり、約 4,000 万ステップで正に転じ、2 億ステップ（202,342,400 ステップ）で $14.29 \pm 8.13$（最高 $14.61 \pm 8.99$）に達した（総実行時間 1197.7 s $\approx$ 20.0 分）。同じ設定で再実行すると最終評価リターンは $13.91 \pm 8.86$、総実行時間は 1197.3 s であった。GPU 上の学習は同じシードでも実行ごとにわずかに変わる（[docs/roadmap.md](../docs/roadmap.md)）。

![G1 learning curve](../media/07_rl/07_g1_curve.png)

学習済み方策に前進指令（$v_x = 0.5\,\mathrm{m/s},\ v_y = 0,\ \omega_z = 0$、環境の指令範囲 `lin_vel_x = [-1.0, 1.0]` 内）を与えて 200 ステップ（4.0 s）決定的ロールアウトを実行したところ、早期終了（転倒・自己衝突）なしで $1.91\,\mathrm{m}$（平均約 $0.48\,\mathrm{m/s}$、$[0.23, 0.29] \to [1.85, -0.73]$）を安定して歩行した（`media/07_rl/07_g1.gif`）。

![G1 walking rollout](../media/07_rl/07_g1.gif)

---

## 8. sim-to-real に向けた論点

シミュレーションで高い報酬を得た方策を実機へ移すには、モデル誤差・センサ・遅延・同定の 4 点を系統的に扱う必要がある。

1. **ドメインランダム化（Domain Randomization）**：`Go1JoystickFlatTerrain` が呼び出す `go1.randomize.domain_randomize(model, rng)` は、`jax.vmap` で並列環境ごとに `geom_friction`（床摩擦 $\mathcal{U}(0.4, 1.0)$）、`dof_frictionloss`（$\times \mathcal{U}(0.9, 1.1)$）、`dof_armature`（$\times \mathcal{U}(1.0, 1.05)$）、胴体質量・全リンク質量、重心オフセット `body_ipos`、初期関節角 `qpos0` を揺らす `mjx.Model` バッチと `in_axes` を返す。`BraxDomainRandomizationVmapWrapper` がこれを `vmap` 軸に差し替えるため、GPU 並列を保ったまま物理パラメータの分布に対してロバストな方策を学習できる。
2. **観測ノイズと非対称 Actor-Critic**：実機の IMU・関節エンコーダにはノイズが乗る。`Go1JoystickFlatTerrain` は方策側の観測 `state` にジャイロ・重力方向・関節角・関節速度・並進速度のノイズ（`noise_config`）を加える一方、学習時のみ使う価値関数側 `privileged_state` にはノイズなしの真値、足先接地状態、足先速度、外乱印加フラグなど 123 次元の特権情報を渡している。
3. **行動遅延とアクチュエータ動特性**：実機では通信・制御周期・低レイヤ PD 制御による 1〜2 ステップ程度の遅延やトルク飽和が存在する。学習環境では前回行動 `last_act` や前々回行動 `last_last_act` を観測・行動変化率ペナルティ（`action_rate`）に含めたり、ランダムな遅延バッファや外乱力（`pert_config`）を導入したりして急激な指令変化を抑える。
4. **システム同定（`mujoco.sysid`）**：ランダム化の幅を闇雲に広げると保守的で性能の低い方策になりやすいため、実機ログから物理パラメータを同定してモデルとの乖離を縮めることも重要である。MuJoCo 4.1.0 には `mujoco.sysid` サブパッケージ（`optimize`, `Parameter`, `ParameterDict`, `model_residual`, `sysid_rollout`, `apply_delay` など）が同梱されているが、オプショナル依存（`mujoco[sysid]`）の位置付けであり、追加依存（`colorama` など）のない環境で `python -c "import mujoco.sysid"` を確認したところ、`__init__.py` 内の `try ... except ModuleNotFoundError` により名前空間は空であった（実利用時は `mujoco[sysid]` の追加導入が必要になる）。

---

## GPU サンプル一覧

| ファイル | 内容 |
| --- | --- |
| [`playground_cartpole.py`](playground_cartpole.py) | `MjxEnv` 継承の台車振り子振り上げ環境（`CartPoleSwingUpEnv` と同一仕様） |
| [`05_check_playground_env.py`](05_check_playground_env.py) | CPU 環境との軌道一致検証と `jax.vmap`+`jit` 単体スループット計測（`jax` / `warp`） |
| [`06_train_ppo_gpu.py`](06_train_ppo_gpu.py) | Brax PPO による学習と `num_envs` 掃引（子プロセス実行、3M / 20M ステップ） |
| [`07_evaluate_gpu.py`](07_evaluate_gpu.py) | 保存済み Brax 方策の Playground（GPU）および CPU 単体環境への転移評価 |
| [`08_time_breakdown_gpu.py`](08_time_breakdown_gpu.py) | 環境・方策推論・PPO 更新の計算時間内訳計測と CPU 版との比較図生成 |
| [`09_go1_playground.py`](09_go1_playground.py) | `Go1JoystickFlatTerrain` の学習（2 億ステップ）、曲線、EGL による GIF 描画 |
| [`10_g1_playground.py`](10_g1_playground.py) | `G1JoystickFlatTerrain` の学習（2 億ステップ）、曲線、EGL による GIF 描画 |
| [`playground_locomotion.py`](playground_locomotion.py) | `09_go1_playground.py` と `10_g1_playground.py` の共通学習・描画ヘルパ |
| [`make_gifs.py`](make_gifs.py) | 本章（CPU / GPU）のサンプルの挙動を `media/07_rl/` に GIF 出力（`07_go1.gif`, `07_g1.gif` 縮小含む） |

---

## 参考文献

- K. Zakka, B. Tabanpour, Q. Liao, M. Haiderbhai, S. Holt, J. Y. Luo, A. Allshire, E. Frey, K. Sreenath, L. A. Kahrs, C. Sferrazza, Y. Tassa, and P. Abbeel, "MuJoCo Playground: An Open-Source Framework for GPU-Accelerated Robot Learning and Sim-to-Real Transfer," arXiv:2502.08844, 2025, https://arxiv.org/abs/2502.08844
- C. D. Freeman, E. Frey, A. Raichuk, S. Girgin, I. Mordatch, and O. Bachem, "Brax — A Differentiable Physics Engine for Large Scale Rigid Body Simulation," *NeurIPS Datasets and Benchmarks*, 2021, https://github.com/google/brax
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017, https://arxiv.org/abs/1707.06347
- N. Rudin, D. Hoeller, P. Reist, and M. Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," *Conference on Robot Learning (CoRL)*, PMLR 164, pp. 91–100, 2022, https://arxiv.org/abs/2109.11978
- MuJoCo Documentation, "MuJoCo XLA (MJX)" and "MuJoCo Warp," https://mujoco.readthedocs.io/en/stable/mjx.html , https://mujoco.readthedocs.io/en/stable/mjwarp/index.html
- Google DeepMind, *MuJoCo Menagerie: A collection of high-quality simulation models for MuJoCo*, https://github.com/google-deepmind/mujoco_menagerie
