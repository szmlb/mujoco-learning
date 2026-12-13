# 05_gpu_parallel：MJX（JAX / Warp）と MuJoCo Warp による GPU 並列化

CPU の `mujoco.batch` が数十〜数千並列で威力を発揮するのに対し、NVIDIA GPU 上では **MJX（MuJoCo XLA）** および **MuJoCo Warp** を用いることで数千〜数万の環境を同時に進められる。本章では MJX の 2 つのバックエンド（`impl='jax'` と `impl='warp'`）、および `mujoco.mjx.third_party.mujoco_warp` の直接利用を比較し、モデルの規模や接触数に応じた計算速度の損益分岐点と、MJX-JAX による軌道最適化（自動微分）を確かめる。

## 1. 環境構築と実行条件

### 1.1 パッケージ導入

既存の `ai` 環境（PyTorch cu128 や `datasets` / `lerobot` と共有）に GPU 版 MJX と Playground を導入したコマンドは次のとおりである。

```bash
conda run -n ai pip install "mujoco-mjx[warp]" playground "jax[cuda12]" "fsspec==2026.2.0"
```

`fsspec==2026.2.0` を明示的に固定しているのは、`datasets` / `lerobot` が要求する `fsspec` のバージョンと衝突して既存環境が壊れるのを防ぐためである。また、JAX は既定で GPU メモリの大半（約 75%）を事前確保するため、Warp の CUDA メモリプールと VRAM を奪い合わないよう、各スクリプトでは `jax` のインポート前に次を設定している。

```python
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
```

### 1.2 検証環境

本章の数値と図は、すべて次のローカルワークステーションで実測した結果である。

| 項目 | 仕様・バージョン |
| --- | --- |
| CPU | Intel Core i7-14700F（20 コア 28 スレッド） |
| GPU | NVIDIA GeForce RTX 5070（12 GB VRAM / 12,227 MiB） |
| GPU ドライバ / CUDA | 580.178.04（Warp 認識：CUDA Toolkit 13.4, Driver 13.0） |
| Python / 環境 | Python 3.12（conda `ai` 環境） |
| `mujoco` / `mujoco-mjx` | 4.1.0 |
| `jax` | 0.12.1 |
| `warp-lang` | 1.19.0 |
| `optax` | 0.2.9 |

---

## 2. MJX の基本と 2 つのバックエンド（`01_mjx_basics.py`）

MJX は `mujoco.mjx` として提供され、`mjx.put_model(m, impl=...)` により 2 種類の GPU バックエンドを同じ JAX の関数型インタフェースから呼び出せる。

- **`impl='jax'`（MJX-JAX）**：MuJoCo の物理演算をすべて純粋な `jax.numpy` 演算で書き直した実装。XLA コンパイラが融合最適化を行い、`jax.grad` を含む JAX 変換がそのまま通る。
- **`impl='warp'`（MJX-Warp）**：内部で **MuJoCo Warp** の CUDA カーネルを JAX FFI 経由で呼び出す実装。疎な制約処理やブロードフェーズ／ナローフェーズ衝突判定を持ち、特に接触の多い大規模シーンで高速・省メモリに動作する。

### 2.1 主要 API と不変 PyTree スタイル

C/C++ ベースの通常版 MuJoCo（`MjData` をインプレースに書き換える）と異なり、MJX の `mjx.Model` と `mjx.Data` は **不変（immutable）な JAX PyTree**（`PyTreeNode`）である。状態を更新する際は、元のオブジェクトを書き換えずに `.replace(...)` で新しい PyTree を返す。

| 関数 | 役割 | `impl='jax'` と `impl='warp'` の違い |
| --- | --- | --- |
| `mjx.put_model(m, impl=...)` | `MjModel` をデバイスへ転送し `mjx.Model` を作る | 同じ呼び出し方。Warp は既定で `graph_mode=WARP`（CUDA グラフ有効） |
| `mjx.make_data(...)` | デバイス上に `mjx.Data` を初期化する | `jax` は `make_data(mx)` を受け取れるが、**`warp` はホスト側 `MjModel`（`m`）と容量上限 `naconmax`, `njmax` が必要** |
| `mjx.put_data(m, d, impl=...)` | 既存の `MjData` の状態をデバイスへ転送する | `warp` では同様に `naconmax`, `njmax` を指定する |
| `mjx.get_data(m, dx)` | `mjx.Data` をホスト側の `MjData`（バッチ時はリスト）へ戻す | 共通。毎ステップ呼ぶとデバイス・ホスト間転送がボトルネックになる |

Warp バックエンドにおける 2 つの容量指定の意味に注意が要る。

- **`naconmax`**：**全ワールド合計（across all worlds）** の最大接触数。JAX の `vmap` で並列化しても接触配列（`contact__pos` など）は全ワールド共有の 1 次元プールとして確保されるため、$N_{\text{world}}$ 並列で 1 ワールドあたり最大 $C$ 個の接触が生じるなら $N_{\text{world}} \cdot C$ 以上を指定する。
- **`njmax`**：**1 ワールドあたり（per world）** の最大制約行数（`nefc` の上限）。

### 2.2 実行結果（`cartpole.xml`、8 並列、100 ステップ = 1.00 s）

`01_mjx_basics.py` では `cartpole.xml` に対し、異なる初期位置・初期角速度・一定制御入力を与えた 8 ワールドを `jax.vmap` と `jax.jit`（内部で `jax.lax.scan`）で 100 ステップ進め、CPU の `mujoco.mj_step`（倍精度 `float64`）と比較した。

```text
PyTree immutability check: original qvel=[0. 0.], replaced qvel=[ 0.5 -0.5]
Batched qpos shapes: jax=(8, 2), warp=(8, 2)

After 100 steps (1.00 s), nworld=8:
  max |qpos_jax  - qpos_cpu | = 1.221e-06  (qvel: 1.624e-05)
  max |qpos_warp - qpos_cpu | = 8.376e-07  (qvel: 1.430e-05)
  max |qpos_jax  - qpos_warp| = 9.537e-07  (qvel: 2.861e-06)

get_data returned 8 MjData objects (jax) and 8 MjData objects (warp).
  world 0 qpos (CPU) : [-1.80033726  4.54840535]
  world 0 qpos (JAX) : [-1.8003372   4.54840612]
  world 0 qpos (Warp): [-1.8003372   4.54840517]
```

GPU 側は単精度（`float32`）で計算されるため、`float64` の CPU 実装との差は 100 ステップ後で $10^{-6}$ 程度（単精度の丸め誤差の蓄積範囲）に収まっている。

![MJX-Warp による box_pile 6 並列ロールアウト](../media/05_gpu_parallel/mjx_box_pile.gif)

`box_pile.xml`（32 個の自由剛体箱の落下と接触）を初期高さと姿勢を変えて 6 並列で `MJX-Warp` 上で進め、返された `qpos` を CPU で描画した例である（`05_gpu_parallel/make_gifs.py` で生成）。

---

## 3. MuJoCo Warp を直接使う方法との比較（`02_mujoco_warp_direct.py`）

`mujoco-mjx` 4.1.0 には MuJoCo Warp が `mujoco.mjx.third_party.mujoco_warp` として同梱（vendored）されており、追加インストールなしで直接インポートして利用できる。

### 3.1 API の違い

| 観点 | MuJoCo Warp 直接（`mjw`） | MJX-Warp（`mjx`, `impl='warp'`） |
| --- | --- | --- |
| 配列型 | `wp.array`（Warp 配列） | `jax.Array`（JAX 配列） |
| 更新スタイル | **ミュータブル（インプレース）**：`mjw.step(mw, dw)` は戻り値なし | **イミュータブル PyTree**：`dx = mjx.step(mx, dx)` |
| 並列数の指定 | `mjw.make_data(m, nworld=NWORLD, ...)` で明示 | `jax.vmap` で暗黙にバッチ化 |
| グラフキャプチャ | `with wp.ScopedCapture(): ...` で明示的に記録し `wp.capture_launch` | `put_model` 既定の `graph_mode=WARP` により JAX FFI 内で自動実行 |
| ホストへの取り出し | `mjw.get_data_into(d_host, m, dw, world_id=0)`（1 ワールドずつ） | `mjx.get_data(m, dx)`（バッチなら `MjData` のリスト） |
| エコシステム連携 | PyTorch（DLPack 経由でゼロコピー連携しやすい）、Warp カーネル | JAX / Flax / Brax / Playground（`jit`, `vmap`, `lax.scan`） |

### 3.2 実行時間と CUDA グラフの効果（`cartpole.xml`, `nworld=1024`, `nstep=200`, 5 回の中央値）

`02_mujoco_warp_direct.py` では、同じ初期状態と制御入力に対し、(a) Python ループで毎回カーネルを起動する eager 実行、(b) 1 ステップを CUDA グラフ化して Python から 200 回起動、(c) 200 ステップ全体を 1 つの CUDA グラフにして 1 回起動、(d) MJX-Warp（`jax.jit` + `jax.lax.scan`）の 4 通りを計測した。

| 実行方式 | 200 ステップ時間 [ms] | スループット [steps/s] | eager 版との最大 `qpos` 差 |
| --- | ---: | ---: | ---: |
| `mjw direct (eager, Python loop)` | 349.76 | 585,550 | — |
| `mjw direct (1-step graph x NSTEP)` | 31.76 | 6,449,071 | `0.000e+00` |
| `mjw direct (NSTEP-step graph)` | 30.97 | 6,613,077 | `0.000e+00` |
| `MJX-Warp (jit + lax.scan)` | 36.09 | 5,674,234 | `2.003e-05` |

1 ステップあたり数十個の小さな CUDA カーネルが起動されるため、CUDA グラフを使わない eager 実行ではカーネル起動と Python のオーバーヘッドが支配的になり **約 11 倍遅い**。1 ステップでも CUDA グラフ化すればオーバーヘッドはほぼ消え、200 ステップ一括グラフではさらにわずかに速くなる（6.61M steps/s）。MJX-Warp は JAX FFI でのマーシャリングと `lax.scan` 分だけ約 14% 遅いが、JAX で書いた方策ネットワークと XLA グラフ内で一体化できる利点がある。

---

## 4. スループット比較と損益分岐点（`03_throughput_gpu.py`）

04 章の `03_throughput.py` と同じ 2 つのモデルで、`nworld` を `1, 16, 64, 256, 1024, 4096, 16384` と増やしながら 200 ステップ（`NSTEP=200`）のスループットを比較した。CPU は `mujoco.batch`（`nthread = 28`）、GPU は `jax.lax.scan` による 200 ステップ一括実行でウォームアップ後に `jax.block_until_ready` を呼び、3 回計測の中央値を採った（JIT コンパイル時間は除外）。

### 4.1 接触数の検証（`box_pile.xml`）

`box_pile.xml` は 32 個の自由剛体の箱が床に落下して積み重なるシーンであり、CPU での 200 ステップ実行では終端接触数 `ncon = 226`、200 ステップ中の最大接触数 `260`、最大制約行数 `nefc = 1040` を観測した。そこで MJX-Warp には余裕を持って `naconmax = 300 * nworld`、`njmax = 1200` を与えた。実行後の `overflow` はすべての並列数で `0`、1 ワールドあたり平均接触数 `nacon / nworld` は `256.0〜258.9`（MJX-JAX では `dist < 0` の活性接触数が `256.0〜260.0`）であり、接触が取りこぼされていないことを確認した。

### 4.2 計測結果

![CPU mujoco.batch vs MJX-JAX vs MJX-Warp](../media/05_gpu_parallel/throughput.png)

#### `cartpole.xml`（$n_q = 2, n_v = 2$、接触なし）

| `nworld` | CPU `batch` (28T) [steps/s] | MJX-JAX [steps/s] | MJX-JAX JIT [s] | MJX-Warp [steps/s] | MJX-Warp JIT [s] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,015,687 | 6,025 | 1.91 | 6,948 | 0.70 |
| 16 | 7,243,998 | 102,292 | 1.73 | 108,640 | 0.32 |
| 64 | 11,003,417 | 406,206 | 1.66 | 427,368 | 0.32 |
| 256 | 12,995,854 | 1,499,546 | 1.74 | 1,576,202 | 0.32 |
| 1,024 | 13,920,014 | 5,752,395 | 1.79 | 6,368,891 | 0.33 |
| 4,096 | 14,364,005 | 17,220,557 | 1.79 | 23,940,150 | 0.34 |
| 16,384 | 14,202,301 | 33,355,732 | 1.84 | 64,443,724 | 0.37 |

#### `box_pile.xml`（$n_q = 224, n_v = 192$、32 箱の接触あり）

| `nworld` | CPU `batch` (28T) [steps/s] | MJX-JAX [steps/s] | MJX-JAX JIT [s] | MJX-Warp [steps/s] | MJX-Warp JIT [s] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,772 | 519 | 4.52 | 2,044 | 0.90 |
| 16 | 72,138 | 2,462 | 5.55 | 24,838 | 0.43 |
| 64 | 103,942 | 3,410 | 9.10 | 78,400 | 0.48 |
| 256 | 115,086 | 3,666 | 20.63 | 180,862 | 0.60 |
| 1,024 | 78,454 | OOM | — | 236,043 | 1.19 |
| 4,096 | 78,838 | — | — | 232,651 | 3.85 |
| 16,384 | 79,100 | — | — | OOM | — |

注：`box_pile.xml` の MJX-Warp は `nworld=4096`（`overflow=0`）まで完走し、`nworld=16384` で 12 GB の VRAM が尽きた。JAX と Warp は OOM の後も同じプロセス内で GPU メモリを確保したままになるため、スクリプトは（モデル, impl）ごとの掃引を子プロセス（`--worker`）で実行している。こうしないと、直前の MJX-JAX の OOM の影響で MJX-Warp が `nworld=4096` で早々に OOM になる。

### 4.3 損益分岐点（Break-even）の考察

実測値と対数補間による損益分岐点（GPU が 28 スレッド CPU を上回る `nworld`）は次のとおりである。

| モデル | バックエンド | 最初に CPU を上回った `nworld` | 対数補間した損益分岐点 `nworld` |
| --- | --- | ---: | ---: |
| `cartpole.xml` | MJX-JAX | 4,096 | 約 3,240 |
| `cartpole.xml` | MJX-Warp | 4,096 | 約 2,370 |
| `box_pile.xml` | MJX-JAX | なし（OOM まで CPU 未満） | — |
| `box_pile.xml` | MJX-Warp | 256 | 約 110 |

ここから次の 3 点が読み取れる。

1. **軽量モデル（`cartpole.xml`）では CPU も極めて速い**：28 スレッドの CPU で 14M steps/s に達するため、カーネル起動やメモリ帯域を埋めるために数千並列（損益分岐点 2,300〜3,200 並列）以上にして初めて GPU が逆転する。`nworld=16384` では MJX-Warp が 64.5M steps/s（CPU の約 4.5 倍）に達する。
2. **接触の多いモデル（`box_pile.xml`）では MJX-Warp の損益分岐点が低い**：箱の衝突・制約計算が重いため CPU は約 79k〜115k steps/s で頭打ちになり、MJX-Warp は **約 110 並列** で早くも CPU を抜く。`nworld=1024` では約 237k steps/s と CPU の約 3 倍になる。
3. **MJX-JAX が大規模・接触モデルで破綻する理由**：MJX-JAX は制約ヤコビアン $J$ や接触配列を、全候補ジオメトリ対の上限（`box_pile.xml` では `ncon = 2112`、制約行 $2112 \times 4 = 8448$）に基づく **密なテンソル** として静的確保する。そのため `nworld=1024` の `dot_general` で単一の中間バッファ `(1024, 8448, 192)` だけで **6.20 GiB** を要求して `RESOURCE_EXHAUSTED`（OOM）になり、256 並列でも不要なゼロ要素の計算により 3,666 steps/s に留まる。一方 MJX-Warp は疎な制約表現と動的な活性接触プール（`nacon`）を使うため、同じシーンを 60 倍以上高速かつ省メモリで回せる。

---

## 5. MJX-JAX による自動微分と軌道最適化（`04_autodiff.py`）

MJX-JAX は演算がすべて純粋な JAX プリミティブで構成されているため、`jax.lax.scan` でつないだシミュレーション軌道全体に対して `jax.grad`（リバースモード自動微分）を適用できる。

### 5.1 問題設定（`pendulum.xml` の振り上げ）

`models/pendulum.xml`（質量 $m = 1\,\mathrm{kg}$、長さ $l = 1\,\mathrm{m}$、最大重力トルク $mgl = 9.81\,\mathrm{N\cdot m}$）は $\theta = 0$ が真下、$\theta = \pm\pi$ が真上である。アクチュエータのトルク上限が $5.0\,\mathrm{N\cdot m} < mgl$ であるため、静止状態から直接持ち上げることはできず、一度振ってからエネルギーを蓄えて振り上げる必要がある。

刻み幅 $\Delta t = 0.01\,\mathrm{s}$、ホライゾン $T = 230$ ステップ（$2.30\,\mathrm{s}$）の開ループ入力列 $u_k = 5\tanh(\theta_{\mathrm{raw}, k})$ に対し、終端誤差と微小な制御正則化の損失

$$
L(u_{\mathrm{raw}}) = \bigl(1 + \cos \theta_T\bigr) + 0.02\,\dot{\theta}_T^2 + 10^{-4}\,\frac{1}{T}\sum_{k=0}^{T-1} u_k^2
$$

を最小化する。`optax.adam`（学習率 0.1、300 反復）を用い、真下の鞍点（勾配ゼロ）を避けるため小さな正弦波から開始した。

### 5.2 勾配検証と最適化結果

まず中心有限差分（刻み幅 $\varepsilon = 5 \times 10^{-3}$）と `jax.grad` を比較した。

```text
=== Gradient check: jax.grad vs central finite differences ===
  step  25: jax.grad=-0.001466, central_FD=-0.001466, rel_err=3.009e-05
  step  75: jax.grad=-0.012419, central_FD=-0.012422, rel_err=1.949e-04
  step 150: jax.grad=+0.008782, central_FD=+0.008810, rel_err=3.135e-03
Max relative error across checked steps: 3.135e-03
```

単精度 `float32` での差分にもかかわらず相対誤差 $3.0 \times 10^{-5} \sim 3.1 \times 10^{-3}$ で一致している。続いて Adam で 300 ステップ最適化すると（コンパイル込み 61.58 s、うち初回 JIT 8.02 s）、損失は `1.908191` から `0.012476` まで低下し、終端は $\theta_T = -3.0570\,\mathrm{rad}$（$\cos\theta_T = -0.99643$、頂点まで約 $0.085\,\mathrm{rad}$）に到達した。

![MJX-JAX Pendulum Swing-Up Optimization](../media/05_gpu_parallel/autodiff_pendulum.png)

![MJX-JAX 自動微分による振り上げ最適化の反復過程](../media/05_gpu_parallel/autodiff_pendulum.gif)

初期入力（iter 0）から Adam 反復 30、100、300 回目の軌道を並べて示しており、反復を重ねてエネルギーを蓄え頂点へ振り上げる入力列が得られる（`05_gpu_parallel/make_gifs.py` で生成）。

最適化されたトルク波形を見ると、最初に $+5\,\mathrm{N\cdot m}$ で逆側（$+1\,\mathrm{rad}$ 付近）へ振り出し、$t \approx 0.85\,\mathrm{s}$ で $-5\,\mathrm{N\cdot m}$ に切り替えて下をくぐりながら一気に振り上げ、$t \approx 2.0\,\mathrm{s}$ で再び $+5\,\mathrm{N\cdot m}$ へ切り替えて頂点付近で制動するという、エネルギーポンピングの典型的なバンバン制御が自動微分だけで得られている。

### 5.3 自動微分が MJX-JAX 限定である理由と注意点

`04_autodiff.py` で同じ 1 ステップ微分を `impl='warp'` に対して呼ぶと、次のエラーで失敗する。

```text
ValueError: The FFI call to `jax_callable_variadic_tuple__locals__callable_wrapper__locals__func_wrapper_0` cannot be differentiated. You can use `jax.custom_jvp` or `jax.custom_vjp` to add support.
```

MJX-Warp は計算本体を JAX FFI 経由でコンパイル済み Warp CUDA カーネルに丸投げしており、FFI 境界の JVP / VJP ルールが定義されていないためである。

さらに、MJX-JAX を使う場合でも次の **3 つの落とし穴** がある。

1. **拘束ソルバと `lax.while_loop`**：`cartpole.xml` のように関節可動域（`limited="true"`）や接触が存在するモデルでは `mjx._src.solver.solve` が呼ばれ、既定（`m.opt.iterations > 1`）では内部で `jax.lax.while_loop` を使う。JAX のリバースモード自動微分（`jax.grad`）は動的な反復回数の `while_loop` を微分できず、次のエラーを出す（`04_autodiff.py` でも実測確認済み）。
   ```text
   ValueError: Reverse-mode differentiation does not work for lax.while_loop or lax.fori_loop with dynamic start/stop values.
   ```
   回避策は、拘束のないモデルを使うか、`iterations=1`（固定回数展開）にするか、あるいはパラメータ数が少なければフォワードモード微分（`jax.jacfwd`）を使うことである。
2. **接触の不連続性**：剛体接触は衝突の瞬間や離脱で勾配が不連続またはゼロになりやすく、長時間の接触をまたぐ勾配は局所解に陥りやすい（実用ではソフト接触緩和や確率的平滑化を併用する）。
3. **長いホライゾンと勾配爆発・消失・メモリ消費**：リバースモード AD は `lax.scan` の各ステップの中間状態をテープとして保持（または再計算）するため、ホライゾンが長くなると VRAM 消費とコンパイル時間が増大する。また、不安定系や高剛性系を長く展開するとヤコビアンの積により勾配が指数的に爆発または消失しやすい。

---

## 6. 使い分けの指針

| 手段 | 向いている用途 | 避けるべき場面 |
| --- | --- | --- |
| **CPU `mujoco.batch`** | 小〜中並列（数十〜千）、MuJoCo の全機能（複雑な接触、プラグイン、任意モデル、倍精度、`expand` による多様なランダム化）がそのまま欲しい場合、小モデルの低遅延実行 | 接触の多い中〜大規模モデルを数千並列以上で回す強化学習 |
| **MJX-Warp（`impl='warp'`）** | **GPU 並列の基本選択**。数千〜数万並列の強化学習（MuJoCo Playground / Brax）、接触を含むロボット・操作タスク | 物理ステップをまたぐ自動微分（`jax.grad`）が必要な場合 |
| **MJX-JAX（`impl='jax'`）** | **物理の自動微分が必要な場合**（軌道最適化、微分可能制御、システム同定）、あるいは接触の少ない極めて小さなシーンを大量並列化する場合 | 接触や自由度の多いモデル（密テンソル化で OOM になりやすく非常に遅い） |
| **MuJoCo Warp 直接（`mjw`）** | JAX を使わず PyTorch 等と直接連携したい場合、CUDA グラフやメモリ割り当て（`nworld`, `nconmax`, `njmax`）を明示的に細かく制御したい場合 | JAX / Flax / Brax ベースの既存学習ループにそのまま組み込みたい場合 |

---

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| [`01_mjx_basics.py`](01_mjx_basics.py) | `put_model`, `make_data`, `put_data`, `get_data`、PyTree `.replace`、JAX / Warp と CPU の精度比較 |
| [`02_mujoco_warp_direct.py`](02_mujoco_warp_direct.py) | `mujoco_warp` 直接 API（eager / CUDA Graph）と MJX-Warp の API・速度・一致度比較 |
| [`03_throughput_gpu.py`](03_throughput_gpu.py) | `cartpole.xml` / `box_pile.xml` の CPU `batch`・MJX-JAX・MJX-Warp スループット比較と損益分岐点 |
| [`04_autodiff.py`](04_autodiff.py) | MJX-JAX + `optax.adam` による振り上げ軌道最適化、有限差分検証、Warp / 拘束の失敗例 |
| [`make_gifs.py`](make_gifs.py) | 本章のサンプルの挙動を `media/05_gpu_parallel/` に GIF 出力 |

---

## 参考文献

- MuJoCo Documentation, "MuJoCo XLA (MJX)", https://mujoco.readthedocs.io/en/stable/mjx.html
- MuJoCo Documentation, "MuJoCo Warp", https://mujoco.readthedocs.io/en/stable/mjwarp/index.html
- MuJoCo Documentation, "Python Bindings" (`mujoco.batch`), https://mujoco.readthedocs.io/en/stable/python.html#batch
- MuJoCo Changelog (4.0.0 / 4.1.0), https://mujoco.readthedocs.io/en/stable/changelog.html
- Google DeepMind, *MuJoCo Playground* (GitHub Repository), https://github.com/google-deepmind/mujoco_playground
- NVIDIA, *Warp: A Python Framework for High Performance GPU Simulation and Graphics*, https://nvidia.github.io/warp/
- J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, C. Leary, D. Maclaurin, G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne, and Q. Zhang, *JAX: composable transformations of Python+NumPy programs*, 2018, http://github.com/jax-ml/jax
- K. Zakka et al., *MuJoCo Playground: An Open-Source Framework for GPU-Accelerated Robot Learning and Sim-to-Real Transfer*, 2025, https://playground.mujoco.org/
