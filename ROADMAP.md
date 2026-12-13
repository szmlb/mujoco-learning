# ROADMAP

本レポジトリの進め方と引き継ぎのためのメモである。ローカル環境の Claude Code で作業を続ける際は、まずこのファイルと [CLAUDE.md](CLAUDE.md)（執筆ルール）を読む。

## 1. 目的

MuJoCo とその周辺ツールを、解説とサンプルコードで深く理解する。特に次の 2 点に重点を置く。

- 並列シミュレーション：CPU の `mujoco.batch`（旧 mjbatch）と、GPU の MJX / MuJoCo Warp
- 並列シミュレーションに基づく強化学習

## 2. 執筆ルール（要約）

詳細は [CLAUDE.md](CLAUDE.md) に従う。

- 各章の README.md は日本語の「である調」で書く。会話は「ですます調」とする。
- コード中のコメントと docstring は英語で書く。
- アイコンや絵文字は使わない。
- 数式は LaTeX で書く。座標系は ${}^A X_B$（左上が基準座標系、右下が対象の座標系）、点の間のベクトルは ${}^A p_{B \rightarrow C}$ と書く。
- サンプルはレポジトリのルートから、conda の `ai` 環境で `python <chapter>/<file>.py`（または `conda run -n ai python ...`）として実行する。図は `outputs/`（git 管理外）に保存する。
- 解説に載せる数値（速度、成功率など）は、実際に実行した結果だけを書く。実行環境（CPU コア数、GPU の型番）も併記する。
- MuJoCo の API やバージョンに関する記述は、公式の changelog とドキュメントで確認してから書く。

## 3. 進捗（2026-12-13 時点）

| 章 | 状態 | 備考 |
| --- | --- | --- |
| 00_setup | 完了 | conda の `ai` 環境（2026-12-13 に uv から移行）、パッケージ構成（4.0 で分割）、描画、GPU の準備 |
| 01_basics | 完了 | `mjModel` / `mjData`、積分器とエネルギー、オフスクリーン描画 |
| 02_dynamics | 完了 | 運動方程式の照合、`mj_inverse`、`mj_jacSite` と有限差分 |
| 03_control | 完了 | PD と重力補償、計算トルク法（`mj_fullM` / `mj_inverse`）、操作空間制御（3 リンクアーム `arm3.xml`）、アクチュエータと陰的積分、`gravcomp`。2026-12-13 にローカルで実行を確認 |
| 04_cpu_parallel | 完了 | `mujoco.batch` の基本、決定性、スループット、ドメインランダム化、予測サンプリング |
| 05_gpu_parallel | 完了 | MJX（JAX / Warp）と MuJoCo Warp 直接 API、`mujoco.batch` との速度比較・損益分岐点、MJX-JAX 自動微分。2026-12-13 に RTX 5070 で全サンプルの実行を確認 |
| 06_rl（前半、CPU） | 完了 | batch 環境、PyTorch の PPO、評価、頑健性 |
| 06_rl（後半、GPU） | 完了 | Playground の振り上げ環境（CPU 版と照合）、Brax PPO と並列数の掃引、CPU 環境への方策の転移、計算時間の内訳、Go1JoystickFlatTerrain（$2 \times 10^8$ ステップ）、sim-to-real の論点。2026-12-13 に RTX 5070 で実行を確認 |
| 07_ecosystem | 完了 | Menagerie（`mujoco_menagerie`）、`MjSpec`（ゼロ構築、アームとグリッパの結合、`recompile`）、`mujoco.minimize` による 6D IK と DLS の比較、`mujoco.sysid` による arm3 の 5 パラメータ同定、USD エクスポート、MuJoCo Studio の Web Viewer とプラグイン。2026-12-13 にローカルで実行を確認 |

CPU の章は、クラウド環境（4 コア、GPU なし、MuJoCo 4.1.0、Python 3.12）で全サンプルの実行を確認済みである。

2026-12-13 に、ローカルのワークステーション（Intel Core i7-14700F、20 コア 28 スレッド、RTX 5070、conda の `ai` 環境：MuJoCo 4.1.0、Python 3.12、torch 2.10.0+cu128、gymnasium 1.2.3）でも CPU の全サンプル（`scripts/run_cpu_samples.sh`）と 06 章前半（`01_check_envs.py`、`02_train_ppo.py`、`03_evaluate.py`）の実行を確認した。PPO の学習（$3 \times 10^6$ ステップ）は 43 s（うちシミュレーション 3.9 s、ニューラルネット 34.0 s）、評価の成功率は 100 % であった。

## 4. 残りの章の進め方と順番

次の順に進める。GPU の章（5、6 番目）は **ローカルの NVIDIA GPU で実行** して結果を確認する。

### 4.1 03_control（CPU）

02 章の運動方程式を使う制御則を、`pendulum.xml` と `cartpole.xml`、必要ならより自由度の多いモデルで実装する。

1. 関節空間の PD 制御と重力補償（`qfrc_bias` の利用）
2. 計算トルク法 $\tau = M(q)(\ddot{q}_d + K_d \dot{e} + K_p e) + c(q, \dot{q})$。`mj_fullM` と `mj_inverse` の 2 通りで実装して比較する
3. 操作空間制御。${}^W J_E$ と $\Lambda = (J M^{-1} J^\top)^{-1}$ を使う。2 リンク以上のアームのモデルを `models/` に追加する
4. MuJoCo のアクチュエータ（`motor`, `position`, `velocity`, `general`）と、制御則を MJCF 側と Python 側のどちらに置くかの整理

### 4.2 07_ecosystem の一部（CPU）

03 章で実在ロボットのモデルを使いたくなった時点で、MuJoCo Menagerie と `MjSpec`（Python からのモデル編集）を先に扱ってよい。MuJoCo Studio、`mujoco.sysid`、`mujoco.minimize`、USD エクスポートは後回しでよい。

### 4.3 05_gpu_parallel（GPU）

1. `ai` 環境に `mujoco-mjx[warp]` と `playground` を入れる。先に `pip install --dry-run` で、jax の CUDA 版が持ち込む nvidia-* のライブラリが torch（cu128）と衝突しないかを確かめる。CUDA ドライバと GPU の型番を README に記録する
2. MJX-JAX（`impl='jax'`）と MJX-Warp（`impl='warp'`）で同じモデルを `jax.vmap` / `jax.jit` により並列化する。Warp では `make_data` に `naconmax` と `njmax` が必要である
3. MuJoCo Warp を直接使う方法との違いを整理する
4. 04 章の `03_throughput.py` と同じモデル（`cartpole.xml`, `box_pile.xml`）で、並列数を変えて CPU（`mujoco.batch`）との速度を比較し、損益分岐点を示す
5. MJX-JAX でのみ可能な自動微分の例（例えば、軌道の終端誤差の勾配を用いた最適化）

### 4.4 06_rl 後半（GPU）

1. 06 章前半と同じ振り上げ課題を MuJoCo Playground の環境として定義する
2. Playground の PPO（Brax）で、数千環境を GPU で並列に学習させる。CPU 版（約 70 s、$3 \times 10^6$ ステップ）と、学習時間と到達性能を比較する
3. 06 章前半で確認したボトルネック（CPU ではニューラルネットが計算時間の大半を占める）が、GPU での一体化によりどう変わるかを考察する
4. Menagerie のロボット（例えば四脚ロボット）で Playground の既存タスクを動かす
5. sim-to-real に向けた論点（ドメインランダム化、観測ノイズ、遅延、`mujoco.sysid` による同定）を整理する

### 4.5 07_ecosystem の残り

MuJoCo Studio、`mujoco.sysid`、`mujoco.minimize`、USD エクスポートを扱う。

## 5. ここまでに分かった注意点

- `mujoco.batch` は MuJoCo 3.17.0（2026-10-22）で追加された。C API は `mujoco/mjbatch.h` である。
- `Batch.step` の後の派生量（センサ値など）は、最後の積分前の状態に対応する。積分後の状態に合わせるには `step(..., stage=mjSTAGE_VEL)` か `forward(stage=...)` を使う。`step(nstep=0)` はエラーになる。
- `Batch.expanded` はメソッドである（`expanded(name)`）。`body_mass` などを `expand` で変えた後は `set_const()` を呼ぶ。
- `mj_fullM` の引数は 3.10.0 から `(m, d, dst)` であり、`mjData.qM` は 3.11.0 で削除された（`mjData.M` を使う）。
- 4.0.0 で pip パッケージが `mujoco-core` / `mujoco-studio` / `mujoco` に分割された。3.x から `pip install` で上書きすると `mujoco-core` のファイルが消えることがある（修復手順は 00_setup）。
- 4.x で `mjNEQDATA` が 11 から 12 になった。`MjSpec.add_equality(data=...)` の長さは `mujoco.mjNEQDATA` で決める。
- 制御則で `qfrc_bias` や `M` を使うときは、`mj_step1` → `ctrl` の設定 → `mj_step2` とする。`mj_step` の後のこれらの値は積分前の状態のものである。この分割は RK4 では使えない。
- `mj_solveM(m, d, x, y)` は `y` の各行を右辺として解き、`x`, `y` は C 連続でなければならない（転置ビューを渡すと TypeError）。
- Python で計算した PD の `ctrl` は陰的積分の対象にならない。高い速度ゲインは `position` / `velocity` アクチュエータとして MJCF に書き、`implicitfast` を使う。
- 画面のない Linux では `MUJOCO_GL=osmesa`（要 `libosmesa6`）または `egl` を使う。
- PyTorch の小さなネットワークを CPU で使う場合は `torch.set_num_threads(1)` とし、CPU は `mujoco.batch` のスレッドに回す。
- MJX-Warp（`impl='warp'`）の `mjx.make_data` / `mjx.put_data` は、第 1 引数に `mjx.Model` ではなくホスト側の `mujoco.MjModel` を受け取り、`naconmax`（全ワールド合計の最大接触数）と `njmax`（1 ワールドあたりの最大制約行数）の指定が必要である。
- JAX（XLA の BFC アロケータ）と Warp は、OOM の後も同じプロセス内で GPU メモリを確保したままになる。並列数を増やす掃引で OOM を起こしうる計測は、（モデル, impl）ごとに子プロセスで実行する（`05_gpu_parallel/03_throughput_gpu.py` の `--worker`）。
- JAX と Warp を同一プロセスで併用する際は、`jax` のインポート前に `XLA_PYTHON_CLIENT_PREALLOCATE=false` を設定しないと、XLA が VRAM の大半を事前確保して Warp 側が OOM になりやすい。
- MJX-JAX のリバースモード自動微分（`jax.grad`）は、`solver.solve` 内の `jax.lax.while_loop` を微分できないため、関節可動域や接触を含むモデル（`m.opt.iterations > 1`）では `ValueError` になる。MJX-Warp も JAX FFI 境界に JVP/VJP が未定義のため `jax.grad` 不可である。

- brax 0.14.2 の PPO は、jax 0.12.1 で削除された `jax.device_put_replicated` を呼ぶ。site-packages は変えず、学習スクリプトの中で `playground_cartpole.ensure_brax_jax_compat()`（`Mesh` + `NamedSharding` による代替）を当てている。brax を更新したら、この代替が不要になっていないか確かめる。
- Playground の `go1_mjx.xml` は `iterations="1"` なので、MJX-Warp が毎ステップ未収束の警告を出す（ログが 90 MB を超えた）。`opt._impl.warn_overflow = 0` で止める（`06_rl/09_go1_playground.py`）。
- GPU 上の学習は同じシードでも実行ごとにわずかに変わる。06 章の cartpole（1,024 環境、$3 \times 10^6$ ステップ）では、学習時間と成功率は再現したが、最終リターンは 190.1 と 165.9 になった。
- `mujoco.sysid` は 4.1.0 に同梱されているが、追加の依存（`mujoco[sysid]`）がない `ai` では `import mujoco.sysid` の名前空間が空になる。07 章で使う前に、依存を dry-run で確かめる。
- Playground は初回の `registry.load` で mujoco_menagerie を site-packages の下に clone する（ネットワークが必要）。
- `mujoco.sysid` と `mujoco.usd` の依存は、2026-12-13 に `ai` へ `pip install "mujoco[sysid,usd]==4.1.0"` で入れた（追加のみ）。`mujoco.usd` は名前空間パッケージなので、`from mujoco.usd import exporter` のようにサブモジュールを import する。
- `mujoco_menagerie` パッケージ（2026.11.2）はモデルを `~/.cache/mujoco_menagerie` にダウンロードする。初回はネットワークが必要なので、07 章の `01`〜`03` は `run_cpu_samples.sh` に入れていない。
- `MjSpec` の `joint.damping` は 3 要素の配列である（`j.damping[0] = ...`）。
- `mju_subQuat(qa, qb)` の結果は `qb` の座標系で表される。世界座標系のヤコビアン（`mj_jacSite`）と組み合わせる姿勢誤差には、$q_{\mathrm{cur}} q_{\mathrm{tgt}}^{-1}$ を `mju_quat2Vel` で変換したものを使う。
- `mujoco.sysid.optimize` の `verbose` は、外側の表のログだけを切り替える。内側の最小二乗の反復ログは止められない。
- `mujoco-studio --gfx web` には認証がない。共有ネットワークでは `--private` で localhost にだけ公開し、SSH のポート転送で開く。

## 6. 作業手順

1. 新しい章に取りかかる前に、公式の changelog とドキュメントで、使う API の現状を確認する。
2. サンプルを書いて実行し、数値と図を確認してから README を書く。
3. CPU の章を変更したら `bash scripts/run_cpu_samples.sh` で全体を確認する。
4. 章が完了したら、本ファイルの「3. 進捗」と、トップの README.md の章構成表を更新する。

## 7. 参考資料

- [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/)、[Changelog](https://mujoco.readthedocs.io/en/stable/changelog.html)
- [MuJoCo Python: batch](https://mujoco.readthedocs.io/en/stable/python.html#batch)
- [MuJoCo XLA (MJX)](https://mujoco.readthedocs.io/en/stable/mjx.html)、[MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)、[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- [mjbatch](https://github.com/kevinzakka/mjbatch)
