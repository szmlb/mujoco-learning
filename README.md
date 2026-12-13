# mujoco-learning

MuJoCo とその周辺ツールの使い方を、解説とサンプルコードで段階的に理解するためのレポジトリである。主な関心は **並列シミュレーション** と **強化学習** である。

## 前提とするバージョン

| パッケージ | バージョン | 備考 |
| --- | --- | --- |
| `mujoco` | 4.1.0（2026-12-01） | 4.0.0 で pip パッケージが `mujoco-core` / `mujoco-studio` / `mujoco` に分割された |
| `mujoco.batch` | 3.17.0 以降 | CPU 上の並列シミュレーション API。kevinzakka 氏の mjbatch の設計を本体に取り込んだもの |
| `mujoco-mjx` | 4.1.0 | JAX 実装（`impl='jax'`）と MuJoCo Warp 実装（`impl='warp'`）を持つ |

## 章構成

| 章 | 内容 | 実行環境 | 状態 |
| --- | --- | --- | --- |
| [00_setup](00_setup/) | 環境構築 | CPU | 作成済み |
| [01_basics](01_basics/) | `mjModel` と `mjData`、積分器、オフスクリーン描画 | CPU | 作成済み |
| [02_dynamics](02_dynamics/) | 運動方程式、逆動力学、ヤコビアン | CPU | 作成済み |
| [03_control](03_control/) | PD 制御、計算トルク法、操作空間制御、アクチュエータ | CPU | 作成済み |
| [04_cpu_parallel](04_cpu_parallel/) | `mujoco.batch` による CPU 並列化 | CPU | 作成済み |
| [05_gpu_parallel](05_gpu_parallel/) | MJX（JAX / Warp）と MuJoCo Warp | NVIDIA GPU | 作成済み |
| [06_rl](06_rl/) | 強化学習（CPU の batch 環境と PPO、GPU の Playground と Brax PPO、Go1） | CPU / GPU | 作成済み |
| [07_ecosystem](07_ecosystem/) | Menagerie、`MjSpec`、`minimize`、`sysid`、USD、Studio | CPU | 作成済み |

[models/](models/) には全章で共通に使う MJCF モデルを置く。

今後の進め方と進捗は [ROADMAP.md](ROADMAP.md) にまとめている。

## ギャラリー

各章の代表的なシミュレーション結果を以下に示す（`bash scripts/make_gifs.sh` で `media/` 以下に生成）。

| 章 | 内容 | プレビュー |
| --- | --- | --- |
| [01_basics](01_basics/) | 積分器の比較（Euler vs RK4）と台車・振り子の自由振動 | ![積分器の比較](media/01_basics/integrators_pendulum.gif) ![自由振動](media/01_basics/cartpole_free.gif) |
| [02_dynamics](02_dynamics/) | 単振り子の解析解比較とサイト速度ヤコビアン | ![解析解との比較](media/02_dynamics/pendulum_analytic.gif) ![ヤコビアン速度](media/02_dynamics/jacobian_velocity.gif) |
| [03_control](03_control/) | 計算トルク法と操作空間制御（円軌道・零空間制御） | ![計算トルク法](media/03_control/computed_torque.gif) ![操作空間制御](media/03_control/osc_circle.gif) |
| [04_cpu_parallel](04_cpu_parallel/) | `mujoco.batch` のドメインランダム化と予測サンプリング | ![ドメインランダム化](media/04_cpu_parallel/domain_randomization.gif) ![予測サンプリング](media/04_cpu_parallel/predictive_sampling.gif) |
| [05_gpu_parallel](05_gpu_parallel/) | MJX-Warp の接触並列ロールアウトと MJX-JAX 自動微分 | ![MJX-Warp 並列](media/05_gpu_parallel/mjx_box_pile.gif) ![自動微分最適化](media/05_gpu_parallel/autodiff_pendulum.gif) |
| [06_rl](06_rl/) | PPO による振り上げ学習と Go1 歩行学習 | ![CPU PPO 振り上げ](media/06_rl/cpu_policy_swingup.gif) ![Go1 歩行](media/06_rl/06_go1.gif) |
| [07_ecosystem](07_ecosystem/) | `mujoco.minimize` による Panda IK と `mujoco.sysid` による同定比較 | ![Panda IK](media/07_ecosystem/panda_ik_minimize.gif) ![sysid 比較](media/07_ecosystem/sysid_arm3_comparison.gif) |

## 並列化の全体像

MuJoCo で多数のシミュレーションを同時に動かす手段は、現在大きく 2 系統ある。

1. **CPU 並列**：`mujoco.batch`（C API は `mujoco/mjbatch.h`）。1 つのモデルから `nsim` 個のシミュレーションを作り、専用のスレッドプールで進める。結果はスレッド数によらず単純なループとビット単位で一致する。既存の `mujoco.rollout` も同系統である。
2. **GPU 並列**：MJX と MuJoCo Warp。MJX は JAX のインタフェースを持ち、内部実装として JAX（`impl='jax'`）か MuJoCo Warp（`impl='warp'`）を選べる。公式ドキュメントは、GPU では MuJoCo Warp を基本とし、微分が必要な場合や小さなシーンを大量に並べる場合に MJX-JAX を用いる方針を示している。

前者は数十から数千程度の並列数で、モデルの全機能をそのまま使えるのが利点である。後者は数千から数万の並列数で真価を発揮する。

## 使い方

```bash
conda activate ai             # see 00_setup
python 01_basics/01_model_and_data.py
bash scripts/run_cpu_samples.sh   # run every CPU sample as a smoke test
bash scripts/run_gpu_samples.sh   # run every GPU sample (05_gpu_parallel)
bash scripts/make_gifs.sh         # regenerate simulation GIFs in media/
```

出力画像は `outputs/` に保存され（git 管理外）、README に埋め込む GIF と図は `media/` に保存される（git 管理対象）。

## 表記

- 座標系 $B$ の $A$ 基準での量を ${}^A X_B$ と書く。例えば世界座標系 $W$ から見た手先 $E$ の位置は ${}^W p_E$ である。
- $A$ 基準で点 $B$ から点 $C$ へ向かうベクトルは ${}^A p_{B \rightarrow C}$ と書く。
- 一般化座標を $q$（`qpos`）、一般化速度を $\dot{q}$（`qvel`）と書く。ただし自由関節や球関節を含む場合 `qpos` と `qvel` の次元は一致しない（四元数のため）。

## 参考資料

- [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/)
- [Changelog](https://mujoco.readthedocs.io/en/stable/changelog.html)
- [MuJoCo XLA (MJX)](https://mujoco.readthedocs.io/en/stable/mjx.html)
- [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
