# mujoco-learning

MuJoCo とその周辺ツールの使い方を、解説とサンプルコードで段階的に理解するためのレポジトリである。主な関心は **並列シミュレーション** と **強化学習** である。

## 前提とするバージョン

| パッケージ | バージョン | 備考 |
| --- | --- | --- |
| `mujoco` | 4.1.0（2026-12-01） | 4.0.0 で pip パッケージが `mujoco-core` / `mujoco-studio` / `mujoco` に分割された |
| `mujoco.batch` | 3.17.0 以降 | CPU 上の並列シミュレーション API。kevinzakka 氏の mjbatch の設計を本体に取り込んだもの |
| `mujoco-mjx` | 4.1.0 | JAX 実装（`impl='jax'`）と MuJoCo Warp 実装（`impl='warp'`）を持つ |

## 章構成

| 章 | 内容 | 実行環境 |
| --- | --- | --- |
| [00_setup](00_setup/) | 環境構築 | CPU |
| [01_basics](01_basics/) | `mjModel` と `mjData`、積分器、オフスクリーン描画 | CPU |
| [02_dynamics](02_dynamics/) | 運動方程式、逆動力学、ヤコビアン | CPU |
| [03_contact](03_contact/) | 接触のモデル（軟拘束・摩擦・ソルバ・把持）とパラメータ設定 | CPU |
| [04_control](04_control/) | PD 制御と重力補償、アクチュエータ、制御周期、計算トルク法とモデル誤差、配列で書く制御則 | CPU |
| [05_cpu_parallel](05_cpu_parallel/) | `mujoco.batch` による CPU 並列化 | CPU |
| [06_gpu_parallel](06_gpu_parallel/) | MJX（JAX / Warp）と MuJoCo Warp | NVIDIA GPU |
| [07_rl](07_rl/) | 強化学習（CPU の batch 環境と PPO、GPU の Playground と Brax PPO、Go1・G1） | CPU / GPU |
| [08_ecosystem](08_ecosystem/) | Menagerie、`MjSpec`、`minimize`、`sysid`、USD、Studio | CPU |

[models/](models/) には全章で共通に使う MJCF モデルを置く。

目的と今後の候補、執筆中に分かった MuJoCo の注意点は [docs/roadmap.md](docs/roadmap.md) にまとめている。

## ギャラリー

各章の代表的なシミュレーション結果を以下に示す（`bash scripts/make_gifs.sh` で `media/` 以下に生成）。

| 章 | 内容 | プレビュー |
| --- | --- | --- |
| [01_basics](01_basics/) | 積分器の比較（Euler vs RK4）と台車・振り子の自由振動 | ![積分器の比較](media/01_basics/integrators_pendulum.gif) ![自由振動](media/01_basics/cartpole_free.gif) |
| [02_dynamics](02_dynamics/) | 単振り子の解析解比較とサイト速度ヤコビアン | ![解析解との比較](media/02_dynamics/pendulum_analytic.gif) ![ヤコビアン速度](media/02_dynamics/jacobian_velocity.gif) |
| [03_contact](03_contact/) | 減衰比による反発比較と並列グリッパ把持の滑落境界 | ![反発比較](media/03_contact/bounce_dampratio.gif) ![把持比較](media/03_contact/grasp_slip.gif) |
| [04_control](04_control/) | PD + 重力補償・制御周期・計算トルク法 | ![PD + 重力補償](media/04_control/pd_gravity.gif) ![制御周期](media/04_control/control_rate.gif) ![計算トルク法](media/04_control/computed_torque.gif) |
| [05_cpu_parallel](05_cpu_parallel/) | `mujoco.batch` のドメインランダム化と予測サンプリング | ![ドメインランダム化](media/05_cpu_parallel/domain_randomization.gif) ![予測サンプリング](media/05_cpu_parallel/predictive_sampling.gif) |
| [06_gpu_parallel](06_gpu_parallel/) | MJX-Warp の接触並列ロールアウトと MJX-JAX 自動微分 | ![MJX-Warp 並列](media/06_gpu_parallel/mjx_box_pile.gif) ![自動微分最適化](media/06_gpu_parallel/autodiff_pendulum.gif) |
| [07_rl](07_rl/) | PPO による振り上げ学習と Go1・G1 歩行学習 | ![CPU PPO 振り上げ](media/07_rl/cpu_policy_swingup.gif) ![Go1 歩行](media/07_rl/07_go1.gif) ![G1 歩行](media/07_rl/07_g1.gif) |
| [08_ecosystem](08_ecosystem/) | `mujoco.minimize` による Panda IK と `mujoco.sysid` による同定比較 | ![Panda IK](media/08_ecosystem/panda_ik_minimize.gif) ![sysid 比較](media/08_ecosystem/sysid_arm3_comparison.gif) |

## 並列化の全体像

MuJoCo で多数のシミュレーションを同時に動かす手段は、現在大きく 2 系統ある。

1. **CPU 並列**：`mujoco.batch`（C API は `mujoco/mjbatch.h`）。1 つのモデルから `nsim` 個のシミュレーションを作り、専用のスレッドプールで進める。結果はスレッド数によらず単純なループとビット単位で一致する。既存の `mujoco.rollout` も同系統である。
2. **GPU 並列**：MJX と MuJoCo Warp。MJX は JAX のインタフェースを持ち、内部実装として JAX（`impl='jax'`）か MuJoCo Warp（`impl='warp'`）を選べる。公式ドキュメントは、GPU では MuJoCo Warp を基本とし、微分が必要な場合や小さなシーンを大量に並べる場合に MJX-JAX を用いる方針を示している。

前者は数十から数千程度の並列数で、モデルの全機能をそのまま使えるのが利点である。後者は数千から数万の並列数で真価を発揮する。

## 使い方

```bash
pip install -e .              # dependencies only; extras: .[rl], .[gpu], .[ecosystem] (see 00_setup)
python 01_basics/01_model_and_data.py
bash scripts/run_cpu_samples.sh   # run every CPU sample as a smoke test
bash scripts/run_gpu_samples.sh   # run every GPU sample (06_gpu_parallel)
bash scripts/make_gifs.sh         # regenerate simulation GIFs in media/
```

出力画像は `outputs/` に保存され（git 管理外）、README に埋め込む GIF と図は `media/` に保存される（git 管理対象）。

## AI エージェントに質問しながら学ぶ

本レポジトリをクローンしたディレクトリで Claude Code などの AI コーディングエージェントを起動すると、解説とコードを読ませながら質問できる。エージェント向けの案内は [AGENTS.md](AGENTS.md) にまとめており、Claude Code は [CLAUDE.md](CLAUDE.md) 経由でこれを読む。回答はレポジトリ内の README とコードを根拠にし、該当箇所を `ファイル:行` で示すよう指示している。

```bash
git clone https://github.com/szmlb/mujoco-learning.git
cd mujoco-learning
claude                      # Claude Code を起動
```

Claude Code では、次のスキル（[.claude/skills/](.claude/skills/)）をスラッシュコマンドとして使える。

| コマンド | 内容 | 例 |
| --- | --- | --- |
| `/check-env` | 今の Python 環境でどの章が動くかを調べ、足りないパッケージを示す | `/check-env` |
| `/explain-sample` | サンプルの目的、実行方法、コードと数式の対応、使っている API、次に試すことを説明する | `/explain-sample 04_control/04_computed_torque.py` |
| `/experiment` | パラメータを変えた版を `outputs/experiments/` で実行し、元の結果と比べて理論で説明する | `/experiment 01_basics/02_integrators_and_energy.py の時間刻みを 10 倍にする` |
| `/quiz` | 章の内容から問題を出し、答えに解説を返す | `/quiz 02_dynamics` |

スキルを使わずに、普通に質問してもよい。例えば次のような質問である。

- 「05 章の `mujoco.batch` と `mujoco.rollout` は何が違うか」
- 「`03_control_rate.py` で制御周期を 10 ms にすると Python の PD が不安定になるのはなぜか」
- 「自分の CPU で 05 章のスループット計測を回して、README の数値と比べたい」

README の数値は作者の環境（Intel Core i7-14700F、NVIDIA GeForce RTX 5070）での実測値である。計算時間は環境によって変わるが、誤差や成功率などはおおむね再現するはずである。

## 作成について

本レポジトリの解説とサンプルコードは、作者が方針と章の構成を決め、AI コーディングエージェントと分担して作成した。

| ツール | 主なモデル | 担当 |
| --- | --- | --- |
| [Claude Code](https://claude.com/claude-code)（Anthropic） | Claude Opus 5.5 | 全体の設計と章構成、00〜02 章、04〜05 章、07 章前半の執筆と実装、他の章の作業指示の作成と検証 |
| [Antigravity](https://antigravity.google/)（Google） | Gemini 4 Hydrogen (High) | 03 章、06 章、07 章後半、08 章のサンプルと README の初稿、各章の GIF |

Antigravity に任せた章も、Claude Code がすべてのサンプルを再実行し、README の数値と照合してから取り込んだ。README に載せる数値は、実際に実行した結果だけを書いている。現時点での不自然な日本語訳、AI特有の言い回しについては今後レビューを通じて改善していく。

## 表記

数式と座標系の記法は [docs/00_notation.md](docs/00_notation.md) にまとめている。

## 参考資料

- [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/)
- [Changelog](https://mujoco.readthedocs.io/en/stable/changelog.html)
- [MuJoCo XLA (MJX)](https://mujoco.readthedocs.io/en/stable/mjx.html)
- [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
