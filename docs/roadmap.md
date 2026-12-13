# ロードマップ

本リポジトリの目的、今後の候補、執筆中に分かった MuJoCo の注意点をまとめる。章の一覧はトップの [README.md](../README.md) を参照のこと。

## 目的

MuJoCo とその周辺ツールを、解説とサンプルコードで深く理解する。特に次の 2 点に重点を置く。

- 並列シミュレーション：CPU の `mujoco.batch`（旧 mjbatch）と、GPU の MJX / MuJoCo Warp
- 並列シミュレーションに基づく強化学習

00〜08 章は作成済みである。

## 今後の候補

- MuJoCo の新しいリリースへの追従。changelog で API の変更を確認し、サンプルと README の数値を更新する

## MuJoCo の注意点

サンプルを書く過程で分かった、API とバージョンに関する注意点である。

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
- JAX（XLA の BFC アロケータ）と Warp は、OOM の後も同じプロセス内で GPU メモリを確保したままになる。並列数を増やす掃引で OOM を起こしうる計測は、（モデル, impl）ごとに子プロセスで実行する（`06_gpu_parallel/03_throughput_gpu.py` の `--worker`）。
- JAX と Warp を同一プロセスで併用する際は、`jax` のインポート前に `XLA_PYTHON_CLIENT_PREALLOCATE=false` を設定しないと、XLA が VRAM の大半を事前確保して Warp 側が OOM になりやすい。
- MJX-JAX のリバースモード自動微分（`jax.grad`）は、`solver.solve` 内の `jax.lax.while_loop` を微分できないため、関節可動域や接触を含むモデル（`m.opt.iterations > 1`）では `ValueError` になる。MJX-Warp も JAX FFI 境界に JVP/VJP が未定義のため `jax.grad` 不可である。
- brax 0.14.2 の PPO は、jax 0.12.1 で削除された `jax.device_put_replicated` を呼ぶ。site-packages は変えず、学習スクリプトの中で `playground_cartpole.ensure_brax_jax_compat()`（`Mesh` + `NamedSharding` による代替）を当てている。brax を更新したら、この代替が不要になっていないか確かめる。
- Playground の `go1_mjx.xml` は `iterations="1"`、`g1_mjx`（`G1JoystickFlatTerrain`）は `iterations="3"`, `ls_iterations="5"` なので、MJX-Warp が毎ステップ未収束の警告を出す。`opt._impl.warn_overflow = 0` で止める（`07_rl/playground_locomotion.py`）。また `G1JoystickFlatTerrain._get_obs(data, info, contact)` は `Go1`（2 引数）と異なり 3 引数をとる。
- `mjData.xfrc_applied` のモーメントはボディ原点 `xpos` ではなく **ボディ重心 `xipos` まわり** で与えられる（世界座標系）。部位位置 $p$ に働く力 $F$ を換算するときは $(p - \text{xipos}) \times F$ を使う。
- 力制御で壁を擦る例（`04_control/06_force_control.py`）では、既定の `solref` の `timeconst = 0.02` s だと `pyramidal` でも `elliptic` でも手先が壁から離れる瞬間があった（`pyramidal` の方が多い）。`elliptic` と `timeconst = 0.10` s の柔らかい壁にすると離れなかった。
- GPU 上の学習は同じシードでも実行ごとにわずかに変わる。07 章の cartpole（1,024 環境、$3 \times 10^6$ ステップ）では、学習時間と成功率は再現したが、最終リターンは 190.1 と 165.9 になった。
- `mujoco.sysid` は 4.1.0 に同梱されているが、追加の依存（`mujoco[sysid]`）がない環境では `import mujoco.sysid` の名前空間が空になる。08 章で使う前に、依存を dry-run で確かめる。
- Playground は初回の `registry.load` で mujoco_menagerie を site-packages の下に clone する（ネットワークが必要）。
- `mujoco.sysid` と `mujoco.usd` の依存は `pip install "mujoco[sysid,usd]==4.1.0"`（`ecosystem` の extras）で入る。`mujoco.usd` は名前空間パッケージなので、`from mujoco.usd import exporter` のようにサブモジュールを import する。
- `mujoco_menagerie` パッケージ（2026.11.2）はモデルを `~/.cache/mujoco_menagerie` にダウンロードする。初回はネットワークが必要なので、08 章の `01`〜`03` は `run_cpu_samples.sh` に入れていない。
- `MjSpec` の `joint.damping` は 3 要素の配列である（`j.damping[0] = ...`）。
- `mju_subQuat(qa, qb)` の結果は `qb` の座標系で表される。世界座標系のヤコビアン（`mj_jacSite`）と組み合わせる姿勢誤差には、$q_{\mathrm{cur}} q_{\mathrm{tgt}}^{-1}$ を `mju_quat2Vel` で変換したものを使う。
- `mujoco.sysid.optimize` の `verbose` は、外側の表のログだけを切り替える。内側の最小二乗の反復ログは止められない。
- `mujoco-studio --gfx web` には認証がない。共有ネットワークでは `--private` で localhost にだけ公開し、SSH のポート転送で開く。
- 3.9.0 で `margin` と `gap` の仕様が変わり、接触検出は `dist < margin + gap`、拘束力の発生は `dist < includemargin = margin` で判定される（両ジオメトリの `margin` と `gap` はそれぞれ和がとられる）。
- 4.1.0 でジオメトリ個別の `solmix`（`geom_solmix`）は廃止され、グローバルな `<option solmix="average|series">` と `<option fricmix="max|geometric|min">` に移った。`priority` が異なるペアでは高 `priority` 側が `condim`、`friction`、`solref`、`solimp` を上書きする（`margin` と `gap` は和のまま）。
- `mjData.efc_KBIP[:, 0]` には $d(r)$ を掛ける前の剛性 $k_0 = 1/(d_{\max}^2 \tau^2 \zeta^2)$ が入る一方、`efc_aref = -b v - d(r) k_0 r` である。既定の `refsafe` は `timeconst` を $2\Delta t$ にクランプする。高 `impratio` は `cone="pyramidal"` ではなく `cone="elliptic"` と組み合わせる。

## 章を追加・変更するときの手順

1. 公式の changelog とドキュメントで、使う API の現状を確認する。
2. サンプルを書いて実行し、数値と図を確認してから README を書く。README に載せる数値は実際に実行した結果だけとし、実行環境（CPU コア数、GPU の型番、パッケージのバージョン）を併記する。
3. CPU の章を変更したら `bash scripts/run_cpu_samples.sh` で全体を確認する。このスクリプトは `make_gifs.py` も実行し、`media/` の GIF を書き換える。
4. 章を追加したら、トップの README.md の章構成表とギャラリーを更新する。

記法と文体の規則は [00_notation.md](00_notation.md) に従う。

## 参考資料

- [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/)、[Changelog](https://mujoco.readthedocs.io/en/stable/changelog.html)
- [MuJoCo Python: batch](https://mujoco.readthedocs.io/en/stable/python.html#batch)
- [MuJoCo XLA (MJX)](https://mujoco.readthedocs.io/en/stable/mjx.html)、[MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)、[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- [mjbatch](https://github.com/kevinzakka/mjbatch)
