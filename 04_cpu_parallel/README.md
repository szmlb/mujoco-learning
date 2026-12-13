# 04_cpu_parallel：mujoco.batch による CPU 並列シミュレーション

## 1. 背景：mjbatch から mujoco.batch へ

mjbatch は kevinzakka 氏が公開した、1 つのモデルから多数のシミュレーションを作り CPU のスレッドプールで進めるライブラリである。その設計が MuJoCo 3.17.0（2026-10-22）で本体に取り込まれ、C API `mujoco/mjbatch.h` と Python モジュール `mujoco.batch` になった。

公式の changelog と Python ドキュメントによる要点は次のとおりである。

- 各シミュレーションは **積分状態**（integration state）の 1 行として保持される。呼び出しのたびに、その行を `mjData` に読み込んで計算し、行に書き戻す。
- そのため既定では `mjData` はスレッド数ぶんしか作られず、メモリはシミュレーション数ではなくスレッド数に比例する。
- 結果は、シミュレーションごとに `mjData` を持って単純にループした場合と **ビット単位で一致** し、スレッド数に依存しない。
- 計算中は GIL を解放する。

## 2. 基本 API

```python
from mujoco import batch

b = batch.Batch(model, nsim=1024, nthread=8)   # nthread=0: all CPUs
qpos, ctrl = b.bind("qpos"), b.bind("ctrl")    # live (nsim, ...) arrays
b.reset(keyframe=0)
for _ in range(1000):
    ctrl[:] = policy(qpos)
    b.step()
```

| メソッド | 役割 |
| --- | --- |
| `bind(name)` | `mjData` フィールドの `(nsim, ...)` 配列。状態と入力（`qpos`, `qvel`, `ctrl`, `mocap_pos` など）は書き込み可能なビュー、その他の派生量は読み取り専用のコピー |
| `step(ids, nstep, stage)` | `mj_step` を `nstep` 回。`ids` で対象を絞れる |
| `forward(ids, stage)` | `mj_forward` 相当 |
| `reset(ids, keyframe, stage)` | 既定値またはキーフレームへ戻す |
| `rollout(nstep, control, record, ids)` | 制御系列を与えて進め、毎ステップの値を `(n, nstep, ...)` で記録する |
| `expand(name)` | モデルのフィールドをシミュレーションごとの値にする（`opt.<name>` で `MjOption`） |
| `set_const(ids)` | シミュレーションごとに `mj_setConst` を実行する |
| `set_models(models)` | シミュレーションごとに別の `MjModel` を使う（同じサイズ構成であること） |
| `get_data(i)`, `get_model(i)` | 1 つのシミュレーションを通常の `MjData` / `MjModel` として取り出す |
| `joint(name)` など | 名前付きアクセス。`b.joint("hinge").qpos` は `(nsim, 1)` |
| `jac`, `ray` | シミュレーションごとの `mj_jac`, `mj_ray` |

### 派生量が 1 ステップ遅れる点

`mj_step` と同様、`step` の後の派生量（センサ値など）は **最後の積分前の状態** に対応する。強化学習の観測として積分後の状態に合ったセンサ値が欲しい場合は、`step(nstep, stage=mujoco.mjtStage.mjSTAGE_VEL)` を使う。永続バッチ（`persistent=True`）ではこの追加計算のコストはかからない。`01_batch_basics.py` でこの違いを確認できる。

### 永続バッチ

`Batch(model, nsim, persistent=True)` はシミュレーションごとに `mjData` を保持する。メモリは増えるが、次の場合には必須である。

- スリープ（`sleep`）や IPC を有効にしたモデル
- `plugin_state` の外に状態を持つエンジンプラグイン

非永続のバッチでは、1 つの `mjData` を複数のシミュレーションが使い回す。そのため、その呼び出しで計算されないフィールド（`step` 後の `qfrc_inverse` など）には別のシミュレーションの値が残っていることがある。

## 3. 決定性の確認

`02_determinism.py` は、16 個のシミュレーションに乱数の初期状態と制御系列を与えて 500 ステップ進め、単純ループと `nthread = 1, 2, 4` の結果を比較する。いずれも `np.array_equal` が真、つまりビット単位で一致する。並列化しても再現性が失われないことは、強化学習の実験管理やデバッグで重要である。

## 4. スループット

`03_throughput.py` は 4 コアの CPU で次の結果を得た（作業環境での一例であり、機種により大きく変わる）。

接触の多い箱の山（`box_pile.xml`、$n_v = 192$、64 シミュレーション、200 ステップ）：

| 方式 | steps/s | 単純ループ比 |
| --- | ---: | ---: |
| 単純ループ（`mj_step(..., nstep)`） | 5,616 | 1.00 |
| `mujoco.rollout` nthread=4 | 21,894 | 3.90 |
| `mujoco.batch` nthread=4 | 23,176 | 4.13 |
| Python で 1 ステップずつ（強化学習の形） | 3,886 | 1.00 |
| `batch.step()` を 1 ステップずつ nthread=4 | 19,858 | 5.11 |

台車と振り子（`cartpole.xml`、256 シミュレーション、1000 ステップ）を 1 ステップずつ進める場合は、単純ループの 382,251 steps/s に対し `batch.step()`（nthread=4）が 1,784,418 steps/s であった。

スレッド数にほぼ比例して速くなる。さらに、強化学習のように Python から毎ステップ全シミュレーションを触る使い方では、Python のループのオーバーヘッドも 1 回の呼び出しにまとまるため、効果が大きい。

## 5. ドメインランダム化

`04_domain_randomization.py` は `expand` で、棒の質量（$\pm 50\%$）、台車の減衰、重力（$\pm 5\%$）を 64 個のシミュレーションそれぞれで変え、同じ開ループ制御を与える。`body_mass` は `mj_setConst` の入力なので、変更後に `set_const()` を呼ぶ。すると `body_subtreemass` などの導出量もシミュレーションごとの値になる。結果の軌道のばらつき（`outputs/04_domain_randomization.png`）は、モデル誤差に対する開ループ制御の弱さを示す。

![ドメインランダム化した 6 世界の挙動](../media/04_cpu_parallel/domain_randomization.gif)

棒の質量と台車減衰を変えた 6 通りの世界（全 64 世界から抽出）に同じ開ループ入力を与えたとき、軌道が大きく分かれる様子である（`04_cpu_parallel/make_gifs.py` で生成）。

## 6. 予測サンプリングによる振り上げ制御

`05_predictive_sampling.py` は、`mujoco.batch` をサンプリング型モデル予測制御のプランナとして使う例である（Howell et al., 2022, *Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo*）。

各計画ステップで次を行う。

1. 名目の制御ノット列 $\bar{u}$ のまわりに $N = 128$ 本の摂動系列 $u^{(i)} = \bar{u} + \sigma \epsilon^{(i)}$ をサンプルする。$\epsilon^{(i)} \sim \mathcal{N}(0, I)$ であり、$u^{(0)} = \bar{u}$ とする。
2. 現在の状態を全シミュレーションにコピーし、`rollout` で $H = 80$ ステップ先まで予測する。
3. コスト

$$
J^{(i)} = \sum_{k=0}^{H-1} \Big[ 5\,(1 - \cos\theta_k) + x_k^2 + 0.05\,(\dot{x}_k^2 + 0.1\,\dot{\theta}_k^2) + 0.01\,u_k^2 \Big]
$$

が最小の系列を新しい名目とし、その先頭の入力を実システムに加える。

$\theta = 0$ が倒立状態である。下向きから 2 秒程度で振り上げて倒立を維持し、計画は 4 コアで約 $2.2 \times 10^6$ steps/s で回る（`outputs/04_predictive_sampling.png`）。強化学習の前に、「並列シミュレーションで方策を評価して改善する」という構造を最小の形で体験できる。

![予測サンプリングによる台車と振り子の振り上げ](../media/04_cpu_parallel/predictive_sampling.gif)

128 本の予測ロールアウトから毎ステップ最良の入力列を選び、振り子を倒立させて維持する閉ループ制御である（`04_cpu_parallel/make_gifs.py` で生成）。

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_batch_basics.py` | `bind`, `reset`, `step`, `forward`, 部分リセット、`get_data` |
| `02_determinism.py` | 単純ループとのビット一致の確認 |
| `03_throughput.py` | 単純ループ、`mujoco.rollout`、`mujoco.batch` の速度比較 |
| `04_domain_randomization.py` | `expand` と `set_const` によるパラメータのランダム化 |
| `05_predictive_sampling.py` | 予測サンプリングによる台車と振り子の振り上げ |
| `make_gifs.py` | 本章のサンプルの挙動を `media/04_cpu_parallel/` に GIF 出力 |

## 参考

- [MuJoCo Python: batch](https://mujoco.readthedocs.io/en/stable/python.html#batch)
- [Changelog 3.17.0](https://mujoco.readthedocs.io/en/stable/changelog.html)
- [mjbatch](https://github.com/kevinzakka/mjbatch)
