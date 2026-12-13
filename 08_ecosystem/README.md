# 08_ecosystem：MuJoCo 周辺ツール

本章では、MuJoCo 本体の物理エンジン（`mjModel` / `mjData`）を取り巻くエコシステム全体を扱う。実在ロボットモデルの取得（MuJoCo Menagerie）、Python からのモデル構築・合成（`MjSpec`）、箱制約付き非線形最小二乗（`mujoco.minimize`）、実機データからの物理パラメータ同定（`mujoco.sysid`）、OpenUSD への書き出し（`mujoco.usd`）、および新世代の GUI / Web ビューア（MuJoCo Studio）を順に確認する。

07 章の sim-to-real の節では、`mujoco.sysid` がオプショナル依存（`mujoco[sysid]`）のため導入後に扱う位置付けとした。本章ではその続きとして、`mujoco[sysid]` および `mujoco-usd` 等がすべて揃った環境で実動コードと実測結果を示す。

実行環境とバージョンは次のとおりである。

- **CPU**：Intel Core i7-14700F（20 コア 28 スレッド）
- **Python / MuJoCo**：Python 3.12、`mujoco 4.1.0`、`mujoco-studio 4.1.0`、`mujoco-studio-wasm 4.1.0`
- **周辺パッケージ**：`mujoco-menagerie 2026.11.2`、`mujoco-usd 4.1.0`、`usd-core 25.11`（`pxr.Usd` `(0, 25, 11)`）、`newton-usd-schemas 0.9.0`、`numpy 2.2.6`、`scipy 1.18.0`、`matplotlib 3.10.8`、`plotly 7.2.0`、`tabulate 0.10.0`
- **描画バックエンド**：`MUJOCO_GL=egl`（オフスクリーン画像・GIF 生成時）

---

## 1. MuJoCo Menagerie（`01_menagerie.py`）

### 1.1 位置付けとキャッシュ機構

[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) は Google DeepMind が公開している実在ロボットの高品質 MJCF モデル集である。以前はレポジトリを丸ごと `git clone` する必要があったが、PyPI パッケージ `mujoco-menagerie`（`2026.11.2`）では **遅延ダウンロードとコンテンツアドレス指定キャッシュ** により必要なロボットだけを自動取得できる。

- `mujoco_menagerie.names()` / `robots()` / `get(name)` はパッケージ同梱の `registry.json`（70 機種、11 カテゴリ）を読むだけで、**ネットワーク I/O を一切行わない**。
- `robot.path()` や `mujoco_menagerie.load(name)` を初めて呼んだ時点で、GitHub Releases からアーカイブを取得・SHA-256 検証し、`~/.cache/mujoco_menagerie/models/<name>-<oid16>/`（環境変数 `MENAGERIE_CACHE_DIR` で変更可）へ展開する。展開完了の目印として `.complete` ファイルが置かれる。手元のローカルチェックアウトを使いたい場合は環境変数 `MENAGERIE_ROOT` を設定する。

レポジトリ内に巨大なメッシュアセットを複製せず、パッケージキャッシュを参照するのが運用上の定石である。

### 1.2 代表 3 機種の読み込みと実測結果

`01_menagerie.py` では、7 自由度アーム `franka_emika_panda`（グリッパ付き）、四脚ロボット `unitree_go1`、ヒューマノイド `unitree_g1` を読み込み、それぞれの既定キーフレーム（`home` / `stand`）から 250 ステップ（0.500 s、既定の制御目標値 `ctrl` を保持）進めて静止画を `outputs/08_menagerie_*.png` に保存した。

| ロボット | カテゴリ | $n_q$ | $n_v$ | $n_u$ | ボディ数 | ジオム数 | 積分器 ($\Delta t$) | アクチュエータ構成 | キーフレーム | 0.5 s 後の $\|q - q_0\|$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| `franka_emika_panda` | `arm` | 9 | 9 | 8 | 12 | 82 | `IMPLICITFAST` (2.0 ms) | `JOINT/AFFINE` $\times 7$, `TENDON/AFFINE` $\times 1$ | `home` | $9.1553 \times 10^{-3}$ |
| `unitree_go1` | `quadruped` | 19 | 18 | 12 | 14 | 56 | `EULER` (2.0 ms) | `JOINT/AFFINE` $\times 12$ | `home` | $1.0732 \times 10^{-1}$ |
| `unitree_g1` | `humanoid` | 36 | 35 | 29 | 31 | 72 | `IMPLICITFAST` (2.0 ms) | `JOINT/AFFINE` $\times 29$ | `stand` | $5.3948 \times 10^{-3}$ |

`mj_resetDataKeyframe` は `qpos` だけでなくキーフレームに記録された `ctrl` も `mjData` へコピーする。そのため、`franka_emika_panda`（位置制御アクチュエータ）や `unitree_g1`（PD 位置サーボ）は `ctrl` を別途書かなくても姿勢をほぼ保ち（重力によるわずかなたわみのみ）、`unitree_go1` は接地反力と PD 偏差の釣り合いに向けてわずかに沈み込む。

---

## 2. `MjSpec` によるモデル構築と編集（`02_mjspec.py`）

### 2.1 なぜ `MjSpec` を使うか

従来は Python からモデルを組み立てたり複数ロボットを結合したりする際、XML 文字列を結合・書き換えして `from_xml_string` に渡す手法が採られていた。しかし、XML 文字列操作は名前衝突（ボディ・ジョイント・メッシュ・マテリアル名）、相対パス解決、デフォルトクラス継承で破綻しやすい。`mujoco.MjSpec` は MuJoCo のパーサ／コンパイラの内部表現（DOM）を直接 Python オブジェクトとして公開し、次の利点をもたらす。

1. 型付きの構築・参照（`worldbody.add_body()`, `spec.body(name)`, `spec.joint(name)`）。
2. `spec.attach(child_spec, site=..., prefix=...)` によるサブモデルの合成と自動プレフィックス付与（メッシュやテクスチャ等のアセット重複管理を含む）。
3. `spec.recompile(model, data)` による **シミュレーション状態を引き継いだままのモデル変更・再コンパイル**。
4. `spec.to_xml()` による MJCF XML へのシリアライズ。

### 2.2 (a) ゼロからの構築と `mjNEQDATA` の注意点

`build_from_scratch()` では、空の `mujoco.MjSpec()` から 2 リンク平面機構（ボディ・ヒンジ関節・カプセルジオム・`general` 位置サーボ・`motor`・`jointpos`/`framepos` センサ・`mjEQ_CONNECT` 拘束）を組み立てた。

ここで **MuJoCo 4.x の API 上の注意点** がある。[docs/roadmap.md](../docs/roadmap.md) でも触れているとおり、4.x 系で等式拘束データ長定数 `mujoco.mjNEQDATA` が **11 から 12** へ拡張された。`spec.add_equality(..., data=...)` に渡す配列長を `11` とハードコードすると 4.1.0 ではエラーになるため、必ず `np.zeros(mujoco.mjNEQDATA, dtype=np.float64)` のように定数を使って長さを決める必要がある。本サンプルでも `mjNEQDATA = 12` であることを確認した。

### 2.3 (b) Menagerie アーム＋グリッパ合成と作業環境の追加

`compose_panda_robotiq()` では、Menagerie から 2 つの独立したモデルを読み込んで結合した。

- 親モデル：`franka_emika_panda` の `panda_nohand` エントリ（手先サイト `attachment_site` を持つ 7 自由度アーム）
- 子モデル：`robotiq_2f85` の `2f85` エントリ（Robotiq 2F-85 並行グリッパ、閉ループ機構のため `neq = 3` の等式拘束を持つ）

両者をそのまま `attach` すると、`panda_nohand` の摩擦円錐設定（既定の角錐 `cone=0`）と `robotiq_2f85` の設定（楕円錐 `cone=1`）が食い違うため、`Attach conflict ... cone: parent has 0 (default), child has 1` の警告が出る。そこで結合前に `arm_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC` を揃えてから `arm_spec.attach(grip_spec, site="attachment_site", prefix="gripper_")` を呼び、さらに床・テーブル・自由関節を持つ赤立方体と青円柱を追加してコンパイルした。

### 2.4 (c) パラメータ変更と `spec.recompile(model, data)`・XML 出力

`edit_and_recompile()` では、合成モデルを `0.3000 s`（150 ステップ）進めた状態で `MjSpec` 側のパラメータを書き換え、状態引き継ぎを確認した。`MjSpec` の仕様として `spec.joint("joint1").damping` は 1 要素のスカラーではなく 3 要素配列（最大 3 自由度関節に対応）であるため、`j1.damping[0]` を書き換える点に注意が要る。

| 項目 | 変更前 | `recompile(model, data)` 後 |
| --- | ---: | ---: |
| シミュレーション時刻 `data.time` | `0.3000 s` | `0.3000 s`（状態引き継ぎ） |
| 姿勢ベクトルの差 $\max \|q_{\mathrm{new}} - q\|$ | — | `0.000e+00` |
| `link7` 質量 | `0.7355 kg` | `1.4710 kg` |
| `joint1` 粘性 `dof_damping` | `1.0000 Nms/rad` | `2.5000 Nms/rad` |

合成モデルの規模は $n_q = 29,\ n_v = 27,\ n_u = 8,\ n_{\mathrm{body}} = 27,\ n_{\mathrm{eq}} = 3$（`eq_data.shape = (3, 12)`）となった。最後に `spec.to_xml()` の結果を `outputs/08_mjspec_scratch.xml`（1,246 B、文字列からの再コンパイル確認済み）および `outputs/08_mjspec_composed.xml`（28,418 B）へ書き出し、合成シーンを `outputs/08_mjspec_scene.png` に描画した。

---

## 3. `mujoco.minimize` による非線形最小二乗と逆運動学（`03_minimize.py`）

### 3.1 問題設定と残差の定義

`mujoco.minimize.least_squares` は、箱制約（上下限）付きの非線形最小二乗問題

$$
\min_{q \in \mathbb{R}^n} \; \frac{1}{2}\,\|r(q)\|_2^2 \qquad \text{subject to} \quad q_{\min} \le q \le q_{\max}
$$

を解くソルバである（既定の `Quadratic` ノルム以外にも `Norm` サブクラスでロバスト損失を与えられる）。

7 自由度アーム `panda_nohand` の手先サイト $E$（`attachment_site`）を目標姿勢 $\bigl({}^W p_{\mathrm{tgt}}, {}^W R_{\mathrm{tgt}}\bigr)$ へ一致させる 6 次元逆運動学（IK）では、残差 $r(q) \in \mathbb{R}^6$ を並進誤差と姿勢誤差の結合として定義する。

$$
r(q) = \begin{bmatrix} r_p(q) \\ r_r(q) \end{bmatrix}
= \begin{bmatrix} {}^W p_E(q) - {}^W p_{\mathrm{tgt}} \\ \log\bigl({}^W R_E(q)\,{}^W R_{\mathrm{tgt}}^{\top}\bigr) \end{bmatrix}
$$

ここで **四元数差の基準座標系に注意** する必要がある。MuJoCo の `mju_subQuat(res, q_a, q_b)` は $\log(q_b^{-1} q_a)$、すなわち **目標姿勢 $q_b$ のローカル座標系** における回転ベクトルを返す。一方、`mj_jacSite` が返す角速度ヤコビアン ${}^W J_{E,\omega}$ は **世界座標系 $W$ 基準** である。ヤコビアンと残差の座標系を一致させるため、本スクリプトでは世界座標系の誤差四元数 $q_{\mathrm{err}} = q_E\,q_{\mathrm{tgt}}^{-1}$（`mju_mulQuat`）を作り、`mju_quat2Vel(r_r, q_err, 1.0)` で回転ベクトルを取り出している。このとき $r_r \to 0$ の近傍で $\partial r / \partial q$ は世界座標系ヤコビアン $[J_p^\top, J_r^\top]^\top$ と一致する（$r_r \neq 0$ が大きい点では $SO(3)$ 対数写像の右ヤコビアンの分だけ $O(\|r_r\|)$ の差が生じる）。

### 3.2 `mujoco.minimize.least_squares` と減衰最小二乗法（DLS）の仕組み

`mujoco/minimize.py` の実装を確認すると、反復 $k$ で次の処理を行っている。

1. **ヤコビアンの取得**：`jacobian` 引数が `None` の場合は `jacobian_fd` が全パラメータを微小摂動した行列 `xh`（列ごとに摂動）を `residual(xh)` へ一括で渡して前進／後退差分をとる。そのため、`residual(x)` は `(n, k)` の 2 次元配列を受け取り `(m, k)` を返すようにベクトル化して書く必要がある。`jacobian` を渡した場合は解析ヤコビアン（ここでは `mj_jacSite`）を直接使う。
2. **箱制約付き Levenberg–Marquardt ステップ**：$g = J^\top r$、$H = J^\top J + \mu I$ とし、MuJoCo C 関数の箱制約付き二次計画ソルバ `mujoco.mju_boxQP` で

$$
\min_{\Delta q} \; \frac{1}{2}\,\Delta q^\top (J^\top J + \mu I)\,\Delta q + (J^\top r)^\top \Delta q \qquad \text{subject to} \quad q_{\min} - q \le \Delta q \le q_{\max} - q
$$

を解く。
3. **Armijo 条件と $\mu$ の適応**：目的関数が十分減少するまで $\mu$ を増やし（`mu_factor` 倍）、受理後の実減少量と二次モデル予測減少量の比 `ratio` に応じて Fletcher (1971) の規則（`ratio > 0.75` で $\mu$ を減少し `0.75` 未満や `0.25` 未満で増加）で正則化を調整する。

これと比較する単純な **減衰最小二乗法（Damped Least Squares, DLS）**（Wampler 1986, Nakamura & Hanafusa 1986, Buss 2004）は、固定の減衰係数 $\lambda$ を用いて

$$
\Delta q = J^\top \bigl(J J^\top + \lambda^2 I\bigr)^{-1} e, \qquad e = -r(q)
$$

を計算し、更新後に単純に `np.clip(q + dq, lb, ub)` で可動域へ射影する手法である。DLS は 1 ステップが線形方程式 1 回で済む反面、

- $\lambda$ が固定（ここでは $\lambda = 0.05$）であるため、解近傍でもステップが縮んで **1 次収束** にとどまる（Gauss–Newton が $\mu \to 0$ で 2 次収束するのと対照的）。
- 単純な `clip` は二次目的関数の制約方向を考慮しないため、可動域境界に当たると勾配が境界外を向いたまま停滞しやすい。`mju_boxQP` は有効制約を正しく扱う。

### 3.3 100 ターゲットのベンチマーク結果と非 IK 例

関節可動域 $[q_{\min}, q_{\max}]$ 内の一様乱数で生成した 100 個の到達可能ターゲット（`seed=42`）に対し、`home` 姿勢を単一の初期値として 6 次元 IK を解いた結果（成功条件：位置誤差 $< 10^{-3}\ \mathrm{m}$ かつ姿勢誤差 $< 10^{-2}\ \mathrm{rad}$、最大 100 反復）は次のとおりである。

| 手法 | 成功率 | 反復数（中央値） | 最終位置誤差（中央値）[m] | 最終姿勢誤差（中央値）[rad] | 総計算時間（100 問）[ms] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `minimize`（FD ヤコビアン） | **81/100 (81%)** | **10.0** | $5.59 \times 10^{-10}$ | $1.90 \times 10^{-10}$ | 113.1 |
| `minimize`（`mj_jacSite`） | **81/100 (81%)** | **10.0** | $6.52 \times 10^{-10}$ | $1.60 \times 10^{-10}$ | **68.6** |
| DLS（$\lambda = 0.05$ + clip） | 68/100 (68%) | 53.5 | $8.31 \times 10^{-9}$ | $7.78 \times 10^{-9}$ | 88.8 |

収束履歴と最終誤差 CDF は `outputs/08_minimize_ik.png` に保存される。`minimize` はわずか 10 反復（中央値）で $10^{-10}\ \mathrm{m}$ 級まで到達しており、`mj_jacSite` を使うと FD の 7 回分の FK 評価が省けるため 100 問を 68.6 ms（約 0.69 ms/問）で解き切る。なお、19% のターゲットで失敗が残る。すべて単一の `home` 初期値から解いているため、目標の関節配置が初期値から大きく離れていると、非凸な IK の目的関数の局所解や可動域境界に捕まりうる（失敗例の原因は個別には調べていない）。実運用ではマルチスタートや、現在姿勢からの連続追従を用いる。

また、IK 以外の用途（小規模な軌道フィッティング）として、`models/pendulum.xml` の手先 $x$ 座標（ノイズ $\sigma = 5\ \mathrm{mm}$ 付き）から初期角度と関節粘性を同定したデモでは、真値 $(q_0, b) = (1.2000, 0.3500)$、初期値 $(0.6000, 0.0500)$ から 5 反復で $(1.1992, 0.3704)$ を得た。

![Franka Panda の 6D IK 追従アニメーション](../media/08_ecosystem/panda_ik_minimize.gif)

`mujoco.minimize.least_squares`（`mj_jacSite` 利用・前ステップ解からのウォームスタート）により、空間上の 3 次元リサージュ目標（赤球、軌道点群は水色）へ 7 自由度 Panda の手先が連続追従する様子である（`08_ecosystem/make_gifs.py` で生成）。

---

## 4. `mujoco.sysid` によるシステム同定（`04_sysid.py`）

### 4.1 定式化と `mujoco.sysid` の残差定義

シミュレーションと実機のギャップを埋めるには、実機から計測した時系列データ $\{(u_k, y^{\mathrm{meas}}_k)\}$ に最もよく一致するよう物理パラメータ $\theta$ を同定する。`mujoco.sysid` は前節の `mujoco.minimize.least_squares`（または `scipy.optimize.least_squares`）と `mujoco.rollout` を組み合わせたシステム同定ツールボックスである。

`sysid.build_residual_fn` が構成する既定の残差関数は、候補パラメータ $\theta$ に対して次の手順で残差ベクトル $r(\theta)$ を計算する。

1. `apply_param_modifiers(params, spec)` で `MjSpec` にパラメータ修飾子（質量・減衰・イナーシャ・PD ゲインなど）を適用し、`MjModel` をコンパイルする。FD 列が複数ある場合はモデル列をまとめて生成する。
2. `sysid_rollout`（内部で `mujoco.rollout.rollout` を並列スレッドで呼ぶ）により、記録された初期状態 `initial_state` と制御入力 `TimeSeries` から予測センサ時系列 $y^{\mathrm{pred}}(\theta)$ をロールアウトする。
3. 必要に応じ `apply_delayed_ts_window` と `TimeSeries.resample` で時刻合わせを行い、`weighted_diff` によりチャネルごとの差分 $d_{k,c} = y^{\mathrm{meas}}_{k,c} - y^{\mathrm{pred}}_{k,c}$ を計算する。
4. `normalize_residual` により、各センサチャネル $c$ の実測データのノルムで無次元化する。

$$
r_{k,c}(\theta) = \frac{w_c\,(y^{\mathrm{meas}}_{k,c} - y^{\mathrm{pred}}_{k,c}(\theta))}{\|y^{\mathrm{meas}}_{:,c}\|_2 / \sqrt{2}}
$$

これにより位置センサ（rad）と速度センサ（rad/s）のように単位や振幅が異なるチャネルを同じ重みで最小二乗に組み込める。最適化時は条件数の悪化を防ぐため `x_scale="jac"`（ヤコビアン列ノルムによるスケーリング）を指定した。

なお、`mujoco 4.1.0` の `sysid.optimize(..., verbose=False)` には API 上の小さな癖がある。`optimize` の引数 `verbose` は最適化後のサマリー表出力のみを制御し、バックエンド（`_mujoco_least_squares`）の進捗出力を制御する `verbose` は `**optimizer_kwargs` から `pop("verbose", True)` される仕様だが、Python の関数呼び出し上 `verbose` キーワード引数は 2 回渡せないため、既定で反復ログが出力される。

### 4.2 実験設計：同定対象・励起信号・検証データ

`models/arm3.xml` に `MjSpec` で全 3 関節の位置・速度センサ（`jointpos`, `jointvel`）を追加し、次の **5 つの物理パラメータ** を同時に同定する。真値モデルで 3.0 s（$\Delta t = 1\ \mathrm{ms}$、3,000 ステップ）のロールアウトを行い、関節角に $\sigma_q = 2 \times 10^{-3}\ \mathrm{rad}$、関節角速度に $\sigma_{\dot{q}} = 2 \times 10^{-2}\ \mathrm{rad/s}$ のガウス観測ノイズを加えたものを「実測データ」とした。

- **同定用励起信号（`multisine_excitation`）**：3 関節すべてに異なる 2 周波数の正弦波を重ね合わせたマルチサイン入力（各軸の慣性・連成・粘性・クーロン摩擦を十分に励起する）。
- **ホールドアウト検証信号（`validation_excitation`）**：同定に使っていない別の周波数・振幅・位相の組み合わせ（3.0 s）。過学習ではなく真の物理パラメータが捉えられたかを確かめる。
- **比較用の貧弱な励起信号（`poor_excitation`）**：第 1 関節のみに低振幅・単一低周波（$0.6 \sin(2\pi \cdot 0.3 t)$）を与えたケース。

### 4.3 実測結果：同定精度・検証軌道・励起の重要性

マルチサイン励起での同定は壁時計時間 **3.11 s**（24 反復、残差評価 199 回）で収束し、正規化残差 RMS は `0.0366 -> 0.0001`、最適解でのヤコビアン条件数 $\mathrm{cond}(J) = 68.88$ となった。

| パラメータ | 真値 | 初期値（誤り） | 同定値（マルチサイン） | 相対誤差 | 同定値（貧弱な励起） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `link2_mass` [kg] | `0.7000` | `1.1500` | `0.7000` | `0.001%` | `0.2000`（下限張り付き） |
| `link3_mass` [kg] | `0.4000` | `0.1800` | `0.4000` | `0.002%` | `0.4729` |
| `j1_damping` [Nms/rad] | `0.2500` | `0.0500` | `0.2500` | `0.009%` | `0.3535` |
| `j2_armature` [$\mathrm{kg\,m^2}$] | `0.0800` | `0.0100` | `0.0800` | `0.011%` | `0.0010`（下限張り付き） |
| `j3_frictionloss` [Nm] | `0.1200` | `0.0200` | `0.1200` | `0.034%` | `0.0000`（下限張り付き） |

ホールドアウト検証軌道（ノイズなし真値との RMSE）は次のとおり大幅に改善した。

| 検証指標（`validation_excitation` 3.0 s） | 初期値（nominal） | 同定後（identified） |
| --- | ---: | ---: |
| 関節角 RMSE [rad] | `3.0185` | `2.0257e-04` |
| 関節角速度 RMSE [rad/s] | `6.7832` | `1.3066e-03` |

注目すべきは **励起の質が同定可能性（identifiability）を決める** という点である。第 1 関節だけをゆっくり揺らした `poor_excitation` では、第 2・第 3 関節の加減速や摩擦の符号反転が十分に生じないため、`link2_mass`、`j2_armature`、`j3_frictionloss` がいずれも探索範囲の下限に張り付き、最大相対誤差 **100.0%** となった。十分な周波数帯域と全軸の励起を含む軌道データを用意することがシステム同定の成否を分ける。

フィッティング軌道・検証軌道のプロットは `outputs/08_sysid_trajectories.png`、インタラクティブ HTML レポートは `outputs/08_sysid_report/report.html` に保存される。

![arm3 検証軌道における初期パラメータと同定後パラメータの比較](../media/08_ecosystem/sysid_arm3_comparison.gif)

ホールドアウト検証軌道において、緑球が真のモデルの手先位置を示す。左（初期の誤ったパラメータ）は軌道が真値から大きく外れる一方、右（`mujoco.sysid` で同定後）は全区間にわたり真の手先位置と重なっている（`08_ecosystem/make_gifs.py` で生成）。

---

## 5. OpenUSD エクスポートと `mujoco-usd`（`05_usd_export.py`）

### 5.1 なぜ OpenUSD を使うか

OpenUSD（Universal Scene Description）は Pixar が開発し、現在では NVIDIA Omniverse / Isaac Sim、Blender、および DeepMind・Disney Research・NVIDIA が共同推進する物理エンジン **Newton** などで広く使われる 3D シーン記述標準である。MuJoCo のシミュレーション結果を USD として書き出すことで、高精細パストレーシングによる可視化（Blender / Omniverse）や、他シミュレータ・ロボットアセット基盤とのデータ交換が可能になる。

MuJoCo 4.1.0 の `mujoco.usd` 名前空間には役割の異なる 2 つのレイヤが用意されている。

1. **`mujoco.usd.exporter.USDExporter`**（`mujoco-core` 同梱）：シミュレーションの各ステップから `MjvScene` のジオメトリ・マテリアル・カメラ・ライトを取得し、時間サンプル付きの変換行列（`xformOp:transform`）を持つ `.usd` / `.usda` / `.usdc` ステージへ書き出す。
2. **`mujoco-usd 4.1.0`**（`mujoco.usd.writer.UsdWriter`, `mujoco.usd.layer_sink.LayerSink`, `mujoco.usd.MjcPhysics`, `libusdMjcf.so`）：`newton-usd-schemas`（`0.9.0`）の上に構築された双方向プラグインである。`UsdPhysics` と MuJoCo 固有の `MjcPhysics` スキーマ（本環境では `CollisionAPI`, `JointAPI`, `Actuator`, `Tendon` 等 16 シンボル）を解釈して USD ファイルから直接 `MjSpec.from_file(...)` を読めたり、逆に `UsdWriter` + `LayerSink` で既存の USD レイヤへ高速にポーズを書き戻したりできる。

### 5.2 `box_pile.xml` のエクスポートと `pxr` による検証結果

`05_usd_export.py` では、`models/box_pile.xml`（32 個の自由箱が床に落下する接触シーン）を 60 フレーム（20 ms 間隔、計 1.2 s）分シミュレートし、`USDExporter` で `outputs/08_box_pile.usda`（547.7 KB）を出力した。続けて `pxr.Usd.Stage.Open` で再読み込みし、タイムコードや各プリムの位置・姿勢が記録済みの `mjData.xpos` / `mjData.xquat` と一致するか検証した。

- **USD ステージ情報**：`upAxis = Z`、`timeCodes = 0.0 .. 60.0`（60.0 fps）、総プリム数 **140**（`Mesh`: 33、`Xform`: 37、`Material`: 33、`Shader`: 33、`DomeLight`: 1、`SphereLight`: 2、`<Typeless>`: 1）
- **変換一致検証**（ボディ 1, 16, 32 $\times$ フレーム 0, 20, 40, 59）：最大位置誤差 **`1.12e-08 m`**、最大四元数誤差 **`5.38e-09`**（`.usda` テキスト書き出しの丸め誤差範囲で完全一致）

---

## 6. MuJoCo Studio（`06_studio.md`・`06_studio_plugin.py`）

MuJoCo 4.0.0 で分離された `mujoco-studio 4.1.0` は、従来の C++ `simulate` に代わるプラグイン指向の GUI / Web ビューアである。ローカルでの起動だけでなく、`--gfx web` と同梱の `mujoco-studio-wasm 4.1.0`（Emscripten 製ブラウザクライアント）により、ヘッドレスの Linux ワークステーションから SSH や VPN 越しにブラウザで操作できる。また `--hot_reload plugins,model` でモデルや Python `SimPlugin` / `ViewerPlugin` を再起動なしで反映できる。

詳しい起動手順、セキュリティ上の注意（`--private` + SSH トンネル）、ホットリロード仕様、およびヘッドレスでの HTTP 200 疎通確認結果は [`06_studio.md`](06_studio.md) と最小プラグイン例 [`06_studio_plugin.py`](06_studio_plugin.py) にまとめている。

---

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| [`01_menagerie.py`](01_menagerie.py) | `mujoco_menagerie` のカタログ調査、キャッシュ確認、Panda / Go1 / G1 の読み込みと PNG 出力 |
| [`02_mjspec.py`](02_mjspec.py) | `MjSpec` によるゼロからの構築（`mjNEQDATA=12`）、Panda + Robotiq 2F-85 結合、`recompile`、XML 出力 |
| [`03_minimize.py`](03_minimize.py) | `mujoco.minimize.least_squares`（FD / `mj_jacSite`）と DLS の 100 問 IK 比較、非 IK フィッティング |
| [`04_sysid.py`](04_sysid.py) | `mujoco.sysid` による `arm3.xml` の 5 パラメータ同定、検証軌道評価、貧弱な励起との比較、HTML レポート |
| [`05_usd_export.py`](05_usd_export.py) | `USDExporter` による `box_pile.xml` の `.usda` 書き出しと `pxr.Usd` による位置・姿勢一致検証 |
| [`06_studio.md`](06_studio.md) | MuJoCo Studio のローカル起動・`--gfx web` リモート視聴・ホットリロード・プラグイン API 解説 |
| [`06_studio_plugin.py`](06_studio_plugin.py) | `arm3.xml` へ PD + バイアス補償を適用する最小 `SimPlugin` |
| [`make_gifs.py`](make_gifs.py) | 本章の代表的な GIF（`media/08_ecosystem/`）の生成 |

---

## 参考文献

- E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pp. 5026–5033, 2012.
- MuJoCo Documentation, "Python Bindings" (`MjSpec`, `minimize`, `rollout`), https://mujoco.readthedocs.io/en/stable/python.html
- MuJoCo Documentation, "Model Editing" (`MjSpec`), https://mujoco.readthedocs.io/en/stable/programming/modeledit.html
- MuJoCo Documentation, "Changelog" (4.0.0 / 4.1.0), https://mujoco.readthedocs.io/en/stable/changelog.html
- Google DeepMind, *MuJoCo Menagerie: A collection of high-quality simulation models for MuJoCo*, https://github.com/google-deepmind/mujoco_menagerie
- MuJoCo Studio & `mujoco.sysid` Documentation, https://mujoco.readthedocs.io/en/stable/
- OpenUSD (Pixar Animation Studios), *Universal Scene Description*, https://openusd.org/
- Newton / `newton-usd-schemas`, *Newton Physics Engine USD Schemas*, https://github.com/newton-physics/newton-usd-schemas
- S. R. Buss, "Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods," Technical report, University of California, San Diego, 2004.
- Y. Nakamura and H. Hanafusa, "Inverse kinematic solutions with singularity robustness for robot manipulator control," *ASME Journal of Dynamic Systems, Measurement, and Control*, vol. 108, no. 3, pp. 163–171, 1986.
- C. W. Wampler, "Manipulator inverse kinematic solutions based on vector formulations and damped least-squares methods," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 16, no. 1, pp. 93–101, 1986.
- R. Fletcher, "A modified Marquardt subroutine for non-linear least squares," AERE Report R-6799, 1971.
