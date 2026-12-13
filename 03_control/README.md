# 03_control：モデルベース制御

02 章で確かめた運動方程式

$$
M(q)\,\ddot{q} + c(q, \dot{q}) = \tau + \tau_{\mathrm{passive}} + J_c^{\top} f_c
$$

を使い、関節空間の PD 制御、計算トルク法、操作空間制御を実装する。最後に、同じ制御則を MuJoCo のアクチュエータ（MJCF 側）で書く場合と Python 側で書く場合の違いを整理する。

主に使うモデルは、新たに追加した平面 3 リンクアーム [`models/arm3.xml`](../models/arm3.xml) である。$x$-$z$ 平面内で動き、関節軸はすべて $+y$、重力は $-z$ 向きである。各関節にトルク入力の `motor`（`gear="1"`、入力制限なし）と粘性 $b = 0.05$ の関節ダンパを持つ。刻み幅は $\Delta t = 1\,\mathrm{ms}$、積分器は `implicitfast` である。

数値はすべて、Intel Core i7-14700F、MuJoCo 4.1.0、Python 3.12（conda の `ai` 環境）で実行した結果である。

## 1. 制御則に使う `mjData` の値はいつの状態か

制御則は $M(q)$ や $c(q,\dot{q})$ を `mjData` から読む。ここで注意が要る。`mj_step` は「現在の状態で `mj_forward` 相当の計算をしてから積分する」ので、`mj_step` から戻った時点の `qpos`, `qvel` は新しい状態だが、`qfrc_bias` や `M` は **積分前の状態** の値のままである。

そこで本章では、MuJoCo の `mj_step` を 2 つに分けた次の形を使う。

```python
mujoco.mj_step1(model, data)   # position and velocity stages for the current state
data.ctrl[:] = control_law(data)  # M, qfrc_bias, qfrc_passive are up to date here
mujoco.mj_step2(model, data)   # actuation, acceleration, integration
```

`mj_step1` は `qpos`, `qvel` だけで決まる量（運動学、$M$ とその分解、`qfrc_bias`、`qfrc_passive` など）を計算し、`mj_step2` は `ctrl` を使う残りの計算と積分を行う。この分割は RK4 では使えないため、`arm3.xml` の積分器は `implicitfast` にしている。

この扱いの差は数値に現れる。2 節の計算トルク法を、1 ステップ前の `qfrc_bias` を使う形（積分器 RK4）で実行すると、`mj_fullM` 版と `mj_inverse` 版のトルクの差は最大 $8 \times 10^{-7}$ であった。`mj_step1` の形にすると差は $7 \times 10^{-15}$ になり、機械精度で一致する。

## 2. 関節空間の PD 制御と重力補償

目標姿勢 $q_d$ に対し、誤差を $e = q_d - q$ とする。比較する制御則は次の 3 つである。

$$
\begin{aligned}
\text{(a) PD:}\quad & \tau = K_p e - K_d \dot{q} \\
\text{(b) PD + 重力補償:}\quad & \tau = K_p e - K_d \dot{q} + g(q) \\
\text{(c) PD + バイアス補償:}\quad & \tau = K_p e - K_d \dot{q} + c(q, \dot{q})
\end{aligned}
$$

$c(q,\dot{q})$ は `qfrc_bias` そのものである。重力項 $g(q)$ は $c(q, 0)$ に等しいので、`qvel` を 0 にした作業用の `MjData` で `mj_rne(m, d, 0, res)` を呼んで求める（`mj_rne` の前に `mj_kinematics`、`mj_comPos`、`mj_comVel` が必要）。

(a) が静止する点では $\dot{q} = 0$ なので、釣り合いの式は $K_p e_{\mathrm{ss}} = g(q_d - e_{\mathrm{ss}})$ である。重力の分だけ定常偏差が残り、その大きさはこの式を反復して解けば予測できる。

`01_pd_gravity.py` の結果（$K_p = \mathrm{diag}(60, 40, 20)$、$K_d = \mathrm{diag}(6, 4, 2)$、$q_d = (0.3, -0.5, 0.4)$、3 秒後）は次のとおりである。

| 制御則 | 最終誤差 $e$ [rad] |
| --- | --- |
| (a) PD | $(-0.1375, -0.0641, -0.0179)$ |
| (a) の予測値 $K_p e = g(q_d - e)$ | $(-0.1375, -0.0641, -0.0179)$ |
| (b) PD + $g(q)$ | $1.2 \times 10^{-7}$ 以下 |
| (c) PD + `qfrc_bias` | $1.2 \times 10^{-7}$ 以下 |

(a) の定常偏差は予測値と 4 桁以上一致する。(b) と (c) は定常偏差がなくなる（残る $10^{-7}$ は 3 秒の時点でまだ減衰しきっていない過渡応答である）。目標が静止点なので、(b) と (c) の差はコリオリ力・遠心力の補償の有無だけで、結果はほとんど同じになる。

誤差の時系列は `outputs/03_pd_gravity.png` に保存される。

![PD 制御と重力補償あり PD 制御の比較](../media/03_control/pd_gravity.gif)

赤丸で示した目標手先位置に対し、重力補償なし（左）は重力で垂れ下がり定常偏差が残るのに対し、重力補償あり（右）は目標へ収束する（`03_control/make_gifs.py` で生成）。

## 3. 計算トルク法

### 3.1 制御則

目標軌道 $q_d(t)$、$\dot{q}_d(t)$、$\ddot{q}_d(t)$ に対し、参照加速度

$$
a_{\mathrm{ref}} = \ddot{q}_d + K_d \dot{e} + K_p e
$$

を作り、それを実現するトルクを運動方程式から求める。

$$
\tau = M(q)\,a_{\mathrm{ref}} + c(q, \dot{q}) - \tau_{\mathrm{passive}}
$$

拘束力がなければ、これを運動方程式に代入して $M(q)$ が正則であることを使うと $\ddot{q} = a_{\mathrm{ref}}$、すなわち誤差は関節ごとに独立な線形系

$$
\ddot{e} + K_d \dot{e} + K_p e = 0
$$

に従う。$K_p = \omega_n^2 I$、$K_d = 2\omega_n I$ とすると臨界減衰になり、$e(t) = \bigl(e_0 + (\dot{e}_0 + \omega_n e_0)\,t\bigr)\,e^{-\omega_n t}$ である。

$\tau_{\mathrm{passive}}$ の項を忘れやすい。`arm3.xml` は関節ダンパ $\tau_{\mathrm{passive}} = -b\dot{q}$ を持つので、これを打ち消さないと $a_{\mathrm{ref}}$ が実現されない。

### 3.2 2 通りの実装

- **A（`mj_fullM`）**：`mj_fullM` で密な $M$ を作り、`M @ a_ref + qfrc_bias - qfrc_passive` を計算する。
- **B（`mj_inverse`）**：作業用の `MjData` に現在の `qpos`, `qvel` と `qacc = a_ref` を入れて `mj_inverse` を呼ぶ。02 章で見たとおり `qfrc_inverse` $= M\ddot{q} + c - \tau_{\mathrm{passive}} - J_c^{\top} f_c$ なので、受動力と拘束力の扱いまで含めて A と同じ値を返す。

`mj_inverse` は渡した `MjData` の多くのフィールドを書き換えるので、シミュレーション用の `MjData` とは別のものを使う。

### 3.3 結果

`02_computed_torque.py` では、`home` 姿勢から $q_d(t) = q_{\mathrm{home}} + \delta + A \sin(\omega t)$（$\delta = (0.1, -0.1, 0.1)$、$A = (0.5, 0.4, 0.6)$、$\omega = (2, 3, 4)\ \mathrm{rad/s}$）を追従させる。計算トルク法は $\omega_n = 20\ \mathrm{rad/s}$（$K_p = 400$、$K_d = 40$）とした。比較する PD + `qfrc_bias` には、閉ループの帯域をそろえるため $K_p$, $K_d$ に $\mathrm{diag}(M(q_{\mathrm{home}}))$ を掛けたゲインを使う。

| 項目 | 値 |
| --- | --- |
| A と B のトルクの差の最大値 | $7.1 \times 10^{-15}$ |
| A で $\tau_{\mathrm{passive}}$ を省いた場合の B との差 | $1.6 \times 10^{-1}$ |
| A と B の誤差の時系列の差の最大値 | $2.2 \times 10^{-16}$ |
| 1 秒以降の RMS 誤差、計算トルク法 [rad] | $(6.8, 10.0, 7.4) \times 10^{-5}$ |
| 1 秒以降の RMS 誤差、PD + `qfrc_bias` [rad] | $(2.8, 5.0, 40.9) \times 10^{-3}$ |
| 計算トルク法の誤差と理想的な応答 $e(t)$ の差の最大値 | $1.3 \times 10^{-3}$ |

PD は関節間の慣性の連成（$M$ の非対角項）と姿勢による $M$ の変化を補償しないので、誤差が 1〜2 桁大きい。特に第 3 関節は、他の関節の加速度による反力を直接受けて誤差が大きい。

計算トルク法の応答と理想的な連続時間の応答 $e(t)$ との差は、$\Delta t$ に比例する。$\Delta t = 1, 0.5, 0.25\ \mathrm{ms}$ でそれぞれ $1.34 \times 10^{-3}$、$6.7 \times 10^{-4}$、$3.4 \times 10^{-4}$ であった。制御入力を 1 ステップの間一定に保つこと（零次ホールド）と、半陰的オイラー法による積分の、いずれも 1 次の離散化誤差である。

なお、PD に計算トルク法と同じ生のゲイン（$K_d = 40$）を与えると、慣性の小さい第 3 関節（`home` 姿勢で $M_{33} \approx 0.0059\ \mathrm{kg\,m^2}$）で $\Delta t\,K_d / M_{33} \approx 6.8 > 2$ となり、数ステップで発散した。計算トルク法は $M$ を掛けることでゲインを各関節の慣性に自動的に合わせている、と見ることもできる。

誤差の時系列は `outputs/03_computed_torque.png` に保存される。

![計算トルク法と PD 制御の軌道追従比較](../media/03_control/computed_torque.gif)

関節軌道の目標手先位置（赤丸）に対し、PD + バイアス補償（左）は慣性連成により遅れが生じる一方、計算トルク法（右）は正確に追従する（`03_control/make_gifs.py` で生成）。

## 4. 操作空間制御

### 4.1 タスク空間の運動方程式

手先サイト $E$ の位置 ${}^W p_E$ のうち、アームが動ける $x$, $z$ の 2 成分をタスク座標 $x \in \mathbb{R}^2$ とする。`mj_jacSite` が返す ${}^W J_{E,p}$（$3 \times n_v$）の 1 行目と 3 行目を $J$（$2 \times 3$）とすると、

$$
\dot{x} = J \dot{q}, \qquad \ddot{x} = J \ddot{q} + \dot{J} \dot{q}
$$

である。関節空間の運動方程式に $J M^{-1}$ を左から掛けて $\ddot{q}$ を消すと、タスク空間の慣性行列

$$
\Lambda(q) = \left(J M^{-1} J^{\top}\right)^{-1}
$$

が現れ、タスク空間の力 $F$ と $\tau = J^{\top} F$ の関係から、手先は質量 $\Lambda$ を持つ物体のように振る舞う。

### 4.2 制御則

タスク誤差 $e = x_d - x$ に対し、

$$
\begin{aligned}
F &= \Lambda \left( \ddot{x}_d + K_d \dot{e} + K_p e - \dot{J} \dot{q} \right) \\
\bar{J} &= M^{-1} J^{\top} \Lambda \\
N^{\top} &= I - J^{\top} \bar{J}^{\top} \\
\tau &= J^{\top} F + N^{\top} M \left( K_n (q_0 - q) - D_n \dot{q} \right) + c(q, \dot{q}) - \tau_{\mathrm{passive}}
\end{aligned}
$$

とする。$\bar{J}$ は動力学的に整合な一般化逆行列であり、$J \bar{J} = I$ を満たす。$N^{\top}$ を通した関節トルクは $J M^{-1} N^{\top} = J M^{-1} - \Lambda^{-1} \Lambda J M^{-1} = 0$ より手先の加速度に影響しない。3 関節に対してタスクは 2 次元なので 1 自由度の冗長性があり、その零空間で姿勢 $q_0$（`home`）を保つ。

$c(q,\dot{q})$ を関節空間でそのまま足しているのは、$J^{\top} \Lambda J M^{-1} c + N^{\top} c = c$ が恒等的に成り立つためである。タスク空間のバイアス力 $\Lambda J M^{-1} c$ と零空間のバイアス力に分けて書いても、トルクは同じになる。

実装上の要点は次のとおりである。

- $M^{-1} J^{\top}$ は逆行列を作らず `mj_solveM(m, d, x, y)` で求める。`y` の各行を右辺として $M x_i = y_i$ を解くので、`y` に $J$（行が $J$ の各行）を渡すと、`x` に $(M^{-1} J^{\top})^{\top}$ が返る。`x` と `y` は C 連続の配列でなければならない。`mj_step1` が $M$ の分解まで計算しているので、そのまま使える。
- $\dot{J}\dot{q}$ は、$\dot{J} = \sum_i (\partial J / \partial q_i)\,\dot{q}_i$ を使い、$q$ を $\dot{q}$ の向きに $\varepsilon = 10^{-6}$ だけ動かした作業用 `MjData` でのヤコビアンとの差分 $\bigl(J(q + \varepsilon \dot{q}) - J(q)\bigr)\dot{q} / \varepsilon$ で求める。関節がすべてヒンジなので $q + \varepsilon \dot{q}$ はそのまま有効な姿勢である（四元数を含む場合は 02 章と同じく `mj_integratePos` を使う）。

### 4.3 結果

`03_operational_space.py` は、`home` 姿勢での手先位置を中心に、半径 $0.1\ \mathrm{m}$、周期 2 s の円を描かせる（半径は最初の 1 s で 0 から滑らかに増やす）。$K_p = 400$、$K_d = 40$、$K_n = 25$、$D_n = 10$ である。

| 条件 | 1 秒以降の最大タスク誤差 | 関節の $q - q_0$ の最大値 [rad] |
| --- | --- | --- |
| 零空間の姿勢制御あり | $1.2 \times 10^{-4}\ \mathrm{m}$ | $(0.32, 0.86, 1.32)$ |
| 零空間の姿勢制御なし | $8.2 \times 10^{-4}\ \mathrm{m}$ | $(1.55, 2.93, 3.29)$ |

どちらも手先は円を追従するが、零空間の項がないと冗長な 1 自由度が何にも拘束されず、関節は大きくさまよう（第 3 関節は 3 rad 以上回る）。姿勢制御ありでは関節の動きは円の周期に合わせた周期運動になる。タスク誤差も $\Delta t$ に比例し、姿勢制御ありで $\Delta t = 0.5\ \mathrm{ms}$ にすると $5.9 \times 10^{-5}\ \mathrm{m}$ に半減した。姿勢制御なしでタスク誤差が大きいのは、関節速度が大きくなり離散化誤差が増えるためである。

経路上での $\Lambda$ の条件数は 4.5〜12.1 であった。特異姿勢（手先が伸び切る姿勢など）に近づくと $J M^{-1} J^{\top}$ が特異に近づき、$\Lambda$ と制御トルクが発散する。実用上は減衰付き逆行列などで対処する。

手先の軌跡、タスク誤差、関節の動きは `outputs/03_operational_space.png` に保存される。

![操作空間制御による円軌道追従と零空間姿勢制御の有無](../media/03_control/osc_circle.gif)

手先はどちらも水色の目標円（赤丸が現在目標）を追従するが、零空間の姿勢制御あり（左）は関節姿勢を保ち、なし（右）は冗長自由度が大きくドリフトする（`03_control/make_gifs.py` で生成）。

## 5. アクチュエータと制御則の置き場所

### 5.1 MuJoCo のアクチュエータ

MuJoCo のアクチュエータが関節に与える力は、伝達（ここでは関節そのもの）を通じて

$$
f = \mathrm{gain} \cdot u + \mathrm{bias}(q, \dot{q}), \qquad \mathrm{gain} = g_0, \quad \mathrm{bias} = b_0 + b_1 q + b_2 \dot{q}
$$

の形で書ける（`gaintype="fixed"`、`biastype="affine"` の場合。$u$ は `ctrl`、活性化状態を持たない場合）。`motor`、`position`、`velocity` はこの `general` の特別な場合を短く書くためのものである。

| 要素 | `gainprm` | `biasprm` | 力 |
| --- | --- | --- | --- |
| `motor` | $1$ | なし | $f = u$ |
| `position kp kv` | $k_p$ | $(0, -k_p, -k_v)$ | $f = k_p (u - q) - k_v \dot{q}$ |
| `velocity kv` | $k_v$ | $(0, 0, -k_v)$ | $f = k_v (u - \dot{q})$ |

### 5.2 同じ制御則の 3 通りの実装

`04_actuators.py` は 1 自由度の振り子（`pendulum.xml` と同じ形状、慣性モーメント約 $1.001\ \mathrm{kg\,m^2}$、$\Delta t = 2\ \mathrm{ms}$）を、$k_p = 50$、$k_v = 10$、$q_d = 1$ で次の 3 通りに動かす。

- `motor` と Python の PD：`ctrl = kp * (q_d - q) - kv * qvel`
- `position` アクチュエータ：`ctrl = q_d`
- `general` アクチュエータで `position` と同じパラメータ：`ctrl = q_d`

| 積分器 | motor + PD と position の差 | position と general の差 |
| --- | --- | --- |
| `Euler` | $2.1 \times 10^{-17}$ | $0$ |
| `implicitfast` | $3.7 \times 10^{-3}$ | $0$ |

`position` と `general` はまったく同じ計算になる。`Euler` では Python 側の PD とも一致するが、`implicitfast` では差が出る。`implicitfast` はアクチュエータ力の速度に関する微分（ここでは $-k_v$）を陰的に積分するのに対し、Python で計算した `ctrl` は MuJoCo から見ればただの定数で、$\dot{q}$ への依存が見えないためである。

### 5.3 大きな速度ゲインでの安定性

速度ゲインを $k_v = 1500$ にすると差がはっきりする。陽的に積分した減衰項が安定である条件はおよそ $\Delta t\,k_v / I < 2$、すなわち $k_v < 1000$ である。

| 実装 | 結果 |
| --- | --- |
| motor + Python の PD、`Euler` | 発散（$\max |q| = 2.5 \times 10^{7}$） |
| position、`Euler` | 発散（$\max |q| = 1.1 \times 10^{4}$） |
| position、`implicitfast` | 安定。3 秒後に $q = 0.0942$ |

`implicitfast` での応答は、強い過減衰の 1 次遅れ $q \approx 1 - e^{-t k_p / k_v}$ の予測 $0.0952$（時定数 $k_v / k_p = 30\ \mathrm{s}$）とほぼ一致する。高い速度ゲインや硬いダンパを使うなら、制御則をアクチュエータとして MJCF に書き、陰的な積分器を使うのがよい。

### 5.4 速度アクチュエータと重力補償

`velocity` アクチュエータに `ctrl = 1` rad/s を与えると、重力のある振り子では最後の 1 秒の角速度が 0.125〜0.214 rad/s にとどまった。$k_v (1 - \dot{q})$ のトルクで重力トルク $m g l \sin q$（最大 $9.81\ \mathrm{N\,m}$）に抗するので、$k_v = 10$ では目標速度に届かない。

MJCF ではボディに `gravcomp="1"` を付けると、そのボディの重力を打ち消す力が `qfrc_gravcomp` として加わる（既定では受動力 `qfrc_passive` に含まれる）。これを付けると角速度は 1.000 rad/s になった。同様に `position` アクチュエータの定常偏差は

| `gravcomp` | 5 秒後の $q_d - q$ [rad] |
| --- | --- |
| 0 | $1.477 \times 10^{-1}$（予測値 $k_p e = m g l \sin(q_d - e)$ から $1.477 \times 10^{-1}$） |
| 1 | $1.6 \times 10^{-11}$ |

となり、2 節の Python 側での重力補償と同じ効果が MJCF だけで得られる。

### 5.5 どちらに置くか

| 観点 | MJCF のアクチュエータ | Python の制御則（`motor` + `ctrl`） |
| --- | --- | --- |
| 表せる制御則 | 関節ごとのアフィンな PD、速度制御、1 次遅れなど | 任意（計算トルク法、操作空間制御、最適化など） |
| 積分 | 速度微分を陰的に扱える（`implicitfast`、`implicit`） | `ctrl` は 1 ステップの間一定。高ゲインで不安定になりやすい |
| 速度 | C で計算され、`mujoco.batch` や MJX でもそのまま並列化される | Python のループが律速になりやすい |
| 実機との対応 | サーボの内部ループ（位置・速度制御）を表すのに向く | 上位の制御器を表すのに向く |

実機のサーボが内部で位置・速度ループを持つなら、それは MJCF のアクチュエータとしてモデルに含め、上位の制御則（目標値の生成、計算トルク法、操作空間制御）を Python に置くのが自然な分け方である。06 章の強化学習のように方策がトルクを直接出す場合は `motor` を使う。

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_pd_gravity.py` | PD、PD + 重力補償（`mj_rne`）、PD + `qfrc_bias` の比較と定常偏差の予測 |
| `02_computed_torque.py` | 計算トルク法の `mj_fullM` 版と `mj_inverse` 版、PD との追従誤差の比較 |
| `03_operational_space.py` | 操作空間制御（$\Lambda$、$\dot{J}\dot{q}$、零空間の姿勢制御） |
| `04_actuators.py` | `motor` + Python、`position`、`general`、`velocity` の比較、陰的積分、`gravcomp` |
| `make_gifs.py` | 本章のサンプルの挙動を `media/03_control/` に GIF 出力 |

## 参考資料

- MuJoCo Documentation, "Computation" (Actuation model, Integrators), https://mujoco.readthedocs.io/en/stable/computation/index.html
- MuJoCo Documentation, "XML Reference" (actuator, body/gravcomp), https://mujoco.readthedocs.io/en/stable/XMLreference.html
- MuJoCo Documentation, "API Reference" (mj_step1, mj_step2, mj_inverse, mj_solveM, mj_rne), https://mujoco.readthedocs.io/en/stable/APIreference/index.html
- O. Khatib, "A unified approach for motion and force control of robot manipulators: The operational space formulation," IEEE Journal on Robotics and Automation, vol. 3, no. 1, pp. 43–53, 1987.
- B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer, 2009（8 章 運動制御、9 章 力制御）.
- K. M. Lynch, F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017（11 章 Robot Control）.
