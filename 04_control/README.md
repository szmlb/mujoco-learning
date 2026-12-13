# 04_control：モデルベース制御

02 章で確かめた運動方程式

$$
M(q)\,\ddot{q} + c(q, \dot{q}) = \tau + \tau_{\mathrm{passive}} + J_c^{\top} f_c
$$

を使い、関節空間の PD 制御、計算トルク法、操作空間制御、インピーダンス制御、力制御・ハイブリッド制御を実装する。最後に、同じ制御則を MuJoCo のアクチュエータ（MJCF 側）で書く場合と Python 側で書く場合の違いを整理する。

主に使うモデルは、平面 3 リンクアーム [`models/arm3.xml`](../models/arm3.xml) および手先接触球と $x = 0.60\,\mathrm{m}$ の垂直壁を加えた [`models/arm3_wall.xml`](../models/arm3_wall.xml) である。$x$-$z$ 平面内で動き、関節軸はすべて $+y$、重力は $-z$ 向きである。各関節にトルク入力の `motor`（`gear="1"`、入力制限なし）と粘性 $b = 0.05$ の関節ダンパを持つ。刻み幅は $\Delta t = 1\,\mathrm{ms}$、積分器は `implicitfast` である。

数値はすべて、Intel Core i7-14700F、MuJoCo 4.1.0、Python 3.12で実行した結果である。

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

誤差の時系列は `outputs/04_pd_gravity.png` に保存される。

![PD 制御と重力補償あり PD 制御の比較](../media/04_control/pd_gravity.gif)

赤丸で示した目標手先位置に対し、重力補償なし（左）は重力で垂れ下がり定常偏差が残るのに対し、重力補償あり（右）は目標へ収束する（`04_control/make_gifs.py` で生成）。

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

誤差の時系列は `outputs/04_computed_torque.png` に保存される。

![計算トルク法と PD 制御の軌道追従比較](../media/04_control/computed_torque.gif)

関節軌道の目標手先位置（赤丸）に対し、PD + バイアス補償（左）は慣性連成により遅れが生じる一方、計算トルク法（右）は正確に追従する（`04_control/make_gifs.py` で生成）。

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

手先の軌跡、タスク誤差、関節の動きは `outputs/04_operational_space.png` に保存される。

![操作空間制御による円軌道追従と零空間姿勢制御の有無](../media/04_control/osc_circle.gif)

手先はどちらも水色の目標円（赤丸が現在目標）を追従するが、零空間の姿勢制御あり（左）は関節姿勢を保ち、なし（右）は冗長自由度が大きくドリフトする（`04_control/make_gifs.py` で生成）。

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

実機のサーボが内部で位置・速度ループを持つなら、それは MJCF のアクチュエータとしてモデルに含め、上位の制御則（目標値の生成、計算トルク法、操作空間制御）を Python に置くのが自然な分け方である。07 章の強化学習のように方策がトルクを直接出す場合は `motor` を使う。

## 6. インピーダンス制御（`05_impedance.py`）

位置制御や軌道追従制御は「目標位置に硬く合わせる」のが目的である。しかし壁や物体に接触する作業では、位置誤差が生じたときに過大な接触力を出さず、手先と環境の間の **動的な関係（インピーダンス）** を設計するほうが安全で自然である。

### 6.1 前提と閉ループの導出

4 節と同様に、手先位置 ${}^W p_E$ の $x, z$ 成分をタスク座標 $x \in \mathbb{R}^2$、ヤコビアンを $J \in \mathbb{R}^{2 \times 3}$、タスク空間の慣性行列を $\Lambda(q) = (J M^{-1} J^{\top})^{-1}$、動力学的に整合な一般化逆行列を $\bar{J} = M^{-1} J^{\top} \Lambda$、零空間射影を $N^{\top} = I - J^{\top} \bar{J}^{\top}$ とする。手先に環境からの外力 $F_{\mathrm{ext}} \in \mathbb{R}^2$ が働くとき、関節空間の運動方程式は

$$
M(q)\,\ddot{q} + c(q, \dot{q}) = \tau + \tau_{\mathrm{passive}} + J^{\top} F_{\mathrm{ext}}
$$

である（仮想仕事の原理より、手先力 $F_{\mathrm{ext}}$ に対応する一般化力は $J^{\top} F_{\mathrm{ext}}$ となる）。左から $J M^{-1}$ を掛け、$\ddot{x} = J \ddot{q} + \dot{J}\dot{q}$ を用いて $\ddot{q}$ を消去し、さらに $\Lambda$ を掛けると（$\tau_{\mathrm{passive}}$ を制御則側で打ち消すか微小として整理すると）、タスク空間の運動方程式が得られる。

$$
\Lambda(q)\,\ddot{x} + \mu(q, \dot{q}) + p(q) = F_{\mathrm{ctrl}} + F_{\mathrm{ext}}
$$

ここで $c(q, \dot{q}) = C(q,\dot{q})\dot{q} + g(q)$ より、$\mu(q,\dot{q}) = \Lambda J M^{-1} C(q,\dot{q})\dot{q} - \Lambda \dot{J}\dot{q}$ は遠心力・コリオリ力および $\dot{J}\dot{q}$ に由来する速度依存項、$p(q) = \Lambda J M^{-1} g(q) = \bar{J}^{\top} g(q)$ はタスク空間の重力項である。また $\tau = J^{\top} F_{\mathrm{ctrl}} + N^{\top} \tau_{\mathrm{null}}$ に対し $J M^{-1} N^{\top} = 0$ なので、零空間のトルクはタスク加速度に干渉しない。

目標とする閉ループ応答を、誤差 $e = x - x_d$（外力 $F_{\mathrm{ext}} > 0$ で手先が $+x$ に変位する向き）を用いて 2 次系

$$
M_d\,\ddot{e} + D_d\,\dot{e} + K_d\,e = F_{\mathrm{ext}}
$$

に定める（$M_d, D_d, K_d$ はそれぞれ目標見かけ慣性・粘性・剛性行列）。これを実現する代表的な 2 通りの制御則を比べる。

**(a) 力センサなしの剛性制御（コンプライアンス制御）**

外力 $F_{\mathrm{ext}}$ を測らず、重力補償とタスク空間 PD のみを与える。

$$
\tau = g(q) + J^{\top}\bigl(K_d(x_d - x) - D_d \dot{x}\bigr) + N^{\top}(-D_n \dot{q})
$$

$\bar{J}^{\top} g(q) = p(q)$ よりタスク空間の重力は厳密に打ち消され、定常目標（$\dot{x}_d = \ddot{x}_d = 0$）かつ低速（$\mu \approx 0, \tau_{\mathrm{passive}} \approx 0$）のとき、閉ループは

$$
\Lambda(q)\,\ddot{e} + D_d\,\dot{e} + K_d\,e \approx F_{\mathrm{ext}}
$$

となる。定常状態（$\ddot{e} = \dot{e} = 0$）では $K_d e_{\mathrm{ss}} = F_{\mathrm{ext}}$ を満たすが、過渡時の **見かけの慣性は目標 $M_d$ ではなく姿勢依存の $\Lambda(q)$ のまま** であり、非対角項 $\Lambda_{xz}$ による $x$-$z$ 間の連成も残る。

**(b) 外力計測を用いた慣性整形付きインピーダンス制御（操作空間形式）**

操作空間制御（4 節）の $F_{\mathrm{ctrl}} = \Lambda(q)\,a + \mu(q, \dot{q}) + p(q) - F_{\mathrm{ext}}$ において、$a = \ddot{x}$ が目標閉ループを満たすように

$$
a = \ddot{x}_d + M_d^{-1}\bigl(F_{\mathrm{ext}} - D_d \dot{e} - K_d e\bigr)
$$

と選ぶ。これを代入して整理すると、

$$
F_{\mathrm{ctrl}} = \Lambda(q)\bigl(\ddot{x}_d - M_d^{-1}(D_d \dot{e} + K_d e)\bigr) + \mu(q, \dot{q}) + p(q) - \bigl(I - \Lambda(q)\,M_d^{-1}\bigr) F_{\mathrm{ext}}
$$

が得られ、閉ループは厳密に $M_d \ddot{e} + D_d \dot{e} + K_d e = F_{\mathrm{ext}}$ となる。$J^{\top} \Lambda J M^{-1} c + N^{\top} c = c$ の恒等式を用いれば、関節トルクは 4 節と同じ形で実装できる。

$$
\tau = J^{\top}\bigl(\Lambda(a - \dot{J}\dot{q}) - F_{\mathrm{ext}}\bigr) + N^{\top} M\bigl(K_n(q_0 - q) - D_n \dot{q}\bigr) + c(q,\dot{q}) - \tau_{\mathrm{passive}}
$$

ここで現れる **$\bigl(I - \Lambda(q) M_d^{-1}\bigr) F_{\mathrm{ext}}$** が慣性整形の核心である。

- $M_d = \Lambda(q)$（自然慣性をそのまま使う）とすれば $I - \Lambda M_d^{-1} = 0$ となり、力センサは不要になる。
- $M_d \ne \Lambda(q)$（たとえば等方的で対角な $M_d = m_d I_2$ を設定する）とするときだけ、固有慣性との差を埋めるために $F_{\mathrm{ext}}$ の計測が必要になる。

力センサを使わない（(a)）場合に失われるのは、**見かけの慣性 $M_d$ の指定** と **$\Lambda_{xz}$ 連成の除去**（さらに $g(q)$ のみの場合は高速運動時のコリオリ項 $\mu$ の補償）である。一方、(a) は外力フィードバックを含まないため受動的であり、高剛性壁への接触時でも 1 ステップ遅延による力振動が起きにくいという利点がある。

### 6.2 自由空間でのステップ外力応答

`05_impedance.py`（1 節）では、[`models/arm3.xml`](../models/arm3.xml) の `home` 姿勢で手先を目標 $x_d$ に保ちつつ、$t = 0$ から手先にステップ外力 $F_{\mathrm{ext}} = [5.0, 0.0]^{\top}\,\mathrm{N}$ を加える。MuJoCo の `data.xfrc_applied[body_id]` は世界座標系のレンチを **ボディ重心 `data.xipos[body_id]` まわり** に作用させるため（`data.xpos` ではない）、手先位置 $p_{\mathrm{tip}}$ に働く力を `xfrc_applied` に変換するモーメントは $(p_{\mathrm{tip}} - \text{xipos}) \times F_{\mathrm{ext}}$ とする（この変換で `qacc` が $J^{\top} F_{\mathrm{ext}}$ による値と一致する）。

目標パラメータを $M_d = 1.0\,I_2\,\mathrm{kg}$、$K_d = 100.0\,I_2\,\mathrm{N/m}$、$\zeta = 0.40$（$D_d = 8.00\,I_2\,\mathrm{N\cdot s/m}$）とすると、理想 2 次系の固有角振動数は $\omega_n = \sqrt{K_d / M_d} = 10.00\,\mathrm{rad/s}$、定常変位は $F/K_d = 0.05000\,\mathrm{m}$、オーバーシュートは $\exp(-\pi\zeta/\sqrt{1-\zeta^2}) = 25.38\%$ である。`home` 姿勢における自然慣性は

$$
\Lambda(q_{\mathrm{home}}) = \begin{bmatrix} 0.2224 & -0.2334 \\ -0.2334 & 0.8262 \end{bmatrix}\,\mathrm{kg}
$$

であり、実測結果は以下のとおりである。

| 制御則 | 定常変位 $x_{\mathrm{ss}}$ [m] | オーバーシュート | 解析解との RMS 差 [m] | 連成誤差 $\max |z - z_d|$ [m] |
| --- | ---: | ---: | ---: | ---: |
| 理論（目標 2 次系） | 0.05000 | 25.38% | — | 0 |
| (a) 剛性制御（力センサなし） | 0.050000 | 3.69% | $3.70 \times 10^{-3}$ | $5.85 \times 10^{-3}$ |
| (b) 慣性整形付きインピーダンス制御 | 0.050000 | 25.47% | $4.00 \times 10^{-5}$ | $1.34 \times 10^{-4}$ |

定常変位はどちらも $F/K_d = 0.050000\,\mathrm{m}$ に一致する。しかし過渡応答では、(b) がオーバーシュート 25.47%、解析解との RMS 差 $4.00 \times 10^{-5}\,\mathrm{m}$ で理論 2 次系に一致する一方、(a) は $\Lambda_{xx} \approx 0.22\,\mathrm{kg} < M_d$ により実効減衰比が高くなってオーバーシュートが 3.69% に減り、非対角項 $\Lambda_{xz} = -0.2334$ によって $z$ 方向にも最大 $5.85\,\mathrm{mm}$ の横揺れが生じる。

### 6.3 垂直壁への押し付けと軟拘束によるめり込み

次に [`models/arm3_wall.xml`](../models/arm3_wall.xml)（壁面 $x_w = 0.60\,\mathrm{m}$、手先球半径 $r = 0.02\,\mathrm{m}$ より接触開始面 $x_c = 0.58\,\mathrm{m}$、摩擦 $\mu = 0.3$）に対し、目標位置を壁の裏側 $\delta = 0.020\,\mathrm{m}$ の位置 $x_d = [0.60, z_0]^{\top}$ に置き、$K_d \in \{100, 300, 1000, 3000\}\,\mathrm{N/m}$ を掃引する（2 節）。

静的釣り合いでは、めり込み量を $p = -\mathrm{dist} > 0$ とすると手先位置は $x = x_c + p$ となるため、制御器が壁を押し込む力は

$$
F_n = K_d\,(\delta - p)
$$

である。一方、[03_contact](../03_contact/README.md#2-軟拘束モデルsolref-と-solimp02_soft_contactpy) の軟拘束モデルでは、既定の角錐摩擦錐（`cone="pyramidal"`）の 4 本の錐辺がそれぞれ $a_{\mathrm{ref}} = k(p)\,p$ と正則化 $R(p) = \frac{1 - d(p)}{d(p)} A_{\mathrm{diag}}$ を持つ。ここで $A_{\mathrm{diag}} = 2\mu^2(1+\mu^2)\,w_0$（$w_0 = \text{body\_invweight0}[\text{link3}, 0] = 0.6614$）、$k(p) = d(p)/(d_{\max}^2 \tau^2 \zeta^2)$ であり、静的釣り合い（$a_1 = 0, v = 0$）より接触側の実効剛性と釣り合いの式は

$$
F_n = 4\,\frac{d(p)\,k(p)}{\bigl(1 - d(p)\bigr)\,A_{\mathrm{diag}}}\,p = \frac{4\,d(p)^2}{\bigl(1 - d(p)\bigr)\,d_{\max}^2 \tau^2 \zeta^2 A_{\mathrm{diag}}}\,p = K_d\,(\delta - p)
$$

となる。つまり実効接触剛性は `solref` の $(\tau \zeta)^{-2}$ と `solimp` の $d(p)^2 / (1 - d(p))$ に比例し、押し付け力 $F_n$ が大きくなるほど、また `timeconst` $\tau$ が大きい（柔らかい壁）ほどめり込み $p$ が増え、$F_n = K_d(\delta - p)$ の分だけ目標押し込み量からの見かけの力が下がる。二分法で解いた予測値とシミュレーションの実測値は次のとおりである。

| $K_d$ [N/m] | `timeconst` $\tau$ [s] | 予測 $F_n$ [N] | 実測 $F_n$ [N] | 予測めり込み $p$ [mm] | 実測めり込み $p$ [mm] | 実効剛性 $F_n / p$ [kN/m] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.02 | 1.9997 | 2.0028 | 0.00289 | 0.00290 | 691.6 |
| 300 | 0.02 | 5.9974 | 5.9999 | 0.00867 | 0.00867 | 691.7 |
| 1000 | 0.02 | 19.9712 | 19.9697 | 0.02885 | 0.02884 | 692.3 |
| 3000 | 0.02 | 59.7432 | 59.7430 | 0.08561 | 0.08561 | 697.9 |
| 3000 | 0.10 | 57.1917 | 57.1917 | 0.93609 | 0.93609 | 61.1 |

全条件で 4〜5 桁の精度で理論と実測が一致した。$\tau = 0.02\,\mathrm{s}$ では実効接触剛性が約 $692\text{〜}698\,\mathrm{kN/m}$ と高いためめり込みは $0.086\,\mathrm{mm}$ にとどまるが、$\tau = 0.10\,\mathrm{s}$ の柔らかい壁では実効剛性が $61.1\,\mathrm{kN/m}$ に下がり、めり込みが $0.936\,\mathrm{mm}$ に増えて力も $60\,\mathrm{N}$ から $57.19\,\mathrm{N}$ へ低下する。なお、$p$ が `solimp` の幅 $w = 1\,\mathrm{mm}$ 未満のため $d(p)$ が $0.90 \to 0.95$ へ増加し、$\tau = 0.02\,\mathrm{s}$ 側でも $K_d$ に応じて実効剛性が $691.6 \to 697.9\,\mathrm{kN/m}$ へわずかに上がっている。また、慣性整形付き制御 (b) に平滑化外力フィードバック（$\alpha = 0.2$）を組み合わせて $K_d = 1000\,\mathrm{N/m}$ で壁に押し付けた結果は $F_n = 19.9385\,\mathrm{N}$、$p = 0.02880\,\mathrm{mm}$ であった。

応答の全体比較は `outputs/04_impedance.png` に保存される。

![壁押し付け時の剛性比較](../media/04_control/impedance_wall.gif)

同じ壁裏目標 $x_d$（赤丸）に対し、$K_d = 100\,\mathrm{N/m}$（左）は小さく優しい力（緑矢印）で押し付け、$K_d = 3000\,\mathrm{N/m}$（右）は約 30 倍の力で押し付ける（`04_control/make_gifs.py` で生成）。

## 7. 力制御とハイブリッド制御（`06_force_control.py`）

インピーダンス制御は位置誤差と剛性 $K_d$ を通じて間接的に力を決めるため、壁の位置が不確かな場合や摺動時に摩擦が働く場合は目標の力を正確に保てない。力を直接目標値 $F_d$ に一致させたいときは、明示的な **力制御** と **ハイブリッド位置・力制御** を用いる。

### 7.1 `mj_contactForce` の符号と計測タイミング

[03_contact](../03_contact/README.md#12-mjcontactmj_contactforceおよび力の釣り合い) で確認したとおり、`mj_contactForce(model, data, i, cf)` は接触座標系 $C_i$（`c.frame` の行 0 が `geom1` $\to$ `geom2` 向きの法線）で **`geom2` に働く力** を返す。世界座標系の力ベクトルは `c.frame.reshape(3, 3).T @ cf[:3]` で得られ、`geom1` が手先球 `tip_col`、`geom2` が `wall` ならこれがそのまま「手先が壁を押す力」となる（順序が逆なら符号を反転する）。

また 1 節の `mj_step1` / `mj_step2` の分割では、`efc_force` は `mj_step2` 内の拘束ソルバで初めて更新される。したがって、`mj_step2` の直後に `mj_contactForce` を読んで次ステップの制御則に渡す構成（実機の力センサの 1 ステップ遅延に相当）をとる。

### 7.2 Raibert–Craig ハイブリッド位置・力制御

垂直壁（法線 $x$、接線 $z$）に対して、接線位置制御軸を選ぶ選択行列 $S = \mathrm{diag}(0, 1)$ と法線力制御軸を選ぶ補空間 $I - S = \mathrm{diag}(1, 0)$ を導入する（Raibert & Craig 1981）。法線指令は PI 力フィードバックと速度ダンピング

$$
F_n = F_d + K_P (F_d - F_{\mathrm{meas}}) + K_I \int (F_d - F_{\mathrm{meas}})\,dt - D_v \dot{x}_n
$$

とし、接線方向には軌道 $z_d(t) = z_0 + A \sin(\omega t)$（$A = 0.03\,\mathrm{m}$、周期 $6\,\mathrm{s}$）に対する操作空間加速度指令 $a_z$ と計測摩擦力の補償を加え、零空間姿勢制御と合わせて $\tau$ を構成する。

ここで接触モデルの設定に注意が要る。同じハイブリッド制御（後述のゲイン）で、摩擦錐と壁の硬さ（`solref` の `timeconst`）を変えて摺動させると、$t \ge 1\,\mathrm{s}$ の法線力は次のようになった（`06_force_control.py` の 1 節）。

| `cone` | `timeconst` [s] | 法線力範囲 [N] | 法線力 0 のステップ数 |
| --- | ---: | ---: | ---: |
| `pyramidal` | 0.02 | 0.00〜14.63 | 115 |
| `pyramidal` | 0.10 | 0.00〜12.45 | 12 |
| `elliptic` | 0.02 | 0.00〜13.93 | 26 |
| `elliptic` | 0.10 | 9.91〜10.05 | 0 |

既定の `timeconst = 0.02` s では、どちらの摩擦錐でも手先が壁から離れる瞬間がある。壁が硬いほど力ループが振動しやすいことは 7.3 節で確かめる。角錐（`pyramidal`）では離脱がさらに多い。そこで 1 節の比較実験では `cone="elliptic"`、`solref=(0.10, 1.0)`（柔らかい壁）とし、純粋なインピーダンス制御（$K_d = 500\,\mathrm{N/m}$、壁位置誤差なしと $-5\,\mathrm{mm}$ 誤差）と比べた。

| 制御手法 | 平均法線力 [N] | 法線力範囲 [N] | 法線力 RMS 誤差 [N] | 接線位置 RMS 誤差 [mm] |
| --- | ---: | ---: | ---: | ---: |
| ハイブリッド制御（$S = \mathrm{diag}(0,1)$） | 10.000 | $[9.91, 10.05]$ | 0.014 | 0.185 |
| 純インピーダンス制御（壁誤差 0 mm） | 8.952 | $[8.33, 9.58]$ | 1.111 | 4.895 |
| 純インピーダンス制御（壁誤差 $-5$ mm） | 6.817 | $[6.24, 7.34]$ | 3.200 | 3.788 |

ハイブリッド制御は $F_d = 10\,\mathrm{N}$ に対する RMS 力誤差 $0.014\,\mathrm{N}$、接線追従誤差 $0.185\,\mathrm{mm}$ を達成する。一方、純インピーダンス制御では壁位置が正確でもめり込み $p$ の分だけ力が下がり（平均 $8.952\,\mathrm{N}$）、さらに摺動摩擦 $\mu F_n$ や姿勢変化に伴って力と $z$ 追従の両方が大きく乱れる。壁位置が $5\,\mathrm{mm}$ 手前（$-5\,\mathrm{mm}$）にずれると、力はさらに $6.817\,\mathrm{N}$ まで落ち込む。

![ハイブリッド制御とインピーダンス制御の壁面摺動比較](../media/04_control/force_control_slide.gif)

目標 $z_d(t)$（赤丸）に沿って壁をなぞるとき、ハイブリッド制御（左）は壁位置の誤差や摩擦の影響を抑えて一定の力 $10\,\mathrm{N}$（緑矢印）を保つが、純インピーダンス制御（右、壁誤差 $-5\,\mathrm{mm}$）は押し付け力が弱く変動する（`04_control/make_gifs.py` で生成）。

### 7.3 環境剛性と力ゲインの安定性限界

力制御ループの安定性を理解するため、法線方向の実効質量 $m_{\mathrm{eff}} = (J_n M^{-1} J_n^{\top})^{-1}$ がばね定数 $k_e$ の環境壁に接する 1 自由度モデル（$F_{\mathrm{meas}} = k_e x$）を考える。制御入力 $F_{\mathrm{cmd}} = F_d + K_P(F_d - k_e x) - D_v \dot{x}$ を代入すると、閉ループ運動方程式は

$$
m_{\mathrm{eff}} \ddot{x} + D_v \dot{x} + k_e(1 + K_P)\,x = (1 + K_P)\,F_d
$$

となり、閉ループの固有角振動数と減衰比は次で与えられる。

$$
\omega_{\mathrm{cl}} = \sqrt{\frac{(1 + K_P)\,k_e}{m_{\mathrm{eff}}}}, \qquad \zeta_{\mathrm{cl}} = \frac{D_v}{2\sqrt{m_{\mathrm{eff}}\,(1 + K_P)\,k_e}}
$$

この式が示す重要な性質は 2 つある。

1. **硬い環境ほど $K_P$ の上限が下がる**：環境剛性 $k_e$（`solref timeconst` $\tau$ に対し $k_e \propto 1/\tau^2$）または比例力ゲイン $K_P$ を大きくすると $\omega_{\mathrm{cl}}$ が上昇し、同時に $\zeta_{\mathrm{cl}}$ が低下する。離散時間制御（刻み幅 $\Delta t = 1\,\mathrm{ms}$・1 ステップ力計測遅延）では $\omega_{\mathrm{cl}}\Delta t$ の位相遅れが増し、また純粋な 1 ステップ遅延ループの離散固有値 $-K_P$ により $K_P \ge 1$ 付近で振動・跳ね返りを起こす。
2. **速度ダンピング $D_v$ が安定域を広げる**：$D_v$ を増やすと $\zeta_{\mathrm{cl}}$ が上がって高周波の接触振動を減衰できる（ただし $D_v$ は Python の `ctrl` 経由で陽的に積分されるため、過大な $D_v$ は離散減衰限界で再び不安定化する）。

`06_force_control.py`（2 節、`dampratio = 0.2`、`cone="elliptic"`、$t = 0.5\,\mathrm{s}$ で $F_d: 5 \to 10\,\mathrm{N}$ ステップ）で `timeconst` と $K_P$ を掃引したときの $t \ge 0.8\,\mathrm{s}$ の $\mathrm{std}(F_n)$ [N] は次のとおりである（$k_e(d_{\max})$ は $d = d_{\max}$ 時の公称環境剛性）。

**$D_v = 20\,\mathrm{N\cdot s/m}$ の場合**

| `timeconst` [s] | $k_e(d_{\max})$ [kN/m] | $K_P = 0.1$ | $K_P = 0.3$ | $K_P = 0.6$ | $K_P = 0.9$ | $K_P = 1.2$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 75.6 | 0.00 | 0.00 | 0.00 | 0.00 | 10.25 |
| 0.05 | 302.4 | 0.00 | 0.00 | 0.00 | 0.00 | 10.62 |
| 0.02 | 1889.9 | 2.82 | 2.93 | 3.61 | 10.33 | 10.88 |
| 0.01 | 7559.6 | 4.26 | 4.44 | 5.61 | 10.20 | 9.42 |

**$D_v = 60\,\mathrm{N\cdot s/m}$ の場合**

| `timeconst` [s] | $k_e(d_{\max})$ [kN/m] | $K_P = 0.1$ | $K_P = 0.3$ | $K_P = 0.6$ | $K_P = 0.9$ | $K_P = 1.2$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 75.6 | 0.00 | 0.00 | 0.00 | 0.00 | 10.98 |
| 0.05 | 302.4 | 0.00 | 0.00 | 0.00 | 0.00 | 10.68 |
| 0.02 | 1889.9 | 0.00 | 0.00 | 0.00 | 0.00 | 11.34 |
| 0.01 | 7559.6 | 4.21 | 4.35 | 5.47 | 10.32 | 10.04 |

$D_v = 20$ では `timeconst = 0.02 s`（既定の壁時定数）ですでに全 $K_P$ において持続振動（$\mathrm{std} = 2.82\text{〜}10.88\,\mathrm{N}$）が起きるが、速度ダンピングを $D_v = 60$ に増やすと `timeconst = 0.02 s` が $K_P = 0.9$ まで完全に安定化（$\mathrm{std} = 0.00\,\mathrm{N}$）する。一方、どの壁剛性でも $K_P = 1.2$ では 1 ステップ遅延による発振（$\mathrm{std} \approx 10\text{〜}11\,\mathrm{N}$）が生じる。

### 7.4 接触遷移：運動制御から力制御への切替え

実作業では自由空間から壁へ接近して接触する（3 節）。既定の [`models/arm3_wall.xml`](../models/arm3_wall.xml) で `home` から接近速度 $v_{\mathrm{app}} \in \{0.05, 0.20, 0.50\}\,\mathrm{m/s}$ の運動制御で壁へ近づき、$F_{\mathrm{meas}} > 0.1\,\mathrm{N}$ を検出した瞬間に $F_d = 10\,\mathrm{N}$ の力制御（$K_P = 0.10, K_I = 25, D_v = 30$）へ切り替えた結果は次のとおりである。

| 接近速度 $v_{\mathrm{app}}$ [m/s] | 接触時刻 [s] | 衝突直後の力 [N] | ピーク力 [N] | 定常力 [N] | 接触後の離脱ステップ数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.564 | 1.32 | 11.76 | 10.000 | 0 |
| 0.20 | 0.150 | 5.93 | 12.06 | 10.000 | 0 |
| 0.50 | 0.074 | 15.42 | 15.42 | 10.001 | 0 |

低速接近（$0.05\,\mathrm{m/s}$）では衝突時のスパイクは $1.32\,\mathrm{N}$ に抑えられ（最大値 $11.76\,\mathrm{N}$ は力制御切替え時の 10 N ステップ応答によるもの）、高速接近（$0.50\,\mathrm{m/s}$）では衝突時の減速衝撃が $15.42\,\mathrm{N}$ のピークとなる。いずれも切替え後は一度も壁から離れず（離脱 0 ステップ）$10.000\,\mathrm{N}$ へ収束した。比較・安定性・遷移のプロットは `outputs/04_force_control.png` に保存される。

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_pd_gravity.py` | PD、PD + 重力補償（`mj_rne`）、PD + `qfrc_bias` の比較と定常偏差の予測 |
| `02_computed_torque.py` | 計算トルク法の `mj_fullM` 版と `mj_inverse` 版、PD との追従誤差の比較 |
| `03_operational_space.py` | 操作空間制御（$\Lambda$、$\dot{J}\dot{q}$、零空間の姿勢制御） |
| `04_actuators.py` | `motor` + Python、`position`、`general`、`velocity` の比較、陰的積分、`gravcomp` |
| `05_impedance.py` | 剛性制御と慣性整形付きインピーダンス制御、自由空間ステップ応答と壁押し付け |
| `06_force_control.py` | ハイブリッド位置・力制御、壁剛性と $K_P$/$D_v$ の安定性掃引、接触遷移 |
| `make_gifs.py` | 本章のサンプルの挙動を `media/04_control/` に GIF 出力 |

## 参考資料

- MuJoCo Documentation, "Computation" (Actuation model, Integrators), https://mujoco.readthedocs.io/en/stable/computation/index.html
- MuJoCo Documentation, "XML Reference" (actuator, body/gravcomp), https://mujoco.readthedocs.io/en/stable/XMLreference.html
- MuJoCo Documentation, "API Reference" (`mj_step1`, `mj_step2`, `mj_inverse`, `mj_solveM`, `mj_rne`, `mj_contactForce`), https://mujoco.readthedocs.io/en/stable/APIreference/index.html
- O. Khatib, "A unified approach for motion and force control of robot manipulators: The operational space formulation," *IEEE Journal on Robotics and Automation*, vol. 3, no. 1, pp. 43–53, 1987.
- N. Hogan, "Impedance control: An approach to manipulation: Part I—Theory, Part II—Implementation, Part III—Applications," *ASME Journal of Dynamic Systems, Measurement, and Control*, vol. 107, no. 1, pp. 1–24, 1985.
- M. H. Raibert and J. J. Craig, "Hybrid position/force control of manipulators," *ASME Journal of Dynamic Systems, Measurement, and Control*, vol. 103, no. 2, pp. 126–133, 1981.
- B. Siciliano and L. Villani, *Robot Force Control*, Springer, 2000.
- L. Villani and J. De Schutter, "Force Control," in B. Siciliano and O. Khatib (eds.), *Springer Handbook of Robotics*, 2nd ed., Springer, pp. 195–220, 2016.
- B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer, 2009（8 章 運動制御、9 章 力制御）.
- K. M. Lynch, F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017（11 章 Robot Control）.
