# 04_control：シミュレーションを動かすための制御

02 章で確かめた運動方程式

$$
M(q)\,\ddot{q} + c(q, \dot{q}) = \tau + \tau_{\mathrm{passive}} + J_c^{\top} f_c
$$

を使い、後の章で使う制御の基礎をまとめる。05、06 章の並列シミュレーション、07 章の強化学習、08 章のエコシステムのサンプルは、ここで扱う制御則とアクチュエータの上に作られている。扱うのは次の 4 点である。

- 関節空間の PD 制御と重力補償（2 節）
- 制御則を Python に書くか、MuJoCo のアクチュエータとして MJCF に書くか（3 節）
- 制御周期とシミュレーションの刻み幅の関係（4 節）
- モデルを使う計算トルク法と、モデル誤差の影響（5 節）

最後に、PD + バイアス補償を配列演算で書き、`mujoco.batch` で多数のシミュレーションに同時に適用する（6 節、05 章への橋渡し）。

主に使うモデルは平面 3 リンクアーム [`models/arm3.xml`](../models/arm3.xml) である。$x$-$z$ 平面内で動き、関節軸はすべて $+y$、重力は $-z$ 向きである。各関節にトルク入力の `motor`（`gear="1"`、入力制限なし）と粘性 $b = 0.05$ の関節ダンパを持つ。刻み幅は $\Delta t = 1\,\mathrm{ms}$、積分器は `implicitfast` である。

数値はすべて、Intel Core i7-14700F、MuJoCo 4.1.0、Python 3.12 で実行した結果である。

## 1. 制御則に使う `mjData` の値はいつの状態か

制御則は $M(q)$ や $c(q,\dot{q})$ を `mjData` から読む。ここで注意が要る。`mj_step` は「現在の状態で `mj_forward` 相当の計算をしてから積分する」ので、`mj_step` から戻った時点の `qpos`, `qvel` は新しい状態だが、`qfrc_bias` や `M` は **積分前の状態** の値のままである。

そこで本章では、MuJoCo の `mj_step` を 2 つに分けた次の形を使う。

```python
mujoco.mj_step1(model, data)   # position and velocity stages for the current state
data.ctrl[:] = control_law(data)  # M, qfrc_bias, qfrc_passive are up to date here
mujoco.mj_step2(model, data)   # actuation, acceleration, integration
```

`mj_step1` は `qpos`, `qvel` だけで決まる量（運動学、$M$ とその分解、`qfrc_bias`、`qfrc_passive` など）を計算し、`mj_step2` は `ctrl` を使う残りの計算と積分を行う。この分割は RK4 では使えないため、`arm3.xml` の積分器は `implicitfast` にしている。

この扱いの差は数値に現れる。5 節の計算トルク法を、1 ステップ前の `qfrc_bias` を使う形（積分器 RK4）で実行すると、`mj_fullM` 版と `mj_inverse` 版のトルクの差は最大 $8 \times 10^{-7}$ であった。`mj_step1` の形にすると差は $7 \times 10^{-15}$ になり、機械精度で一致する。

6 節で使う `mujoco.batch` では、`step(stage=mjSTAGE_VEL)` が `mj_step1` と同じ役割を果たす。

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

## 3. アクチュエータと制御則の置き場所

### 3.1 MuJoCo のアクチュエータ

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

### 3.2 同じ制御則の 3 通りの実装

`02_actuators.py` は 1 自由度の振り子（`pendulum.xml` と同じ形状、慣性モーメント約 $1.001\ \mathrm{kg\,m^2}$、$\Delta t = 2\ \mathrm{ms}$）を、$k_p = 50$、$k_v = 10$、$q_d = 1$ で次の 3 通りに動かす。

- `motor` と Python の PD：`ctrl = kp * (q_d - q) - kv * qvel`
- `position` アクチュエータ：`ctrl = q_d`
- `general` アクチュエータで `position` と同じパラメータ：`ctrl = q_d`

| 積分器 | motor + PD と position の差 | position と general の差 |
| --- | --- | --- |
| `Euler` | $2.1 \times 10^{-17}$ | $0$ |
| `implicitfast` | $3.7 \times 10^{-3}$ | $0$ |

`position` と `general` はまったく同じ計算になる。`Euler` では Python 側の PD とも一致するが、`implicitfast` では差が出る。`implicitfast` はアクチュエータ力の速度に関する微分（ここでは $-k_v$）を陰的に積分するのに対し、Python で計算した `ctrl` は MuJoCo から見ればただの定数で、$\dot{q}$ への依存が見えないためである。

### 3.3 大きな速度ゲインでの安定性

速度ゲインを $k_v = 1500$ にすると差がはっきりする。陽的に積分した減衰項が安定である条件はおよそ $\Delta t\,k_v / I < 2$、すなわち $k_v < 1000$ である。

| 実装 | 結果 |
| --- | --- |
| motor + Python の PD、`Euler` | 発散（$\max |q| = 2.5 \times 10^{7}$） |
| position、`Euler` | 発散（$\max |q| = 1.1 \times 10^{4}$） |
| position、`implicitfast` | 安定。3 秒後に $q = 0.0942$ |

`implicitfast` での応答は、強い過減衰の 1 次遅れ $q \approx 1 - e^{-t k_p / k_v}$ の予測 $0.0952$（時定数 $k_v / k_p = 30\ \mathrm{s}$）とほぼ一致する。高い速度ゲインや硬いダンパを使うなら、制御則をアクチュエータとして MJCF に書き、陰的な積分器を使うのがよい。

### 3.4 速度アクチュエータと重力補償

`velocity` アクチュエータに `ctrl = 1` rad/s を与えると、重力のある振り子では最後の 1 秒の角速度が 0.125〜0.214 rad/s にとどまった。$k_v (1 - \dot{q})$ のトルクで重力トルク $m g l \sin q$（最大 $9.81\ \mathrm{N\,m}$）に抗するので、$k_v = 10$ では目標速度に届かない。

MJCF ではボディに `gravcomp="1"` を付けると、そのボディの重力を打ち消す力が `qfrc_gravcomp` として加わる（既定では受動力 `qfrc_passive` に含まれる）。これを付けると角速度は 1.000 rad/s になった。同様に `position` アクチュエータの定常偏差は

| `gravcomp` | 5 秒後の $q_d - q$ [rad] |
| --- | --- |
| 0 | $1.477 \times 10^{-1}$（予測値 $k_p e = m g l \sin(q_d - e)$ から $1.477 \times 10^{-1}$） |
| 1 | $1.6 \times 10^{-11}$ |

となり、2 節の Python 側での重力補償と同じ効果が MJCF だけで得られる。

### 3.5 どちらに置くか

| 観点 | MJCF のアクチュエータ | Python の制御則（`motor` + `ctrl`） |
| --- | --- | --- |
| 表せる制御則 | 関節ごとのアフィンな PD、速度制御、1 次遅れなど | 任意（計算トルク法、最適化、学習した方策など） |
| 積分 | 速度微分を陰的に扱える（`implicitfast`、`implicit`） | `ctrl` は 1 ステップの間一定。高ゲインで不安定になりやすい |
| 速度 | C で計算され、`mujoco.batch` や MJX でもそのまま並列化される | Python のループが律速になりやすい |
| 実機との対応 | サーボの内部ループ（位置・速度制御）を表すのに向く | 上位の制御器を表すのに向く |

実機のサーボが内部で位置・速度ループを持つなら、それは MJCF のアクチュエータとしてモデルに含め、上位の制御則（目標値の生成、計算トルク法）を Python に置くのが自然な分け方である。後の章のモデルもどちらかの形をとっている。

- 05〜07 章の cart-pole（[`models/cartpole.xml`](../models/cartpole.xml)）は `motor`（`gear="10"`、`ctrlrange="-1 1"`）で、計画器や方策が力を直接出す。`ctrllimited` のアクチュエータでは、範囲外の `ctrl` は MuJoCo が `ctrlrange` に切り詰める。
- 07 章の Go1、G1 は `position` アクチュエータで、方策は目標関節角を出し、PD の力は MuJoCo が刻みごとに計算する。この形をとる理由の一つを 4 節で見る。
- 08 章の MuJoCo Studio プラグインは `motor` と Python の PD + `qfrc_bias`（2 節の (c)）である。

## 4. 制御周期とシミュレーションの刻み幅

### 4.1 零次ホールドと間引き

方策や計画器は、シミュレーションの刻みより長い周期で動くことが多い。07 章の cart-pole は刻み幅 $10\,\mathrm{ms}$ に対して 2 ステップごと（$20\,\mathrm{ms}$）に行動を決め、Playground の Go1、G1 は `ctrl_dt = 0.02` s である。制御周期 $T = N \Delta t$ の間、`ctrl` は一定に保たれる（零次ホールド、frame skip）。

`03_control_rate.py` は arm3 の重力を MJCF の `gravcomp="1"`（3.4 節）で打ち消したうえで、目標軌道 $q_d(t) = q_{\mathrm{home}} + \delta + A\sin(\omega t)$（$\delta$、$A$ は 5 節と同じ、$\omega = (1, 1.5, 2)\ \mathrm{rad/s}$）を、同じゲインの PD で次の 2 通りに追従させる。

- **(a) python**：`motor` と Python の PD。$\tau = K_p (q_d - q) - K_v \dot{q}$ を制御時刻にだけ計算し、$N$ ステップ保持する
- **(b) position**：`position` アクチュエータ。制御時刻に更新するのは目標値 $q_d$ だけで、PD の力は MuJoCo が刻みごとに計算する

ゲインは $k_{p,j} = \omega_n^2 m_{jj}$、$k_{v,j} = 2\omega_n m_{jj}$（$\omega_n = 20\ \mathrm{rad/s}$、$m_{jj}$ は $M(q_{\mathrm{home}})$ の対角成分）とし、$k_p = (161.1, 32.4, 2.36)$、$k_v = (16.1, 3.24, 0.236)$ である。(b) は MjSpec でアクチュエータを `set_to_position(kp, kv)` に置き換えて作る。

### 4.2 結果

1 秒以降の関節誤差の RMS [rad] と、(a) を $q_{\mathrm{home}}$ まわりで線形化した離散系のスペクトル半径（4.3 節）は次のとおりである。

| 制御周期 $T$ [ms] | (a) python | (b) position | (a) のスペクトル半径 |
| ---: | --- | --- | ---: |
| 1 | $(0.035, 0.041, 0.107)$ | $(0.035, 0.041, 0.107)$ | 0.990 |
| 2 | $(0.035, 0.041, 0.107)$ | $(0.035, 0.041, 0.108)$ | 0.981 |
| 5 | $(0.035, 0.041, 0.107)$ | $(0.036, 0.042, 0.109)$ | 0.952 |
| 10 | $(0.048, 0.253, 1.167)$ | $(0.037, 0.043, 0.111)$ | 1.753 |
| 20 | 発散（$t = 0.37$ s） | $(0.038, 0.045, 0.115)$ | 4.788 |
| 30 | 発散（$t = 0.13$ s） | $(0.040, 0.047, 0.120)$ | 8.102 |
| 40 | 発散（$t = 0.14$ s） | $(0.042, 0.049, 0.124)$ | 11.695 |
| 60 | 発散（$t = 0.17$ s） | $(0.046, 0.053, 0.132)$ | 19.714 |

（「発散」は $|q|$ が $10\,\mathrm{rad}$ を超えた時刻。どちらも誤差の大部分は速度の目標値を与えない PD の追従遅れで、$T = 1\,\mathrm{ms}$ でも残る。）

(a) は $T = 5\,\mathrm{ms}$ までは (b) と同じだが、$10\,\mathrm{ms}$ で第 3 関節の誤差が $1\,\mathrm{rad}$ を超え、$20\,\mathrm{ms}$ 以上では発散する。(b) は $60\,\mathrm{ms}$ まで安定で、誤差の増え方は $1\,\mathrm{ms}$ に比べて 2〜3 割にとどまる。これは目標値が階段状になる分である。

### 4.3 なぜ (a) は 10 ms で不安定になるか

重力を打ち消した arm3 を $q_{\mathrm{home}}$ のまわりで $\ddot{q} = M^{-1}\tau$ と見なす。状態を $x = (q - q_d, \dot{q})$ とし、トルクを $T$ の間一定に保つと、離散時間の状態方程式は厳密に

$$
x^{+} = A_d x + B_d \tau, \qquad
A_d = \begin{pmatrix} I & T I \\ 0 & I \end{pmatrix}, \quad
B_d = \begin{pmatrix} \tfrac{1}{2} T^2 M^{-1} \\ T M^{-1} \end{pmatrix}
$$

となる。$\tau = -(K_p \;\; K_v)\,x$ を代入した $A_d - B_d (K_p \;\; K_v)$ の固有値の絶対値の最大値（スペクトル半径）が 1 を超えると不安定である。表の右端の列のとおり、$5\,\mathrm{ms}$ と $10\,\mathrm{ms}$ の間で 1 を超え、シミュレーションの結果と合う。

ゲインは対角成分 $m_{jj} = (0.403, 0.081, 0.0059)$ に合わせたが、他の関節が自由に動けるとき関節 $j$ が感じる慣性は $1 / (M^{-1})_{jj} = (0.167, 0.020, 0.0027)$ で、$m_{jj}$ の 1/2〜1/4 しかない。3.3 節の減衰項だけの目安 $T k_v / m < 2$ にこの値を入れると、$T = 10\,\mathrm{ms}$ で第 2 関節が $1.6$ となり、比例項と関節間の連成が加わると余裕がなくなる。

これに対し (b) では PD の力が刻みごとに新しい状態から計算され、`implicitfast` が $k_v$ を陰的に扱う（3.2 節）。学習した方策は $50\,\mathrm{Hz}$ 程度で目標関節角を出し、PD はシミュレーションの刻み（ここでは $1\,\mathrm{kHz}$）で回す、という 07 章の Go1、G1 の構成はこの性質を使っている。実機でもサーボアンプが内部で高速に PD を回すので、実機の構成にも近い。方策がトルクを直接出す場合は、系の速さに比べて制御周期を十分短く取る必要がある。

誤差の時系列は `outputs/04_control_rate.png` に保存される。

![制御周期 20 ms での Python の PD と位置アクチュエータの比較](../media/04_control/control_rate.gif)

制御周期 $20\,\mathrm{ms}$ で同じゲインを与えると、Python の PD（左）は発散し、位置アクチュエータ（右）は目標手先位置（赤丸）に追従する（`04_control/make_gifs.py` で生成）。

## 5. 計算トルク法

### 5.1 制御則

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

### 5.2 2 通りの実装

- **A（`mj_fullM`）**：`mj_fullM` で密な $M$ を作り、`M @ a_ref + qfrc_bias - qfrc_passive` を計算する。
- **B（`mj_inverse`）**：作業用の `MjData` に現在の `qpos`, `qvel` と `qacc = a_ref` を入れて `mj_inverse` を呼ぶ。02 章で見たとおり `qfrc_inverse` $= M\ddot{q} + c - \tau_{\mathrm{passive}} - J_c^{\top} f_c$ なので、受動力と拘束力の扱いまで含めて A と同じ値を返す。

`mj_inverse` は渡した `MjData` の多くのフィールドを書き換えるので、シミュレーション用の `MjData` とは別のものを使う。

### 5.3 結果

`04_computed_torque.py` では、`home` 姿勢から $q_d(t) = q_{\mathrm{home}} + \delta + A \sin(\omega t)$（$\delta = (0.1, -0.1, 0.1)$、$A = (0.5, 0.4, 0.6)$、$\omega = (2, 3, 4)\ \mathrm{rad/s}$）を追従させる。計算トルク法は $\omega_n = 20\ \mathrm{rad/s}$（$K_p = 400$、$K_d = 40$）とした。比較する PD + `qfrc_bias` には、閉ループの帯域をそろえるため $K_p$, $K_d$ に $\mathrm{diag}(M(q_{\mathrm{home}}))$ を掛けたゲインを使う。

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

### 5.4 モデル誤差の影響

計算トルク法は $M$ と $c$ を使うので、モデルが実機と違えば $\ddot{q} = a_{\mathrm{ref}}$ は成り立たない。`04_computed_torque.py` の最後では、制御則が使うモデルのリンク質量と慣性テンソルをすべて $s$ 倍し（`body_mass`、`body_inertia` を書き換えた別の `MjModel` で `mj_inverse` を呼ぶ）、真のアームを 5.3 節と同じ目標軌道で動かす。PD + バイアス補償も $c$ を誤ったモデルから取る（ゲインは真のモデルの $\mathrm{diag}(M(q_{\mathrm{home}}))$ に合わせたまま）。

1 秒以降の RMS 誤差 [rad] は次のとおりである。

| $s$ | 計算トルク法 | PD + `qfrc_bias` |
| ---: | --- | --- |
| 0.5 | $(5.8, 6.7, 6.0) \times 10^{-2}$ | $(2.2, 3.1, 4.2) \times 10^{-2}$ |
| 0.8 | $(1.4, 1.5, 1.4) \times 10^{-2}$ | $(0.87, 1.2, 3.8) \times 10^{-2}$ |
| 1.0 | $(6.8, 10.0, 7.4) \times 10^{-5}$ | $(0.28, 0.50, 4.1) \times 10^{-2}$ |
| 1.25 | $(1.1, 1.2, 1.1) \times 10^{-2}$ | $(1.3, 1.9, 5.1) \times 10^{-2}$ |
| 2.0 | $(2.7, 2.8, 2.7) \times 10^{-2}$ | $(4.7, 7.2, 12.0) \times 10^{-2}$ |

計算トルク法の誤差は、質量を 2 割違えるだけで $10^{-4}$ から $10^{-2}$ へ 2 桁増え、半分に見積もると PD + バイアス補償より悪くなる。$M$ と $c$ はどちらも質量に比例するので、誤ったモデルで計算したトルクは $\tau = s\,(M a_{\mathrm{ref}} + c) - \tau_{\mathrm{passive}}$ となる（関節ダンパの受動力は質量によらないので正しく打ち消される）。これを運動方程式に代入すると

$$
\ddot{q} = s\,a_{\mathrm{ref}} - (1 - s)\,M^{-1} c
$$

で、誤差のゲインとフィードフォワードが実質 $s$ 倍になるうえ、重力などの $(1 - s)$ 倍が補償されずに残る。

精密な追従ほどモデルの正確さに依存する。05 章のドメインランダム化と 07 章の頑健性の評価はモデル誤差があることを前提に計画や方策を作る方法、08 章の `mujoco.sysid` はモデルのパラメータを計測から合わせる方法である。

## 6. 制御則を配列で書く（05 章への橋渡し）

2 節の (c) PD + バイアス補償は要素ごとの演算だけでできているので、同じ 1 行が 1 つのシミュレーション（形状 `(nv,)`）にも `nsim` 個（形状 `(nsim, nv)`）にもそのまま使える。

```python
def pd_bias(q_d, qpos, qvel, bias):
    return KP * (q_d - qpos) - KD * qvel + bias
```

`05_batch_pd_gravity.py` は arm3 を 64 個用意し、それぞれ $q_{\mathrm{home}} + U(-0.5, 0.5)$ の別の目標 $q_d$ へ動かす（$K_p$、$K_d$ は 2 節と同じ）。`mujoco.batch.Batch` の `bind` で得た `(nsim, ...)` 形状の配列に上の関数を適用し、`step` で全シミュレーションを 1 ステップ進める。API の詳細は 05 章で扱う。

```python
ctrl[:] = pd_bias(q_d, qpos, qvel, bias)   # bias = sims.bind("qfrc_bias")
sims.step(nstep=1, stage=mujoco.mjtStage.mjSTAGE_VEL)
```

`step` から戻った時点の派生量（`qfrc_bias` など）は、`mj_step` と同じく最後のサブステップの前の状態の値である。`stage=mjSTAGE_VEL` を渡すと新しい状態で位置・速度段の計算をしてから戻るので、`mj_step1` の後と同じく現在の状態の `qfrc_bias` が得られる（1 節）。

| 項目 | 値 |
| --- | --- |
| 3 秒後の $\max |q_d - q|$（64 個すべて） | $1.5 \times 10^{-8}$ rad |
| `stage=mjSTAGE_VEL` と、1 個ずつの `mj_step1` / `mj_step2` ループとの差（全ステップの最大） | $0$（ビット単位で一致） |
| `stage` なし（1 ステップ古い `qfrc_bias`）と同じループとの差 | $2.3 \times 10^{-4}$ rad |
| 実行時間：64 個の `MjData` を Python で順に回す / `mujoco.batch` | 0.64 s / 0.07〜0.09 s（3 回の実行で 7〜9 倍） |

制御則を配列で書いておけば、そのまま 05 章の並列シミュレーションや 07 章のベクトル化した環境で使える。

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_pd_gravity.py` | PD、PD + 重力補償（`mj_rne`）、PD + `qfrc_bias` の比較と定常偏差の予測 |
| `02_actuators.py` | `motor` + Python、`position`、`general`、`velocity` の比較、陰的積分、`gravcomp` |
| `03_control_rate.py` | 制御周期を変えたときの Python の PD と `position` アクチュエータ、零次ホールドの安定性解析 |
| `04_computed_torque.py` | 計算トルク法の `mj_fullM` 版と `mj_inverse` 版、PD との追従誤差の比較、モデル誤差の影響 |
| `05_batch_pd_gravity.py` | PD + バイアス補償を配列で書き、`mujoco.batch` で 64 個のアームに適用 |
| `make_gifs.py` | 本章のサンプルの挙動を `media/04_control/` に GIF 出力 |

## 参考資料

- MuJoCo Documentation, "Computation" (Actuation model, Integrators), https://mujoco.readthedocs.io/en/stable/computation/index.html
- MuJoCo Documentation, "XML Reference" (actuator, body/gravcomp), https://mujoco.readthedocs.io/en/stable/XMLreference.html
- MuJoCo Documentation, "API Reference" (`mj_step1`, `mj_step2`, `mj_inverse`, `mj_rne`), https://mujoco.readthedocs.io/en/stable/APIreference/index.html
- MuJoCo Documentation, "Python Bindings" (`mujoco.batch`), https://mujoco.readthedocs.io/en/stable/python.html#batch
- B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer, 2009（8 章 運動制御）.
- K. M. Lynch, F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017（11 章 Robot Control）.
- G. F. Franklin, J. D. Powell, M. L. Workman, *Digital Control of Dynamic Systems*, 3rd ed., Addison-Wesley, 1998（零次ホールドによる離散化）.
