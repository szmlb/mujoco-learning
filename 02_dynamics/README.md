# 02_dynamics：運動方程式とヤコビアン

## 1. MuJoCo が解く運動方程式

MuJoCo は一般化座標で次の運動方程式を解く。

$$
M(q)\,\ddot{q} + c(q, \dot{q}) = \tau_{\mathrm{act}} + \tau_{\mathrm{passive}} + \tau_{\mathrm{applied}} + J_c^{\top} f_c
$$

各項と `mjData` のフィールドの対応は次のとおりである。

| 記号 | 意味 | フィールド |
| --- | --- | --- |
| $M(q)$ | 慣性行列 | `M`（疎形式。`mj_fullM(m, d, dst)` で密行列に展開） |
| $c(q,\dot{q})$ | 重力・コリオリ力・遠心力（バイアス力） | `qfrc_bias` |
| $\tau_{\mathrm{act}}$ | アクチュエータ力 | `qfrc_actuator` |
| $\tau_{\mathrm{passive}}$ | ばね・ダンパ・流体力など | `qfrc_passive` |
| $\tau_{\mathrm{applied}}$ | ユーザが直接与える力 | `qfrc_applied`（デカルト空間なら `xfrc_applied`） |
| $J_c^{\top} f_c$ | 接触・関節限界などの拘束力 | `qfrc_constraint` |
| $\ddot{q}$ | 一般化加速度 | `qacc` |

MuJoCo 3.10.0 で `mj_fullM` の引数が `(m, d, dst)` に変わり、3.11.0 で旧来の `mjData.qM` が削除されて CSR 形式の `mjData.M` に一本化された。古い資料のコードはそのままでは動かないことがある。

## 2. 解析解との照合

棒の先に質量 $m$、半径 $r$ の球が付いた単振り子（棒の長さ $l$）では、平行軸の定理より

$$
M = m l^2 + \frac{2}{5} m r^2, \qquad c = m g l \sin\theta
$$

となる。ヒンジ軸は $+y$、球は $-z$ 方向に垂れており、角度 $\theta$ のとき球の位置は ${}^W p_{\mathrm{bob}} = (-l\sin\theta,\ 0,\ -l\cos\theta)$ である。重力によるトルクは $-m g l \sin\theta$ であり、バイアス力はその符号を反転したものになる。`01_equation_of_motion.py` はこの値と MuJoCo の計算結果が一致することを確かめる。

さらに台車と振り子について、$M\ddot{q} + c$ と右辺の力の和が機械精度（$10^{-16}$ 程度）で一致することを確認する。

![MuJoCo と解析解の単振り子の比較](../media/02_dynamics/pendulum_analytic.gif)

`01_equation_of_motion.py` と同じ単振り子の運動について、MuJoCo と解析的な運動方程式の数値積分を並べて比較している（`02_dynamics/make_gifs.py` で生成）。

## 3. 逆動力学

`mj_inverse` は、与えた $\ddot{q}$ を実現するのに必要な力

$$
\tau_{\mathrm{inv}} = M(q)\,\ddot{q} + c(q,\dot{q}) - \tau_{\mathrm{passive}} - J_c^{\top} f_c
$$

を `qfrc_inverse` に返す。順動力学で得た `qacc` を入れると、アクチュエータ力 `qfrc_actuator` が復元される。計算トルク法（03 章）の基礎になる。

## 4. ヤコビアン

世界座標系 $W$ から見たサイト $E$ の並進速度と角速度は、ヤコビアンを用いて

$$
{}^W v_E = {}^W J_{E,p}(q)\,\dot{q}, \qquad {}^W \omega_E = {}^W J_{E,r}(q)\,\dot{q}
$$

と書ける。`mj_jacSite` は ${}^W J_{E,p}$ と ${}^W J_{E,r}$ を返す。呼ぶ前に `mj_kinematics` と `mj_comPos`（または `mj_forward`）が必要である。

`02_jacobian.py` は、振り子先端のサイトについて、中心差分

$$
{}^W J_{E,p}[:, i] \approx \frac{{}^W p_E(q + \varepsilon e_i) - {}^W p_E(q - \varepsilon e_i)}{2\varepsilon}
$$

と比較し、誤差が $10^{-10}$ 程度であることを確認する。自由関節や球関節を含む場合は `qpos` が四元数を含むため、単純に $e_i$ を足すのではなく `mj_integratePos` で接空間方向に摂動させる必要がある。

![ヤコビアンで計算した先端サイト速度の可視化](../media/02_dynamics/jacobian_velocity.gif)

`mj_jacSite` で得た並進ヤコビアンから計算した振り子先端の速度ベクトル ${}^W v_E = {}^W J_{E,p}\,\dot{q}$ を緑の矢印で表示している（`02_dynamics/make_gifs.py` で生成）。

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_equation_of_motion.py` | 慣性行列とバイアス力の解析解との照合、力の釣り合い、`mj_inverse` |
| `02_jacobian.py` | `mj_jacSite` と有限差分の比較 |
| `make_gifs.py` | 本章のサンプルの挙動を `media/02_dynamics/` に GIF 出力 |
