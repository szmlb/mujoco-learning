# 08_contact：接触のモデルとパラメータ設定

本章は、MuJoCo が接触をどのように検出し、数理モデル化して解くか、そしてその理解に基づいて接触パラメータをどう設定するかを扱う。なお、本章は 03〜07 章を待たずに **[02_dynamics](../02_dynamics/) を読み終えた直後から読むことができる**。

接触は MuJoCo で最も重要でありながら、最も誤解されやすい部分である。硬い剛体同士の非貫通条件を厳密な相補性問題（LCP）として解くエンジンとは異なり、MuJoCo はすべての接触・関節限界・等式拘束を **軟拘束（soft constraint）** として扱い、インピーダンス $d(r)$ と参照加速度 $a_{\mathrm{ref}}$ で正則化された凸最適化問題を解く。そのため、「`timeconst` を小さくしたのに沈み込みが消えない」「斜面で静止摩擦角より緩いのに箱がゆっくり滑る」「反発係数を直接指定するパラメータがない」といった現象が起きる。

数値はすべて、Intel Core i7-14700F、MuJoCo 4.1.0、Python 3.12 で実行した結果である。

---

## 準備：拘束ヤコビアン・接触座標系・軟拘束とは何か

02 章で扱った運動方程式を再掲する。

$$
M(q)\,\ddot{q} + c(q, \dot{q}) = \tau + \tau_{\mathrm{passive}} + \tau_{\mathrm{applied}} + J_c^{\top} f_c
$$

ここで $f_c$ は拘束力（接触力・関節限界力など）、$J_c(q)$ は **拘束ヤコビアン**（`efc_J`）である。サイトヤコビアン ${}^W J_{E,p}$ が一般化速度 $\dot{q}$ を世界座標系の手先速度 ${}^W v_E$ に写すのと同様に、拘束ヤコビアン $J_c$ は $\dot{q}$ を **各接触の局所座標系（接触座標系）での相対速度** $v_c = J_c \dot{q}$ に写す。仮想仕事の原理より、その転置 $J_c^{\top} f_c$ が拘束力を一般化力へと変換する。

接触 $i$ の **接触座標系** $C_i$（`mjContact.frame`）は、幾何形状 `geom1` と `geom2` の接触点 `pos` を原点とし、第 1 軸（行 0）が **`geom1` から `geom2` へ向かう法線方向** $n$、第 2・第 3 軸（行 1・2）が接線方向 $t_1, t_2$ となる正規直交基底である（MuJoCo の多くの回転行列とは異なり、`mjContact.frame` は行方向に基底ベクトルが並ぶ転置形式で格納される）。

「**軟拘束（soft constraint）**」とは、非貫通条件 $r \ge 0$ を無限大の硬さで課す代わりに、接触面に仮想的なばね・ダンパ（剛性 $k$・粘性 $b$）と、力の出しやすさを表す無次元パラメータである **インピーダンス** $d \in (0, 1)$ を持たせる定式化である。$d < 1$ を許すことで、過剰拘束や同時衝突でも解が常に一意に定まり、数値的に安定な凸計画問題となる。

---

## 1. 衝突検出と接触データの構造（`01_collision_detection.py`）

### 1.1 衝突フィルタリング

MuJoCo の衝突検出は、広域探索（broadphase）のあとに各ジオメトリ対 $(g_1, g_2)$ を次の優先順位でフィルタリングする。

1. **ビットマスク判定（`contype` と `conaffinity`）**：各ジオメトリは 32 bit 整数の `contype` と `conaffinity`（既定値はいずれも `1`）を持つ。次のいずれかが非ゼロのときのみ衝突候補となる。
   $$
   (\mathrm{contype}_1 \mathbin{\&} \mathrm{conaffinity}_2) \ne 0 \quad \text{または} \quad (\mathrm{contype}_2 \mathbin{\&} \mathrm{conaffinity}_1) \ne 0
   $$
   片方向だけ一致していれば衝突するため、無効化したい場合は双方の `contype`/`conaffinity` の組で条件が偽になるように設定する。
2. **親子ボディ除外**：キネマティックツリー上で直接の親と子の関係にあるボディに属するジオメトリ同士は、既定で衝突しない。
3. **`<exclude>` 要素**：`<contact><exclude body1="..." body2="..."/></contact>` は、指定した 2 ボディ間の全ジオメトリ対を除外する。
4. **明示的な `<pair>` 要素**：`<contact><pair geom1="..." geom2="..."/></contact>` は、上記のビットマスク・親子除外・`<exclude>` のすべてを上書きして、そのジオメトリ対の衝突判定を有効化する。

`01_collision_detection.py`（1 節）では、床 `floor` `(1,1)` に対し、親球 `g_parent` `(1,1)`、子球 `g_child` `(1,1)`、別ビット球 `g_disjoint` `(2,2)`、片方向一致球 `g_oneway` `(2,1)` を配置して確認した。

| 設定 | `ncon` | 検出された接触ペア |
| --- | --- | --- |
| 既定（ビットマスク + 親子除外） | 3 | `floor-g_parent`, `floor-g_child`, `floor-g_oneway` |
| `<pair>` で `g_parent`-`g_child` を追加 | 4 | 上記 + `g_parent-g_child`（親子除外を上書き） |
| `<pair>` で `floor`-`g_disjoint` を追加 | 4 | 上記 + `floor-g_disjoint`（ビットマスクを上書き） |
| `<exclude>` で `world`-`parent` を除外 | 2 | `floor-g_child`, `floor-g_oneway` |
| `<exclude>` + `<pair floor, g_parent>` | 3 | `<pair>` が `<exclude>` に勝つ |

### 1.2 `mjContact`、`mj_contactForce`、および力の釣り合い

検出された接触は `data.contact[:data.ncon]` に格納される。主要なフィールドは次のとおりである。

- `geom1`, `geom2`：接触する 2 つのジオメトリ ID。
- `dist`：表面間の符号付き距離 $[\mathrm{m}]$（離れていると正、めり込むと負）。
- `pos`：世界座標系での接触点位置 ${}^W p_C$。
- `frame`：3×3 の接触座標系（`frame.reshape(3, 3)[0]` が `geom1` → `geom2` 向きの法線）。
- `dim`：接触の次元 `condim`（1, 3, 4, 6）。
- `efc_address`：拘束配列 `data.efc_*` 内の開始インデックス（非活性接触では `-1`）。

`data.efc_force` はソルバが計算した拘束力そのものであるが、既定の **角錐摩擦錐（`cone="pyramidal"`）** では $f_c$ が摩擦錐の辺に沿った非直交成分（`dim=3` なら 4 成分）に分解されるため、そのままでは法線力・接線力を読みにくい。`mj_contactForce(model, data, i, result)` を呼ぶと、接触座標系 $C_i$ における 6 次元の力・モーメント $[f_n, f_{t1}, f_{t2}, \tau_n, \tau_{t1}, \tau_{t2}]^{\top}$ に変換して返してくれる（`cone="elliptic"` では `efc_force` のスライスがそのまま $[f_n, f_{t1}, f_{t2}, \dots]$ になる）。

床上に静止させた球（質量 $1.5\,\mathrm{kg}$、$mg = 14.715\,\mathrm{N}$）と箱（質量 $2.0\,\mathrm{kg}$、$mg = 19.620\,\mathrm{N}$）を 2 秒間静止させた結果（2 節）は次のとおりである。

- 球は **1 点** で接触し、法線力の和は $14.715000\,\mathrm{N} = mg$、`pyramidal` 時 `efc_force = [3.6787, 3.6787, 3.6787, 3.6787]`（和が $14.7150\,\mathrm{N}$）、`elliptic` 時 `efc_force = [14.715, 0, 0]` である。
- 箱は底面四隅の **4 点** で接触し、各隅が $4.905\,\mathrm{N}$ を負担して合計 $19.620000\,\mathrm{N} = mg$ に一致する。

### 1.3 `margin` と `gap`（MuJoCo 4.1.0 の仕様）

`margin` と `gap` は接触の検出距離と力の発生距離を分けて制御するパラメータである。MuJoCo 3.9.0 以降（本環境 4.1.0 を含む）では、次の仕様に改められている。3.8 以前の「`dist < margin` で検出し `dist < margin - gap` で力を発生」という仕様とは異なり、`margin` は表面の幾何的な膨張、`gap` はその外側の検出用の余白という意味になった（3.9.0 の changelog は、旧モデルの移行に `margin_new = margin_old - gap_old`、`gap_new = gap_old` を示している。既定値 `margin = gap = 0` なら挙動は変わらない）。

- **接触の検出（`mjData.contact` への登録）**：$\mathrm{dist} < \mathrm{margin} + \mathrm{gap}$
- **拘束力の発生（`efc_address >= 0`）**：$\mathrm{dist} < \mathrm{includemargin} = \mathrm{margin}$

ここで 2 ジオメトリの `margin` と `gap` は、それぞれ両者の **和**（$\mathrm{margin}_1 + \mathrm{margin}_2$、$\mathrm{gap}_1 + \mathrm{gap}_2$）が用いられる。$\mathrm{margin} \le \mathrm{dist} < \mathrm{margin} + \mathrm{gap}$ の帯域にある接触は、`data.contact` には登録されるが `efc_address = -1` の **非活性接触（inactive contact）** となり、反発力は一切発生しない（吸着アクチュエータ `adhesion` などが利用する）。

床に `margin="0.01"`、`gap="0.005"` を設定して半径 $0.1\,\mathrm{m}$ の球を近づけた結果（3 節）は次のとおりである。

| 球中心高さ $z$ [m] | 表面距離 `dist` [m] | `ncon` | `nefc` | `efc_address` | `includemargin` [m] | 法線力 [N] |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1160 | $+0.0160$ | 0 | 0 | - | - | 0.0000 |
| 0.1140 | $+0.0140$ | 1 | 0 | -1 | 0.0100 | 0.0000 |
| 0.1110 | $+0.0110$ | 1 | 0 | -1 | 0.0100 | 0.0000 |
| 0.1090 | $+0.0090$ | 1 | 1 | 0 | 0.0100 | 11.8195 |
| 0.1050 | $+0.0050$ | 1 | 1 | 0 | 0.0100 | 21.8195 |
| 0.1000 | $+0.0000$ | 1 | 1 | 0 | 0.0100 | 34.3195 |

通常の剛体接触で「隙間を空けて浮かせたい」意図がない限り、`margin="0"` のままにする（`margin > 0` を単独で入れると表面が離れていても物体が浮く）。

---

## 2. 軟拘束モデル：`solref` と `solimp`（`02_soft_contact.py`）

### 2.1 拘束空間の運動方程式と軟拘束の導出

摩擦のない法線方向のみの接触（`condim=1`、1 行の拘束）を考える。拘束がないときの法線加速度（**無拘束加速度**）を $a_0 = J_n M^{-1}(\tau + \tau_{\mathrm{passive}} + \tau_{\mathrm{applied}} - c) + \dot{J}_n \dot{q}$、拘束力 $f_n \ge 0$ が働いたあとの **実現加速度** を $a_1 = J_n \ddot{q} + \dot{J}_n \dot{q}$ とすると、

$$
a_1 = a_0 + A f_n, \qquad A = J_n M^{-1} J_n^{\top} > 0
$$

である（球と平面の法線では $A = 1/m$）。硬い拘束であれば「めり込みをちょうど打ち消す参照加速度 $a_{\mathrm{ref}}$」に対して $a_1 = a_{\mathrm{ref}}$ を解くが、MuJoCo はガウスの最小拘束原理を正則化し、**インピーダンス** $d(r) \in (0, 1)$ から決まる正則化項 $R = \frac{1 - d(r)}{d(r)} A$ を用いて次式を解く（$f_n \ge 0$ の片側拘束）。

$$
a_1 - a_{\mathrm{ref}} + R f_n = 0 \qquad (\text{活性時 } f_n > 0)
$$

ここに $R f_n = \frac{1 - d(r)}{d(r)}(a_1 - a_0)$ を代入し、両辺に $d(r)$ を掛けて整理すると次を得る。

$$
d(r)\,a_1 + \bigl(1 - d(r)\bigr)(a_1 - a_0) = d(r)\,a_{\mathrm{ref}}
\iff a_1 - d(r)\,a_{\mathrm{ref}} = \bigl(1 - d(r)\bigr)\,a_0
$$

MuJoCo は目標とする参照加速度 $a_{\mathrm{ref}}$（`efc_aref`）を、拘束違反量 $r$（接触では $r = \mathrm{dist} - \mathrm{includemargin} < 0$）と拘束速度 $v$（接触点での法線相対速度）の仮想ばね・ダンパとして次で定義する。

$$
a_{\mathrm{ref}} = -b\,v - k(r)\,r
$$

これを上の式へ代入すると、MuJoCo の軟拘束の基本関係式が導かれる。

$$
a_1 + d(r)\bigl(b\,v + k(r)\,r\bigr) = \bigl(1 - d(r)\bigr)\,a_0
$$

この式は直感的に読める。$d \to 1$ の極限では $(1 - d) a_0 \to 0$ かつ $R \to 0$ となり、拘束空間の誤差ダイナミクス $\ddot{r} + b \dot{r} + k r = 0$ に厳密に従う。逆に $d \to 0$ では $a_1 \to a_0$ となり、拘束はほとんど力を出さず無拘束の運動に近づく。

### 2.2 インピーダンス関数 $d(r)$（`solimp`）

`solimp` は 5 つの数値 $\text{solimp} = (d_{\min}, d_{\max}, w, m_{\mathrm{id}}, p)$ で位置依存のインピーダンス $d(r)$ を与える。既定値は `(0.9, 0.95, 0.001, 0.5, 2)` である。違反量の絶対値 $\delta = |r| \ge 0$ を幅 $w$ で正規化した $x = \mathrm{clip}(\delta / w, 0, 1)$ に対し、区分べき乗関数で補間する（$w \le 0$ のときは中点値 $\frac{d_{\min}+d_{\max}}{2}$）。

$$
y(x) = \begin{cases}
x & (p = 1) \\
\dfrac{x^p}{m_{\mathrm{id}}^{p - 1}} & (0 \le x \le m_{\mathrm{id}},\ p > 1) \\
1 - \dfrac{(1 - x)^p}{(1 - m_{\mathrm{id}})^{p - 1}} & (m_{\mathrm{id}} < x \le 1,\ p > 1)
\end{cases}
\qquad
d(r) = d_{\min} + y(x)\,(d_{\max} - d_{\min})
$$

したがって接触直後（$\delta = 0$）は $d = d_{\min}$、深さ $w$ 以上めり込むと $d = d_{\max}$ に飽和する。$d_{\min}$ を小さくし $w$ を大きくとると、表面が柔らかいクッションのような接触になる。

### 2.3 剛性 $k$ と減衰 $b$（`solref`）

`solref`（既定値 `(0.02, 1)`）には正値形式と負値形式の 2 通りがある。

1. **正値形式 `(timeconst, dampratio)`**（時定数 $\tau > 0$、減衰比 $\zeta > 0$）：
   $$
   b = \frac{2}{d_{\max}\,\tau}, \qquad k(r) = \frac{d(r)}{d_{\max}^2\,\tau^2\,\zeta^2}
   $$
   $d(r) = d_{\max}$ で定常なら、基本式の $d(r) b = 2 / \tau$、$d(r) k = 1 / (\tau^2 \zeta^2)$ となり、固有角振動数 $\omega_n = \frac{1}{\tau \zeta}$、減衰比 $\zeta$ の 2 次系に一致する（なお `mjData.efc_KBIP[:, 0]` には $d(r)$ を掛ける前の $k_0 = \frac{1}{d_{\max}^2 \tau^2 \zeta^2}$ が格納され、`efc_KBIP[:, 1]` に $b$、`efc_KBIP[:, 2]` に $d(r)$ が格納される）。
2. **負値形式 `(-stiffness, -damping)`**（$\tilde{k} > 0, \tilde{b} \ge 0$）：
   $$
   b = \frac{\tilde{b}}{d_{\max}}, \qquad k(r) = \frac{d(r)\,\tilde{k}}{d_{\max}^2}
   $$
   正値形式では $\zeta \to 0$ にすると $k \propto 1/\zeta^2$ が発散して積分が不安定になるが、負値形式では剛性と減衰を独立に指定できるため、低減衰の弾性衝突やシステム同定（07 章）に適する。

`02_soft_contact.py`（1 節）では、$r = -0.0005\,\mathrm{m}$、$v = -1.0\,\mathrm{m/s}$ の瞬間の `mjData` と上記理論式を比較し、$d(r) = 0.92500000$、$b = 105.26315789$、$k_0 = 2770.08310249$、$a_{\mathrm{ref}} = 106.54432133$、$R = 0.08108108$ がすべて一致し、$a_1 + d(bv + kr)$ と $(1 - d)a_0 = -0.73575$ の差が $1.05 \times 10^{-14}$ であることを確認した。

### 2.4 検証 1：静的平衡でのめり込み量

平面上に静止した質量 $1\,\mathrm{kg}$ の球（`condim=1`）を考える。定常状態では $v = 0$、$a_1 = 0$、法線方向の無拘束加速度は $a_0 = -g$ である。これを基本式に代入すると、静的めり込み $\delta = -r > 0$ を決める方程式が得られる。

$$
d(\delta)\,k(\delta)\,r = -(1 - d(\delta))\,g
\iff \frac{d(\delta)^2}{d_{\max}^2\,\tau^2\,\zeta^2}\,\delta = \bigl(1 - d(\delta)\bigr)\,g
$$

注目すべき点は **右辺の $(1 - d(\delta)) g$** である。$d_{\max} < 1$（既定値 $0.95$）である限り右辺は正であり、静止物体は必ずわずかに沈み込む。`solref` の `timeconst` や `solimp` の `dmax`, `width` を掃引して、この式の数値解とシミュレーション結果（2 節）を比べたものが次表である。

| `timeconst` [s] | `dmax` | `width` [m] | 理論予測 $\delta$ [m] | 実測 $\delta$ [m] | 相対誤差 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 0.95 | 0.001 | $2.730081 \times 10^{-5}$ | $2.730081 \times 10^{-5}$ | $5.37 \times 10^{-10}$ |
| 0.010 | 0.95 | 0.001 | $1.077554 \times 10^{-4}$ | $1.077554 \times 10^{-4}$ | $2.48 \times 10^{-10}$ |
| 0.020 | 0.95 | 0.001 | $3.671818 \times 10^{-4}$ | $3.671818 \times 10^{-4}$ | $2.13 \times 10^{-11}$ |
| 0.050 | 0.95 | 0.001 | $1.226250 \times 10^{-3}$ | $1.226250 \times 10^{-3}$ | $6.78 \times 10^{-10}$ |
| 0.100 | 0.95 | 0.001 | $4.905000 \times 10^{-3}$ | $4.905000 \times 10^{-3}$ | $7.72 \times 10^{-10}$ |
| 0.020 | 0.90 (`dmin=0.85`) | 0.001 | $5.124064 \times 10^{-4}$ | $5.124064 \times 10^{-4}$ | $2.04 \times 10^{-10}$ |
| 0.020 | 0.99 (`dmin=0.85`) | 0.001 | $4.444016 \times 10^{-4}$ | $4.444016 \times 10^{-4}$ | $7.72 \times 10^{-11}$ |
| 0.020 | 0.95 (`dmin=0.85`) | 0.010 | $7.282236 \times 10^{-4}$ | $7.282236 \times 10^{-4}$ | $1.93 \times 10^{-10}$ |

すべての条件で相対誤差 $10^{-10}$ 程度で一致した。$\delta \ge w$ で $d(\delta) = d_{\max}$ に飽和する領域では、左辺の $d^2 / d_{\max}^2$ が 1 になるので $\delta = (1 - d_{\max})\, \tau^2 \zeta^2 g$ となり（$\tau = 0.1\,\mathrm{s}$ の行で $0.05 \times 0.01 \times 9.81 = 4.905 \times 10^{-3}\,\mathrm{m}$ に一致する）、めり込みは $\tau^2$ に比例し $(1 - d_{\max})$ に比例する。また `width` を $0.01\,\mathrm{m}$ に広げると、浅いめり込み域で $d(\delta)$ が $d_{\min}$ に近づき $(1 - d)$ が増えるため、同じ `timeconst` でも沈み込みが大きくなる。

### 2.5 検証 2：`timeconst < 2 * timestep` のクランプ（`refsafe`）

正値形式の $\tau$ を時間刻み幅 $\Delta t$ に比べて小さくしすぎると、半陰的オイラー積分でもばね・ダンパ系が離散化不安定を起こす。そのため MuJoCo の既定フラグ `refsafe="enable"` は、実効時定数を $\tau_{\mathrm{eff}} = \max(\tau, 2\Delta t)$ にクランプする。

`02_soft_contact.py`（3 節）で $\Delta t = 0.002\,\mathrm{s}$ のまま `solref="0.001 1.0"` を与えた結果は次のとおりである。

- `refsafe="enable"`：実効 $\tau_{\mathrm{eff}} = 0.0040\,\mathrm{s}$（$k_0 = 69252.1$、$b = 526.32$）に制限され、めり込み $1.748 \times 10^{-5}\,\mathrm{m}$ で安定に静止する。
- `refsafe="disable"`：要求どおり $\tau = 0.0010\,\mathrm{s}$（$k_0 = 1108033.2$、$b = 2105.26$）が使われるが、$\Delta t\,b \approx 4.21 > 2$ となって数値不安定を起こし、床に置いてあるだけの球が $z = 0.5083\,\mathrm{m}$ まで跳ね上がった。

したがって「`timeconst` をさらに小さくしても硬くならない」ときは、`timeconst` が $2\Delta t$ で頭打ちになっている（または `timestep` が大きすぎる）ことが多い。

### 2.6 検証 3：反発と `dampratio`、負値形式の `solref`

高さ $0.5\,\mathrm{m}$ から球を落下させ（衝突速度 $v_{\mathrm{in}} \approx 3.134\,\mathrm{m/s}$）、離脱時の反発係数 $e = v_{\mathrm{out}} / v_{\mathrm{in}}$ を測定した（4 節）。両側拘束の線形ばね・ダンパ（$f_n$ が負＝引っ張り力になることも許す場合）の反発係数 $e_{\mathrm{bilateral}} = \exp\bigl(-\zeta \pi / \sqrt{1 - \zeta^2}\bigr)$、および片側拘束（$f_n = -k r - b v \ge 0$ で $f_n = 0$ になった瞬間に離脱する線形ばね・ダンパ）の解析解 $e_{\mathrm{unilateral}}$ との比較を示す（$\tau = 0.02\,\mathrm{s}$）。

| $\zeta$ (`dampratio`) | $e_{\mathrm{bilateral}}$ | $e_{\mathrm{unilateral}}$ | 実測 ($\Delta t = 0.5\,\mathrm{ms}$) | 実測 ($\Delta t = 2\,\mathrm{ms}$) |
| --- | --- | --- | --- | --- |
| 0.05 | 0.8545 | 0.8588 | 0.8700 | 2.6409（不安定） |
| 0.10 | 0.7292 | 0.7441 | 0.7602 | 0.8430 |
| 0.20 | 0.5266 | 0.5717 | 0.5752 | 0.6048 |
| 0.40 | 0.2538 | 0.3635 | 0.3458 | 0.3540 |
| 0.70 | 0.0460 | 0.2103 | 0.1428 | 0.1383 |
| 1.00 | 0.0000 | 0.1353 | 0.0000 | 0.0000 |

実測値と古典式 $e_{\mathrm{bilateral}}$ との間に差が出る理由は 3 つある。

1. **片側拘束（$f_n \ge 0$）による早期離脱**：両側線形系では跳ね返り後半にダンパ力 $-b v$ がばね力を上回り物体を「引っ張って減速」させるが、接触は引張力を持てないため $f_n = 0$ で先に離脱し、$e$ が大きくなる（$\Delta t = 0.5\,\mathrm{ms}$ の実測値は $e_{\mathrm{unilateral}}$ に近い）。
2. **離散化誤差**：$\Delta t = 2\,\mathrm{ms}$ では $\zeta = 0.05$ の時点で $\Delta t\,\omega_n = \Delta t / (\tau \zeta) = 2.0$ に達し、半陰的オイラー法のエネルギー注入によって $e = 2.6409 > 1$ と発散的な跳ね上がりになる。
3. **インピーダンス $d(r)$ と重力 $(1 - d) g$**：$d(r)$ が接触深さに応じて変化する非線形性と $(1 - d) g$ の下向き項により、$\zeta = 0.70$ では実測が $e_{\mathrm{unilateral}}$ より小さくなり、$\zeta = 1.00$ では離脱する前に重力が勝って接触が維持され、$e = 0$ になる。

![dampratio を変えた球のバウンド比較](../media/08_contact/bounce_dampratio.gif)

同じ初高さから落とした球の反発を $\zeta = 0.1, 0.4, 1.0$ で比較した。$\zeta = 1.0$（右）では跳ね返らず静止する（`08_contact/make_gifs.py` で生成）。

さらに完全弾性に近い反発（$e \approx 1$）を正値形式で $\zeta = 0.01$ として作ろうとすると、$\tau = 0.02\,\mathrm{s}$ の場合 $\Delta t = 0.5\,\mathrm{ms}$ でも $\Delta t\,\omega_n = 2.5$ となり $e = 4.9795$ と破綻する。一方、負値形式 `solref="-5000 -0.01"` なら剛性（$\omega_n \approx 70.7\,\mathrm{rad/s}$）を適度に保ったまま減衰だけほぼゼロにでき、安定に $e = 0.9980$ を実現できた。

---

## 3. 摩擦モデルとパラメータ合成（`03_friction.py`）

### 3.1 `condim` と `friction` の意味

ジオメトリの `condim`（既定 `3`）は接触が表現する摩擦の次元、`friction`（既定 `(1, 0.005, 0.0001)`）は次の 3 つの摩擦係数を指定する（`<pair>` では異方性を含め 5 要素まで指定できる）。

| `condim` | 拘束次元 | 含まれる成分 |
| --- | --- | --- |
| `1` | 1 | 法線力 $f_n$ のみ（無摩擦） |
| `3` | 3 | 法線 $f_n$ + 接線滑り摩擦 $(f_{t1}, f_{t2})$（係数 `friction[0]`、無次元） |
| `4` | 4 | 上記 + 接触法線軸まわりのねじり摩擦 $\tau_n$（係数 `friction[1]`、長さの次元 $[\mathrm{m}]$） |
| `6` | 6 | 上記 + 転がり摩擦 $(\tau_{t1}, \tau_{t2})$（係数 `friction[2]`、長さの次元 $[\mathrm{m}]$） |

### 3.2 斜面上の臨界角 $\theta_c = \arctan(\mu)$

滑り摩擦係数 $\mu = 0.5$ の箱（扁平な形状 $0.1 \times 0.1 \times 0.02\,\mathrm{m}$ とし、転倒角 $78.7^\circ \gg \theta_c$ で純粋に滑る条件）を傾斜角 $\theta$ の斜面に置いた。クーロン摩擦の静止限界は $\theta_c = \arctan(0.5) = 26.565^\circ$ である。`03_friction.py`（2 節）で角度を掃引した結果（$0.3\,\mathrm{s}$ 落ち着かせた後 $1.5\,\mathrm{s}$ 間の変位と最終速度）は次のとおりである。

| 斜面角 $\theta$ [deg] | `pyramidal` 変位 [m] | `pyramidal` 速度 [m/s] | `elliptic` (`impratio=10`) 変位 [m] | `elliptic` 速度 [m/s] |
| --- | --- | --- | --- | --- |
| 22.0 | 0.00320 | 0.00214 | 0.00014 | 0.00010 |
| 25.0 | 0.00395 | 0.00264 | 0.00017 | 0.00011 |
| 26.0 | 0.00578 | 0.00305 | 0.00018 | 0.00012 |
| 26.5 | 0.01162 | 0.01540 | 0.00691 | 0.00013 |
| 27.0 | 0.14695 | 0.16896 | 0.14351 | 0.17227 |
| 28.0 | 0.43929 | 0.49395 | 0.43529 | 0.49552 |
| 30.0 | 1.03551 | 1.18075 | 1.03583 | 1.15201 |

$\theta = 26.5^\circ$ と $27.0^\circ$ の間で明確に静止から加速滑走へ転じており、臨界角 $26.565^\circ$ と一致する。

![臨界角の前後での斜面上の箱の挙動](../media/08_contact/incline_angle.gif)

$\mu = 0.5$（臨界角 $26.565^\circ$）の斜面で、$20^\circ$（左）は静止し、$30^\circ$（右）は加速して滑り落ちる（`08_contact/make_gifs.py` で生成）。

### 3.3 軟拘束によるクリープ（creep）と `cone` / `impratio` / `noslip`

上の表をよく見ると、臨界角未満の $\theta = 22^\circ$ でも変位・速度が厳密にはゼロになっていない。これは MuJoCo では接線方向の固着条件（$v_t = 0$）もまた正則化 $R_t > 0$ を持つ軟拘束として解かれるためである。定常クリープでは $b_t v_t + R_t f_t \approx 0$ の釣り合いが成り立ち、接線力 $f_t$ に比例した微小な滑り速度 $v_t \propto R_t f_t$ が残る（**クリープ**）。

`theta = 20 deg` で摩擦錐の種類と `<option impratio>`、`<option noslip_iterations>` を変えた結果（3 節）は次のとおりである。

| `cone` | `impratio` | `noslip_iterations` | クリープ速度 [m/s] | $1.5\,\mathrm{s}$ の変位 [m] |
| --- | --- | --- | --- | --- |
| `pyramidal` | 1 | 0 | $1.800 \times 10^{-3}$ | $2.700 \times 10^{-3}$ |
| `pyramidal` | 10 | 0 | $1.800 \times 10^{-4}$ | $2.700 \times 10^{-4}$ |
| `pyramidal` | 100 | 0 | $1.800 \times 10^{-5}$ | $2.700 \times 10^{-5}$ |
| `elliptic` | 1 | 0 | $8.752 \times 10^{-4}$ | $1.313 \times 10^{-3}$ |
| `elliptic` | 10 | 0 | $8.752 \times 10^{-5}$ | $1.313 \times 10^{-4}$ |
| `elliptic` | 100 | 0 | $8.752 \times 10^{-6}$ | $1.314 \times 10^{-5}$ |
| `elliptic` | 1 | 10 | $2.280 \times 10^{-7}$ | $4.488 \times 10^{-7}$ |
| `elliptic` | 10 | 10 | $2.332 \times 10^{-8}$ | $2.799 \times 10^{-7}$ |

`elliptic` では `impratio` を $10$ 倍にするごとに接線側の正則化 $R_t = R_n / \mathrm{impratio}$ のみが $1/10$ になり、法線の軟らかさを保ったままクリープ速度が正確に $1/10$ になる。この単純な斜面では `pyramidal` のクリープも `impratio` に反比例して減った（同じ `impratio` では `elliptic` の約 2 倍）。ただし公式ドキュメントは `impratio` を楕円錐のための設定と定義しており、角錐の各基底ベクトルは法線と接線の成分を混ぜているため、高い `impratio` を `pyramidal` と組むことは推奨していない。高い `impratio` を使うときは `cone="elliptic"` にする。さらにクリープを完全に消したい場合は `noslip_iterations > 0` を指定すると後処理ソルバが接線速度を直接ゼロへ追い込み、クリープを $10^{-8}\,\mathrm{m/s}$ 台まで抑える。

### 3.4 ねじり摩擦（`condim=4`）と転がり摩擦（`condim=6`）

1 点接触の物体（球、半径 $0.1\,\mathrm{m}$、質量 $1\,\mathrm{kg}$、慣性モーメント $I = \frac{2}{5} m r^2 = 0.004\,\mathrm{kg\,m^2}$）について確かめた（4 節）。なお、円柱や箱のような **多点接触面** では `condim=3` でも各隅の滑り摩擦がモーメント腕を持って回転を止めるため、単一点接触でねじり摩擦の純粋な効果を確認している。

- **垂直軸まわりのスピン**（初期角速度 $\omega_0 = 10\,\mathrm{rad/s}$、$\mu_{\mathrm{torsion}} = 0.02\,\mathrm{m}$）：剛体クーロン理論では停止時間 $t_{\mathrm{stop}} = \omega_0 I / (\mu_{\mathrm{torsion}} m g) = 0.2039\,\mathrm{s}$ である。`condim=3` では $3\,\mathrm{s}$ 経っても $\omega_z = 10.0000\,\mathrm{rad/s}$ のまま減速しないが、`condim=4` では $t_{\mathrm{stop}} = 0.2300\,\mathrm{s}$ で停止した（理論値との差は、静止に近づくにつれてねじり拘束が軟拘束の指数減衰領域へ移るため）。
- **純粋転がり**（初速 $v_0 = 1.0\,\mathrm{m/s}$、$\omega_y = v_0 / r = 10\,\mathrm{rad/s}$、$\mu_{\mathrm{rolling}} = 0.005\,\mathrm{m}$）：剛体理論では $(m + I/r^2) a = -\mu_{\mathrm{rolling}} m g / r$ より $t_{\mathrm{stop}} = 2.8542\,\mathrm{s}$ である。`condim=4` では $5\,\mathrm{s}$ 後も $v_x = 0.9995\,\mathrm{m/s}$ と転がり続けるが、`condim=6` では $t_{\mathrm{stop}} = 2.8820\,\mathrm{s}$ で停止した。

### 3.5 2 つのジオメトリの接触パラメータ合成則

2 つのジオメトリが衝突するとき、`data.contact` に登録される接触のパラメータは次の規則で合成される（5 節）。なお、MuJoCo 4.1.0 でジオメトリ個別の `solmix`（`geom_solmix`）は廃止され、代わりにグローバルな `<option solmix="average|series">` と `<option fricmix="max|geometric|min">` が導入された。

| 条件 | `condim` | `friction` | `solref`, `solimp` | `margin`, `gap` |
| --- | --- | --- | --- | --- |
| 同順位（`priority` 等しい、既定） | $\max$ | `fricmix`（既定 `max`） | `solmix`（既定 `average`、`series` 選択可。負の `solref` を含む場合は要素ごとの $\min$） | 各要素の **和** |
| 優先度差（`priority` が異なる） | 高 `priority` 側を採用 | 高 `priority` 側を採用 | 高 `priority` 側を採用 | 各要素の **和**（無視されない） |
| 明示的 `<pair>` 要素 | `<pair>` がすべてを上書き | `<pair>` がすべてを上書き | `<pair>` がすべてを上書き | `<pair>` がすべてを上書き |

---

## 4. 拘束ソルバの比較（`04_solver.py`）

MuJoCo には 3 つの凸拘束ソルバ（`Newton` 既定、`CG` 共役勾配法、`PGS` 射影ガウス・ザイデル法）がある。`models/box_pile.xml`（32 個の自由箱・192 自由度、$\Delta t = 0.005\,\mathrm{s}$、$2.0\,\mathrm{s}$ 間）での比較結果（1〜3 節）は次のとおりである。

| ソルバ | 上限 `iterations` | 平均反復数 | 最大反復数 | 最大めり込み [mm] | 最終位置エネルギー [J] | 最終運動エネルギー [J] | 計算時間 [ms/step] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Newton` | 5 | 2.50 | 5 | 9.586 | 3.1343 | $7.74 \times 10^{-8}$ | 0.126 |
| `Newton` | 100 | 2.50 | 6 | 9.586 | 3.1343 | $7.74 \times 10^{-8}$ | 0.135 |
| `CG` | 5 | 4.45 | 5 | 12.037 | 2.4606 | $3.26 \times 10^{-3}$ | 0.048 |
| `CG` | 20 | 18.06 | 20 | 9.586 | 3.1343 | $2.03 \times 10^{-7}$ | 0.142 |
| `CG` | 100 | 36.81 | 82 | 9.586 | 3.1343 | $7.76 \times 10^{-8}$ | 0.231 |
| `PGS` | 5 | 4.56 | 5 | 9.814 | 3.1338 | $7.77 \times 10^{-6}$ | 0.364 |
| `PGS` | 20 | 18.25 | 20 | 9.624 | 3.1343 | $8.54 \times 10^{-8}$ | 0.783 |
| `PGS` | 100 | 54.43 | 100 | 9.586 | 3.1343 | $1.20 \times 10^{-7}$ | 1.774 |

計算時間は実行ごとに 1 割程度ばらつく（反復数、めり込み、エネルギーは毎回同じ値になる）。

`Newton` は 2 次収束するため平均 2.50 回で収束し、$0.126\text{〜}0.135\,\mathrm{ms/step}$ と最速である。`CG` は各反復が軽いが反復数が多く（平均 36.81 回）、`PGS` は拘束空間行列 $A = J M^{-1} J^{\top}$ を密に構成して 1 次収束するため $1.774\,\mathrm{ms/step}$（`Newton` の約 13 倍）かかる。一方、`cone="elliptic"` に変えても `Newton` の計算時間は $0.125 \to 0.131\,\mathrm{ms/step}$ とほぼ変わらない。

時間刻み幅を $\Delta t = 0.002, 0.005, 0.010, 0.020\,\mathrm{s}$ と大きくすると、衝突時の最大めり込みは $12.154,\ 9.586,\ 15.348,\ 26.580\,\mathrm{mm}$ であった。$0.005\,\mathrm{s}$ 以上では刻み幅とともに増え、$0.020\,\mathrm{s}$ では `refsafe` により $\tau_{\mathrm{eff}} = 0.040\,\mathrm{s}$ に広がるためさらに沈む。$0.002\,\mathrm{s}$ だけ単調にならないのは、32 個の箱の崩れ方が刻み幅で変わり（最終位置エネルギーも $2.4484\,\mathrm{J}$ と他と異なる）、別の衝突の仕方を比べているためである。箱の山は刻み幅の影響を測るには向かず、`timeconst` と刻み幅の関係は 2.5 節の 1 接触の例で見るほうがよい。平均反復回数は $2.05 \to 4.34$ と増えた。

さらに 5 段に積んだ箱（理想頂上高さ $0.45\,\mathrm{m}$）を反復上限 `iterations=5` で落とす実験（4 節）では、接触が連鎖する系で反復不足の差が顕著に表れる。

| ソルバ（`iterations=5`） | 頂上高さ [m] | 沈下量 [mm] | 最大めり込み [mm] | 最終 $\|\dot{q}\|$ |
| --- | --- | --- | --- | --- |
| `Newton` | 0.44795 | 2.047 | 0.564 | $5.127 \times 10^{-12}$ |
| `CG` | 0.44806 | 1.938 | 0.528 | $7.530 \times 10^{-4}$ |
| `PGS` | 0.44271 | 7.291 | 2.706 | $5.928 \times 10^{-1}$ |

`Newton` が完全に静止する一方、`PGS` は 5 反復では力が積層の奥まで伝わらず $7.291\,\mathrm{mm}$ 沈み込み、振動が止まらない。

---

## 5. 並列グリッパによる把持（`05_grasp.py`）

左右の直動指（`position` アクチュエータ、$k_p = 500\,\mathrm{N/m}$）で質量 $m = 0.5\,\mathrm{kg}$（$mg = 4.905\,\mathrm{N}$）の箱を挟み、コサイン軌道で $0.20\,\mathrm{m}$ 持ち上げて $1\,\mathrm{s}$ 保持するモデルで理論とシミュレーションを比較した（持ち上げ開始時に目標位置をステップで与えると過大な加速度が生じて指が箱を振り切るため、滑らかなランプ軌道を使っている）。

### 5.1 把持力と摩擦係数の閾値

左右 2 面がそれぞれ最大 $\mu F_n$ の静止摩擦力を出せるため、準静的な滑りなし条件は次のとおりである。

$$
2\,\mu\,F_n \ge m g \iff F_n \ge F_{n,\min} = \frac{m g}{2 \mu}
$$

$\mu \in \{0.3, 0.5, 0.8\}$ に対して押し込み目標 `squeeze` を掃引し、`mj_contactForce` による片側法線力 $F_n$ と `data.actuator_force` を照合した結果（1 節）を抜粋する。

| $\mu$ | 理論閾値 $F_{n,\min}$ [N] | `squeeze` [m] | 持ち上げ前 $F_n$ [N] | `actuator_force` [N] | 最終箱高さ [m] | 滑り量 [mm] | 結果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.3 | 8.175 | 0.015 | 7.27 | 7.27 | 0.0399 | 193.43 | 落下 |
| 0.3 | 8.175 | 0.020 | 9.73 | 9.73 | 0.2229 | 0.60 | 把持成功 |
| 0.5 | 4.905 | 0.007 | 3.37 | 3.37 | 0.0399 | 193.47 | 落下 |
| 0.5 | 4.905 | 0.011 | 5.31 | 5.31 | 0.2158 | 7.71 | 把持成功 |
| 0.5 | 4.905 | 0.015 | 7.27 | 7.27 | 0.2228 | 0.67 | 把持成功 |
| 0.8 | 3.066 | 0.007 | 3.37 | 3.37 | 0.2208 | 2.69 | 把持成功 |

すべての条件で $F_n < F_{n,\min}$ では箱が床へ落ち、$F_n > F_{n,\min}$ で持ち上げに成功した。また、接触法線力とアクチュエータ力は小数第 2 位まで一致している。

![把持力不足による滑落と十分把持による持ち上げの比較](../media/08_contact/grasp_slip.gif)

$\mu = 0.5$（$F_{n,\min} = 4.905\,\mathrm{N}$）に対し、$F_n = 3.4\,\mathrm{N}$（左）では指から滑り落ちて床に残り、$F_n = 7.3\,\mathrm{N}$（右）では安定して持ち上がる（`08_contact/make_gifs.py` で生成）。

### 5.2 把持中のクリープとオフセット把持時の回転（`condim=3` vs `4`）

同じ十分な把持力（$\mu = 0.5$、$F_n \approx 7.3\text{〜}7.5\,\mathrm{N} > 4.905\,\mathrm{N}$）でも、摩擦モデルによって保持中の滑り量（クリープ）は大きく変わる（2 節）。

| `cone` | `impratio` | 滑り量 [mm] |
| --- | --- | --- |
| `pyramidal` | 1 | 16.295 |
| `pyramidal` | 10 | 1.619 |
| `pyramidal` | 100 | 0.162 |
| `elliptic` | 1 | 6.775 |
| `elliptic` | 10 | 0.672 |
| `elliptic` | 100 | 0.067 |

さらに、箱の中心から $y$ 方向に $\Delta y = 0.03\,\mathrm{m}$ ずらした位置を球形の指先（各面 1 点接触）で把持して持ち上げると、重力による把持軸まわりのトルク $m g \Delta y = 0.1472\,\mathrm{N\,m}$ が働く（3 節）。`condim=3` ではねじり摩擦がないため箱は $-83.99^\circ$ 回転して滑り落ちかける一方、`condim=4`（$\mu_{\mathrm{torsion}} = 0.03\,\mathrm{m}$、保持中の法線力 $F_n = 8.83\,\mathrm{N}$ から許容トルク $2\mu_t F_n \approx 0.53\,\mathrm{N\,m}$）では回転角 $-0.71^\circ$ のまま水平を保って持ち上げられた。

---

## 6. パラメータ設定の指針

現場でよく出会う接触の症状と、調整すべきパラメータの対応をまとめる。

| 症状 | 原因の目安 | まず触るパラメータと方向 | 根拠セクション |
| --- | --- | --- | --- |
| 接地時のめり込みが深い | `timeconst` が大きい、`dmax` が小さい、`width` が大きすぎる | `solref[0]` (`timeconst`) を小さく、`solimp[1]` (`dmax`) を 1 に近づけ、`solimp[2]` (`width`) を小さくする | [2.4](#24-検証-1静的平衡でのめり込み量) |
| 接地後に振動・ジッタ・跳ね上がりが出る | `timeconst` が $2\Delta t$ 未満（`refsafe` 無効）、`dampratio` が小さすぎる、過度な高 `impratio` と `pyramidal` の併用 | `refsafe="enable"` を確認、`timestep` を小さく、`dampratio` を `1.0` に、高 `impratio` は `cone="elliptic"` と組む | [2.5](#25-検証-2timeconst--2--timestep-のクランプrefsafe)、[2.6](#26-検証-3反発と-dampratio負値形式の-solref)、[3.3](#33-軟拘束によるクリープcreepと-cone--impratio--noslip) |
| 不要なバウンドが出る／弾性衝突させたい | `dampratio < 1` による跳ね返り、あるいは正値形式で $\zeta \to 0$ にして不安定化 | 跳ねを消すには `dampratio >= 1`。逆に高反発を安定に作るには負値形式 `solref="-k -b"` で減衰だけ小さくする | [2.6](#26-検証-3反発と-dampratio負値形式の-solref) |
| 斜面や把持で物体がじわじわ滑る（クリープ） | 接線拘束の正則化 $R_t$ が大きく、`pyramidal` + `impratio=1` のまま | `cone="elliptic"`、`impratio="10"`〜`"100"`、`Newton` ソルバ、必要なら `noslip_iterations > 0` | [3.3](#33-軟拘束によるクリープcreepと-cone--impratio--noslip)、[5.2](#52-把持中のクリープとオフセット把持時の回転condim3-vs-4) |
| 把持物体が指軸まわりにくるっと回る | 1 点〜少点接触で `condim=3` のまま | `condim="4"`（必要なら `6`）と適切な `friction[1]`（ねじり摩擦係数）を設定する | [3.4](#34-ねじり摩擦condim4と転がり摩擦condim6)、[5.2](#52-把持中のクリープとオフセット把持時の回転condim3-vs-4) |
| 薄い・高速な物体がすり抜ける（トンネリング） | 1 ステップの移動量 $v \Delta t$ がジオメトリ厚みを超える | `timestep` を小さくする、あるいは最小限の `margin` を与えて厚みを補う（ただし既定の `margin=0` 以外は浮きに注意） | [1.3](#13-margin-と-gapmujoco-410-の仕様)、[4](#4-拘束ソルバの比較04_solverpy) |
| 接触が多く計算が遅い／積み重ねが沈む | `PGS` を使っている、`iterations` 不足、不要な高 `condim` や全ペア判定 | `solver="Newton"`（既定）、`contype`/`conaffinity` や `<exclude>` で不要な衝突ペアを削る、必要な接触だけ `condim=4/6` にする | [1.1](#11-衝突フィルタリング)、[4](#4-拘束ソルバの比較04_solverpy) |

---

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_collision_detection.py` | 衝突フィルタリング、`mjContact` と `mj_contactForce`、静止時の力の釣り合い、`margin`/`gap` |
| `02_soft_contact.py` | 軟拘束式の数値検証、静的めり込み予測、`refsafe` クランプ、反発係数と負値 `solref` |
| `03_friction.py` | `condim` と `friction`、斜面臨界角、クリープ対策、ねじり・転がり摩擦、パラメータ合成則 |
| `04_solver.py` | `models/box_pile.xml` と 5 段箱での `Newton`/`CG`/`PGS`・反復数・許容誤差・刻み幅の比較 |
| `05_grasp.py` | 並列グリッパの把持力閾値 $2\mu F_n \ge mg$、クリープ比較、オフセット把持の `condim` 3 vs 4 |
| `make_gifs.py` | 本章の代表的な比較 GIF を `media/08_contact/` に出力 |

---

## 参考文献

- MuJoCo Documentation, "Computation" (Constraint model, Soft constraints, Contact, Friction cones, Solver), https://mujoco.readthedocs.io/en/stable/computation/index.html
- MuJoCo Documentation, "Modeling" (Contact, Solver parameters, Contact parameters), https://mujoco.readthedocs.io/en/stable/modeling.html
- MuJoCo Documentation, "XML Reference" (`option`, `geom`, `contact/pair`, `contact/exclude`), https://mujoco.readthedocs.io/en/stable/XMLreference.html
- MuJoCo Documentation, "API Reference" (`mjContact`, `mj_contactForce`, `mj_isPyramidal`), https://mujoco.readthedocs.io/en/stable/APIreference/index.html
- MuJoCo Documentation, "Changelog" (MuJoCo 3.9.0 `margin`/`gap` redesign; MuJoCo 4.1.0 `solmix`/`fricmix` options), https://mujoco.readthedocs.io/en/stable/changelog.html
- E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pp. 5026–5033, 2012.
- E. Todorov, "Convex and analytically-invertible dynamics with contacts and constraints: Theory and implementation in MuJoCo," *IEEE International Conference on Robotics and Automation (ICRA)*, pp. 6054–6061, 2014.
