# 01_basics：mjModel、mjData とシミュレーションループ

## 1. mjModel と mjData

MuJoCo の Python API は、2 つの構造体を中心に組み立てられている。

| 構造体 | 役割 | 例 |
| --- | --- | --- |
| `mjModel` | シミュレーション中に変化しない量 | 自由度 `nq`, `nv`、慣性、関節軸、`opt.timestep` |
| `mjData` | 状態と、状態から計算される量 | `qpos`, `qvel`, `ctrl`, `xpos`, `sensordata`, `qacc` |

`mjModel` は MJCF（XML）をコンパイルして得る。数値フィールドの多くは実行時に書き換えてよく、再コンパイルは要らない（`01_model_and_data.py` の最後で棒の質量を変えている）。ただし慣性から導出される定数に影響する場合は `mj_setConst` が必要になる。これは 05 章の `set_const()` に対応する。

## 2. mj_forward と mj_step

- `mj_forward(m, d)`：時間を進めずに、現在の `qpos`, `qvel`, `ctrl` から位置・速度・加速度に依存する量をすべて計算する。
- `mj_step(m, d)`：`mj_forward` 相当の計算をしたうえで、積分して時間を `timestep` だけ進める。

`mj_step` の後の派生量（`xpos` やセンサ値など）は、**最後の積分を行う前の状態** に対応している点に注意する。積分後の状態に合わせたい場合は `mj_forward` を呼ぶ。`01_model_and_data.py` では、`mj_forward` 前の `xpos` が古い値のまま残っていることを確認できる。

## 3. 積分器とエネルギー保存

摩擦のない単振り子の全エネルギー

$$
E = \frac{1}{2} m l^2 \dot{\theta}^2 - m g l \cos\theta
$$

は保存されるはずであるが、数値積分では誤差が生じる。`02_integrators_and_energy.py` は積分器ごとのエネルギー誤差を比較する。$\Delta t = 0.01$ s、20 秒間での結果は次のとおりである。

| 積分器 | 最大エネルギー誤差 [J] |
| --- | --- |
| `Euler`（半陰的 Euler） | $1.4 \times 10^{-1}$ |
| `implicitfast` | $1.4 \times 10^{-1}$ |
| `RK4` | $1.7 \times 10^{-5}$ |

`Euler` と `implicitfast` が同じ値になるのは、両者の違いが速度に依存する力（減衰など）の扱いだけだからである。このモデルには減衰がないので、両者は一致する。減衰の大きいモデルや、アクチュエータに速度ゲインがあるモデルでは `implicitfast` の方が安定する。MuJoCo の公式ドキュメントも、多くの場合 `implicitfast` を推奨している。

![Euler と RK4 による振り子のエネルギー誤差比較](../media/01_basics/integrators_pendulum.gif)

水平から放した単振り子の 20 秒間の挙動について、`Euler` と `RK4` のエネルギー誤差 $E(t) - E(0)$ を並べて示している（`01_basics/make_gifs.py` で生成）。

## 4. オフスクリーン描画

`mujoco.Renderer` を使うと、ウィンドウなしで画像を得られる。`03_render_offscreen.py` は台車と振り子の 3 秒間の動きを GIF に保存する。カメラは `mjvCamera` の `lookat`, `distance`, `azimuth`, `elevation` で指定する。

![台車と振り子の自由振動](../media/01_basics/cartpole_free.gif)

下向きの初期姿勢から振り子に初速を与えた自由運動の描画例である（`01_basics/make_gifs.py` で生成）。

## サンプル一覧

| ファイル | 内容 |
| --- | --- |
| `01_model_and_data.py` | サイズ、名前と ID、キーフレーム、`mj_forward`、`mj_step`、パラメータの書き換え |
| `02_integrators_and_energy.py` | 積分器ごとのエネルギー誤差（`outputs/01_energy_drift.png`） |
| `03_render_offscreen.py` | オフスクリーン描画（`outputs/01_cartpole.gif`） |
| `make_gifs.py` | 本章のサンプルの挙動を `media/01_basics/` に GIF 出力 |
