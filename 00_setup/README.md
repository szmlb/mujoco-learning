# 00_setup：環境構築

## uv による構築

本レポジトリは [uv](https://docs.astral.sh/uv/) で依存関係を管理する。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/szmlb/mujoco-learning.git
cd mujoco-learning
uv sync                # base: mujoco, numpy, matplotlib, pillow
uv sync --extra rl     # + gymnasium, torch (chapter 06)
uv sync --extra gpu    # + mujoco-mjx[warp], playground (chapter 05, NVIDIA GPU only)
```

インストールの確認は次で行う。

```bash
uv run python -c "import mujoco; print(mujoco.__version__)"
uv run python -c "from mujoco import batch; print(batch.Batch.__doc__)"
```

## パッケージ構成（4.0 以降）

MuJoCo 4.0.0 で Python パッケージが分割された。

| パッケージ | 内容 |
| --- | --- |
| `mujoco-core` | シミュレータ本体と Python バインディング |
| `mujoco-studio` | GUI アプリケーション MuJoCo Studio |
| `mujoco` | 上の 2 つをまとめたメタパッケージ |

サーバ上で GUI が不要な場合は `mujoco-core` だけでもよいが、本レポジトリでは `mujoco` を前提とする。

## 描画

- 対話的なビューアは `uv run python -m mujoco.viewer --mjcf=models/cartpole.xml` で起動する。macOS では `mjpython` を使う必要がある。
- 画面のない Linux でオフスクリーン描画する場合は環境変数 `MUJOCO_GL` を設定する。GPU があれば `egl`、なければ `osmesa` を用いる。`osmesa` には `libosmesa6` などのシステムパッケージが必要である。

```bash
sudo apt-get install -y libosmesa6 libegl1
MUJOCO_GL=osmesa uv run python 01_basics/03_render_offscreen.py
```

## GPU 環境（05 章以降）

MJX と MuJoCo Warp は NVIDIA GPU を前提とする。CUDA ドライバが入った環境で `uv sync --extra gpu` を実行する。詳細は 05_gpu_parallel で扱う。
