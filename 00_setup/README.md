# 00_setup：環境構築

## conda の `ai` 環境

本レポジトリのサンプルは、ワークステーション sabi-ai の conda 環境 `ai`（Python 3.12）で実行する。`ai` は他のプロジェクト（Pinocchio、LeRobot など）と共有の環境であり、本レポジトリのために別の環境は作らない。2026-12-13 時点の主なパッケージは次のとおりである。

| パッケージ | バージョン | 用途 |
| --- | --- | --- |
| `mujoco`（`mujoco-core`, `mujoco-studio`） | 4.1.0 | 全章 |
| `numpy` | 2.2.6 | 全章 |
| `matplotlib`, `pillow` | 導入済み | 図と GIF |
| `gymnasium` | 1.2.3 | 06 章 |
| `torch` | 2.10.0+cu128 | 06 章 |

```bash
git clone https://github.com/szmlb/mujoco-learning.git
cd mujoco-learning
conda activate ai
python 01_basics/01_model_and_data.py
```

シェルで `conda activate` しない場合は `conda run -n ai python <file>.py` でもよい。`pyproject.toml` は依存関係の一覧として残しているが、uv での管理はしない。

インストールの確認は次で行う。

```bash
python -c "import mujoco; print(mujoco.__version__)"
python -c "from mujoco import batch; print(batch.Batch.__doc__)"
```

### 3.x から 4.x への更新の注意

`ai` は 2026-12-13 に MuJoCo 3.13.0 から 4.1.0 に更新した。単一パッケージだった 3.x の `mujoco` を `pip install mujoco==4.1.0` で上書きすると、古い `mujoco` のアンインストールが新しい `mujoco-core` のファイルを消し、`import mujoco` が `No module named 'mujoco._specs'` で失敗する。その場合は次で修復する。

```bash
pip install --force-reinstall --no-deps mujoco==4.1.0 mujoco-core==4.1.0 mujoco-studio==4.1.0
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

- 対話的なビューアは `python -m mujoco.viewer --mjcf=models/cartpole.xml` で起動する。macOS では `mjpython` を使う必要がある。
- 画面のない Linux でオフスクリーン描画する場合は環境変数 `MUJOCO_GL` を設定する。GPU があれば `egl`、なければ `osmesa` を用いる。`osmesa` には `libosmesa6` などのシステムパッケージが必要である。

```bash
sudo apt-get install -y libosmesa6 libegl1
MUJOCO_GL=osmesa python 01_basics/03_render_offscreen.py
```

## GPU 環境（05 章以降）

MJX と MuJoCo Warp は NVIDIA GPU を前提とする。`mujoco-mjx[warp]` と `playground` はまだ `ai` に入れていない。これらは jax の CUDA 版を通じて nvidia-* のライブラリを持ち込み、`ai` の torch（cu128）と衝突する恐れがあるため、05 章に取りかかる時点で `pip install --dry-run` により影響を確かめてから入れる。詳細は 05_gpu_parallel で扱う。
