# 00_setup：環境構築

## 必要なもの

| 項目 | 要件 | 対象の章 |
| --- | --- | --- |
| Python | 3.11 以上（動作確認は 3.12） | 全章 |
| OS | Linux を想定（CPU の章は macOS / Windows でも動く見込み） | 全章 |
| GPU | NVIDIA GPU と CUDA 12 以降に対応したドライバ | 05 章、06 章後半 |

Python の環境は venv でも conda でもよい。依存パッケージは `pyproject.toml` に章ごとの extras として書いてある。

| extras | 主なパッケージ | 対象の章 |
| --- | --- | --- |
| （なし） | `mujoco>=4.1.0`, `numpy`, `matplotlib`, `pillow` | 01〜04 章 |
| `rl` | `gymnasium`, `torch` | 06 章前半 |
| `gpu` | `mujoco-mjx[warp]`, `playground`, `jax[cuda12]` | 05 章、06 章後半 |
| `ecosystem` | `mujoco[sysid,usd]`, `mujoco-menagerie` | 07 章 |

```bash
git clone https://github.com/szmlb/mujoco-learning.git
cd mujoco-learning
python -m venv .venv && source .venv/bin/activate   # conda の環境でもよい
pip install -e .              # 01〜04 章だけならこれで足りる
pip install -e ".[rl]"        # 必要に応じて extras を足す（複数なら ".[rl,ecosystem]"）
python 01_basics/01_model_and_data.py
```

本レポジトリはスクリプトの集まりであり、`pip install -e .` は依存パッケージだけを入れる（ライブラリとしては何もインストールしない）。サンプルはすべてレポジトリのルートから `python <章>/<ファイル>.py` として実行する。

インストールの確認は次で行う。

```bash
python -c "import mujoco; print(mujoco.__version__)"
python -c "from mujoco import batch; print(batch.Batch.__doc__)"
```

### 既存の環境に入れる場合の注意

- **MuJoCo 3.x からの更新**：単一パッケージだった 3.x の `mujoco` を `pip install -U mujoco` で 4.x に上書きすると、古い `mujoco` のアンインストールが新しい `mujoco-core` のファイルを消し、`import mujoco` が `No module named 'mujoco._specs'` で失敗することがある。その場合は次で修復する。

  ```bash
  pip install --force-reinstall --no-deps mujoco==4.1.0 mujoco-core==4.1.0 mujoco-studio==4.1.0
  ```

- **PyTorch（CUDA 版）と同じ環境に GPU 版 JAX を入れる場合**：`jax[cuda12]` は nvidia-* のライブラリを持ち込むため、既存の torch と衝突しないか `pip install --dry-run -e ".[gpu]"` で先に確かめる。迷う場合は GPU の章だけ別の環境にするのが安全である。
- **MuJoCo を古い版に下げるパッケージ**：他のライブラリの extras が `mujoco` の版を固定していることがある。本レポジトリは 4.1.0 以降を前提とするため、同じ環境に入れる前に `--dry-run` で確かめる。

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

## 一括実行のスクリプト

`scripts/` のスクリプトは、既定では今の環境の `python` を使う。別の環境の Python を使う場合は環境変数 `PYTHON` で指定する（例：`PYTHON="conda run --no-capture-output -n myenv python" bash scripts/run_cpu_samples.sh`）。

## GPU 環境（05 章以降）

MJX と MuJoCo Warp は NVIDIA GPU を前提とする。`pip install -e ".[gpu]"` で入る。JAX は既定で GPU メモリの大半を事前確保するため、各スクリプトは `jax` のインポート前に `XLA_PYTHON_CLIENT_PREALLOCATE=false` を設定している。詳細は [05_gpu_parallel](../05_gpu_parallel/) で扱う。
