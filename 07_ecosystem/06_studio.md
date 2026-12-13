# MuJoCo Studio（`mujoco-studio`）ガイド

MuJoCo 4.0.0 以降では、GUI アプリケーションとビューアが `mujoco-core` から分離され、`mujoco-studio` パッケージとして提供される（00 章参照）。本環境（`ai`、MuJoCo 4.1.0）には `mujoco-studio 4.1.0` と `mujoco-studio-wasm 4.1.0` が導入されている。

## 1. ローカル起動と `--gfx` バックエンド

CLI の構文は次のとおりである（`mujoco-studio --help` で確認）。

```bash
mujoco-studio [--model M] [--plugins a.py,b.py] \
              [--gfx {opengl,opengl_headless,opengl_software,vulkan,vulkan_software,web,webgl}] \
              [--port PORT] [--private] [--width W] [--height H] \
              [--hot_reload HOT_RELOAD] [pos_model]
```

デスクトップ環境（手元の X11 / Wayland やローカルのウィンドウ環境）がある場合は、そのままモデルを指定してネイティブビューアを起動できる。

```bash
conda run -n ai mujoco-studio models/arm3.xml
```

## 2. SSH / Tailscale 越しの Web ビューア（`--gfx web`）

ヘッドレスの Linux ワークステーションや、SSH / Tailscale 越しにリモートから可視化したい場合は、`--gfx web` を指定する。`launch_web.py` は Filament やデスクトップのウィンドウシステムに依存せず、`mujoco_studio_wasm`（Emscripten でビルドされた WebAssembly クライアント：`index.html`、`web_client.js`、`web_client.wasm`）をブラウザへ配信する HTTP / WebSocket サーバとして動作する。

```bash
# ポート 8080 で待機（Tailscale 等の到達可能なインタフェースからも接続可）
conda run --no-capture-output -n ai mujoco-studio --gfx web --port 8080 models/arm3.xml
```

- 起動後にブラウザで `http://<ホスト名またはTailscale IP>:8080/` を開くと、ブラウザ側の WASM クライアント上で 3D 描画・操作ができる（物理計算はサーバ側の Python / C++ で実行される）。
- **セキュリティ上の注意**：`--gfx web` は既定では認証も暗号化も持たないため、アクセス可能なネットワーク上の誰もが接続でき、ログやファイルパスも見える旨の警告が表示される。インターネットや共有 LAN に晒す場合は `--private` を付けて `localhost` のみにバインドし、SSH ポートフォワーディング経由で開くのが安全である。

```bash
# サーバ側（localhost のみ許可）
conda run --no-capture-output -n ai mujoco-studio --gfx web --port 8080 --private models/arm3.xml

# クライアント側
ssh -L 8080:localhost:8080 <user>@<host>
# ブラウザで http://localhost:8080/ を開く
```

## 3. ホットリロード（`--hot_reload`）

モデル XML や Python プラグインを編集しながら再起動なしで反映したい場合は、`--hot_reload` を指定する。

| 指定値 | 再読み込みの対象 |
| --- | --- |
| `''`（既定） | なし（無効） |
| `model` | 表示中のモデルファイル（`include` やアセット含む） |
| `plugins` | `--plugins` で登録したプラグインモジュールとその同一ディレクトリのローカル import |
| `all` | モデルとプラグインの両方 |
| `Plugin1,Plugin2,...` | カンマ区切りで指定したプラグインクラス名のみ |

```bash
conda run --no-capture-output -n ai mujoco-studio \
  --gfx web --port 8080 --private \
  --hot_reload plugins,model \
  --plugins 07_ecosystem/06_studio_plugin.py models/arm3.xml
```

`hot_reload.py` の設計では、変更を検知すると対象プラグインのモジュールを `importlib.reload` し、既存インスタンスの `__class__` を差し替えて `HotReloadEvent` を配送する。インスタンス自体と状態（`self.__dict__`）は維持され、ハンドラ内で例外が出てもフレームループ自体は停止しないよう分離されている。また、`--gfx web` でモデルファイルを変更した場合はブラウザページも自動で再読み込みされる。

## 4. Python プラグイン API（`SimPlugin` / `ViewerPlugin`）

MuJoCo Studio のプラグインは 2 つの端点に分かれる。

- **`SimPlugin`**：物理シミュレーション側で動き、`self.handle`（`ViewerHandle`）を持つ。`LoadModelEvent` を処理して Python で組み立てた `MjSpec` / `MjModel` を `self.handle.set_model(...)` で供給したり、`StepEvent` を処理して毎ステップの制御則を適用したりできる。
- **`ViewerPlugin`**：ビューア側で動き、`self.viewer`（`Viewer`）を持つ。`BuildGuiEvent` で ImGui / ImPlot によるカスタム UI を追加できる。

`--plugins a.py` で渡されたファイルは合成パッケージ `studio_plugins.<name>` として読み込まれ、そのファイル内で定義されたすべての `SimPlugin` / `ViewerPlugin` サブクラスが引数なし `cls()` で自動インスタンス化される。

メソッドは `@messages.handler` デコレータで購読する。優先度（`messages.Priority`）は `CRITICAL (1000)` > `USER (100、既定)` > `LIBRARY (10)` > `INTERNAL (1)` の順に実行される。標準の物理ステップ実行器 `StepControl._on_step` は `Priority.INTERNAL` で登録されているため、ユーザの `SimPlugin` が既定の `Priority.USER` で `StepEvent` を購読すると、物理積分（`StepControl.advance`）の **直前** に `data.ctrl` を書き込める。

最小例 [`06_studio_plugin.py`](06_studio_plugin.py) では、`models/arm3.xml` に対して `PostModelEvent` で `home` キーフレームへ初期化し、`StepEvent` ごとに PD + バイアス補償トルク `KP * (q_target - qpos) - KD * qvel + qfrc_bias` を計算して `data.ctrl` に与えている。

## 5. ヘッドレスでの疎通確認結果

`06_studio_plugin.py` と `models/arm3.xml` を `--gfx web --port 18080 --private --hot_reload plugins,model` で起動し、ローカルの HTTP 応答と標準出力を確認した上でプロセスを終了した。

- `mujoco.studio.plugin.load_plugins(["07_ecosystem/06_studio_plugin.py"])` で `Arm3GravityPDPlugin` が読み込まれた。
- `http://127.0.0.1:18080/` が HTTP 200（`<!doctype html>...`）を返し、プラグインの `on_step` 出力（`[t= 0.00s] q=[-0.6  1.   0.8] err=1.79e+00`）と `[Studio hot reload] Watching ... studio_plugins.06_studio_plugin` が確認できた。
