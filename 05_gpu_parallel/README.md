# 05_gpu_parallel：MJX と MuJoCo Warp（予定）

NVIDIA GPU が必要な章である。

## 予定する内容

- MJX の 2 つの実装：`impl='jax'`（MJX-JAX）と `impl='warp'`（MJX-Warp）。`pip install mujoco-mjx[warp]`
- `mjx.put_model`, `mjx.make_data`（Warp では `naconmax`, `njmax` の指定が必要）、`jax.vmap` と `jax.jit` による並列化
- MuJoCo Warp を直接使う方法と、MJX 経由で使う方法の違い
- 04 章と同じモデルでの CPU（`mujoco.batch`）との速度比較と、並列数による損益分岐点
- MJX-JAX でのみ可能な自動微分の例

公式ドキュメントは、GPU では基本的に MuJoCo Warp を用い、微分が必要な場合や小さなシーンを大量に並べる場合に MJX-JAX を用いる方針を示している。
