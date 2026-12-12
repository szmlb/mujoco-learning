# 06_rl：並列シミュレーションと強化学習（予定）

## 予定する内容

1. Gymnasium 形式の環境を MuJoCo で自作する（観測、報酬、終了条件、`step` と `reset`）
2. `mujoco.batch` でベクトル化した環境を作り、終了したエピソードだけを `reset(ids=...)` で戻す
3. PyTorch で PPO を最小構成で実装し、台車と振り子の振り上げを学習する（CPU）
4. `expand` によるドメインランダム化と、方策の頑健性の評価
5. MuJoCo Playground（MJX / MuJoCo Warp）で GPU 上の大規模並列学習を行う（GPU）
6. sim-to-real に向けた論点の整理

04 章の予測サンプリングとの比較を通じて、オンライン最適化と学習済み方策の違いも考察する。
