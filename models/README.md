# models

本レポジトリのサンプルが共通で使う MJCF モデルである。いずれも学習用に最小限の要素で書いている。

| ファイル | 内容 | 自由度 |
| --- | --- | --- |
| `pendulum.xml` | 質量のない棒の先に質点を付けた単振り子。トルク入力 1 つ | 1 |
| `cartpole.xml` | レール上の台車と自由に回転する棒。台車への力入力 1 つ | 2 |
| `arm3.xml` | $x$-$z$ 平面内で動く 3 リンクアーム。各関節にトルク入力（03 章の制御則用） | 3 |
| `box_pile.xml` | 床に落とす 32 個の箱。接触の多いベンチマーク用 | 192 |

より実用的なロボットモデルは [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) を参照する（07_ecosystem で扱う）。
