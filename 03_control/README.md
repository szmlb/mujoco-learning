# 03_control：モデルベース制御（予定）

02 章の運動方程式を使った制御則を扱う予定である。

- 関節空間の PD 制御と重力補償（`qfrc_bias` の利用）
- 計算トルク法：$\tau = M(q)\,(\ddot{q}_d + K_d \dot{e} + K_p e) + c(q,\dot{q})$
- 操作空間制御：${}^W J_E$ と $\Lambda = (J M^{-1} J^\top)^{-1}$ を用いた手先の力制御
- MuJoCo のアクチュエータモデル（`motor`, `position`, `velocity`, `general`）と、制御則をどこに実装するかの整理
