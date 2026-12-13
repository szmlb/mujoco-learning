"""Train Brax PPO on MuJoCo Playground's Go1JoystickFlatTerrain (Unitree Go1).

Uses locomotion_params.brax_ppo_config("Go1JoystickFlatTerrain") with the
full 200M-step default (which finishes in ~6-8 minutes on an RTX 5070 once the
MJX-Warp per-step solver convergence warning is masked off).

Saves:
  - outputs/07_go1_params
  - outputs/07_go1_curve.png
  - outputs/07_go1.gif

Run from the repository root:
    MUJOCO_GL=egl python 07_rl/09_go1_playground.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playground_locomotion import run_playground_ppo


def main() -> None:
    run_playground_ppo(
        "Go1JoystickFlatTerrain",
        label="Go1",
        default_prefix="07_go1",
        rollout_cmd=(1.0, 0.0, 0.2),
        mask_overflow=True,
    )


if __name__ == "__main__":
    main()
