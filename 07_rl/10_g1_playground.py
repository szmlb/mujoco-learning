"""Train Brax PPO on MuJoCo Playground's G1JoystickFlatTerrain (Unitree G1).

Uses locomotion_params.brax_ppo_config("G1JoystickFlatTerrain") with the
full 200M-step default and MJX-Warp solver overflow warnings masked off
(g1_mjx uses iterations=3, ls_iterations=5).

Saves:
  - outputs/07_g1_params
  - outputs/07_g1_curve.png
  - outputs/07_g1.gif

Run from the repository root:
    MUJOCO_GL=egl python 07_rl/10_g1_playground.py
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
        "G1JoystickFlatTerrain",
        label="G1",
        default_prefix="07_g1",
        rollout_cmd=(0.5, 0.0, 0.0),
        mask_overflow=True,
    )


if __name__ == "__main__":
    main()
