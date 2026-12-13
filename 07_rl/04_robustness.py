"""Robustness to model error: success rate versus pole mass.

Compares the nominal policy (trained with the nominal mass) and the
domain-randomized policy (trained with --mass-scale 2.0), if present.

Run from the repository root:
    python 07_rl/02_train_ppo.py --mass-scale 2.0
    python 07_rl/04_robustness.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from batch_env import BatchCartPoleSwingUp
from cartpole_env import EPISODE_STEPS
from common.paths import output_path

# Module names starting with a digit cannot be imported with `import`.
load_policy = importlib.import_module("03_evaluate").load_policy
UPRIGHT_TOL = 0.2
MASS_SCALES = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
EPISODES_PER_SCALE = 32


def success_rate(act, scale: float) -> float:
    """Fraction of episodes that end upright with the pole mass scaled."""
    env = BatchCartPoleSwingUp(EPISODES_PER_SCALE, seed=7)
    obs = env.reset()
    # Override the pole mass after the reset (the env itself does not randomize).
    env.set_pole_mass(np.full(EPISODES_PER_SCALE, env.nominal_pole_mass * scale))
    last = []
    for t in range(EPISODE_STEPS - 1):
        obs, *_ = env.step(act(obs))
        if t >= EPISODE_STEPS - 51:  # last 1 s
            last.append(np.abs(np.arctan2(obs[:, 2], obs[:, 1])))
    return float(np.all(np.array(last) < UPRIGHT_TOL, axis=0).mean())


def main() -> None:
    policies = {"nominal": "07_ppo_cartpole.pt", "domain randomized": "07_ppo_cartpole_dr.pt"}
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, name in policies.items():
        if not output_path(name).exists():
            print(f"skip {label}: {name} not found")
            continue
        act = load_policy(name)
        rates = [success_rate(act, s) for s in MASS_SCALES]
        print(f"{label:>18}: " + "  ".join(f"x{s:g}={r:.0%}" for s, r in zip(MASS_SCALES, rates)))
        ax.plot(MASS_SCALES, rates, marker="o", label=label)
    ax.axvspan(0.5, 2.0, color="gray", alpha=0.15, label="training range (DR)")
    ax.set_xscale("log")
    ax.set_xticks(MASS_SCALES, [f"{s:g}" for s in MASS_SCALES])
    ax.set_xlabel("pole mass / nominal")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()
    out = output_path("07_robustness.png")
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
