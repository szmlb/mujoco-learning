"""Explore MuJoCo Menagerie robots: catalog, model stats, keyframes, and rendering.

Demonstrates:
    1. Inspecting the bundled registry without network I/O (names, robots, categories).
    2. Cache layout and lazy downloading (~/.cache/mujoco_menagerie/models/<name>-<oid16>/).
    3. Loading 3 representative robots: Franka Emika Panda (7-DoF arm + gripper),
       Unitree Go1 (quadruped), and Unitree G1 (humanoid).
    4. Summarizing nq/nv/nu/nbody/ngeom, actuator gain/bias/dyn types, and keyframes.
    5. Stepping briefly from each robot's home/stand keyframe and rendering PNG stills.

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 07_ecosystem/01_menagerie.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import mujoco_menagerie as mm
import numpy as np
from PIL import Image

from common.gif import make_camera
from common.paths import output_path

TARGETS = [
    {
        "name": "franka_emika_panda",
        "key": "home",
        "camera": {"lookat": (0.25, 0.0, 0.4), "distance": 1.7, "azimuth": 135.0, "elevation": -20.0},
    },
    {
        "name": "unitree_go1",
        "key": "home",
        "camera": {"lookat": (0.0, 0.0, 0.25), "distance": 1.25, "azimuth": 135.0, "elevation": -20.0},
    },
    {
        "name": "unitree_g1",
        "key": "stand",
        "camera": {"lookat": (0.0, 0.0, 0.72), "distance": 2.2, "azimuth": 135.0, "elevation": -15.0},
    },
]


def summarize_registry() -> None:
    """Print catalog counts by category and cache location without downloading."""
    all_robots = mm.robots()
    by_cat = Counter(r.category for r in all_robots)
    cache = mm.Cache()
    cached = [r.name for r in all_robots if cache.is_cached(r)]
    print(f"mujoco_menagerie version : {mm.__version__} (commit {mm.commit()[:12]})")
    print(f"Total registered robots  : {len(all_robots)}")
    print(f"Categories               : {dict(sorted(by_cat.items()))}")
    print(f"Cache directory          : {cache.dir}")
    print(f"Currently cached ({len(cached):2d})   : {cached}")
    print("Sample robot names       :", ", ".join(mm.names()[:12]), "...")


def describe_actuators(model: mujoco.MjModel) -> str:
    """Return a concise breakdown of actuator gain/bias/dynamics types."""
    combos = Counter()
    for i in range(model.nu):
        trn = mujoco.mjtTrn(model.actuator_trntype[i]).name.replace("mjTRN_", "")
        dyn = mujoco.mjtDyn(model.actuator_dyntype[i]).name.replace("mjDYN_", "")
        gain = mujoco.mjtGain(model.actuator_gaintype[i]).name.replace("mjGAIN_", "")
        bias = mujoco.mjtBias(model.actuator_biastype[i]).name.replace("mjBIAS_", "")
        combos[f"{trn}/{dyn}/{gain}/{bias}"] += 1
    return ", ".join(f"{k} x{v}" for k, v in combos.items())


def inspect_and_render(spec: dict, nstep: int = 250) -> Path:
    """Load one Menagerie robot, print stats, step from its keyframe, and save a PNG."""
    name = spec["name"]
    robot = mm.get(name)
    model_dir = robot.path()  # downloads into ~/.cache/mujoco_menagerie on first use
    model = mm.load(name)
    data = mujoco.MjData(model)

    key_id = model.key(spec["key"]).id
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    qpos0 = data.qpos.copy()

    # Step briefly using the keyframe's control setpoint (set by mj_resetDataKeyframe).
    for _ in range(nstep):
        mujoco.mj_step(model, data)

    q_drift = float(np.linalg.norm(data.qpos - qpos0))
    int_name = mujoco.mjtIntegrator(model.opt.integrator).name.replace("mjINT_", "")
    keys = [model.key(k).name for k in range(model.nkey)]

    print(f"\n=== {name} ({robot.display_name}, category={robot.category}) ===")
    print(f"  license    : {robot.license}")
    print(f"  entry_pts  : {robot.entry_names} (default_scene={robot.default_scene})")
    print(f"  cached at  : {model_dir}")
    print(f"  dims       : nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, ngeom={model.ngeom}")
    print(f"  integrator : {int_name}, dt={model.opt.timestep * 1000:.2f} ms")
    print(f"  actuators  : {describe_actuators(model)}")
    print(f"  keyframes  : {keys}")
    print(f"  after {nstep} steps ({data.time:.3f} s) from '{spec['key']}': ||q - q0|| = {q_drift:.4e}")

    cam = make_camera(**spec["camera"])
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()

    out = output_path(f"07_menagerie_{name}.png")
    Image.fromarray(rgb).save(out)
    print(f"  saved      : {out}")
    return out


def main() -> None:
    summarize_registry()
    for spec in TARGETS:
        inspect_and_render(spec)


if __name__ == "__main__":
    main()
