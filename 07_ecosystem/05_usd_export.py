"""Export a MuJoCo simulation trajectory to OpenUSD and verify transforms with pxr.

Exports a short contact-rich rollout of models/box_pile.xml using
mujoco.usd.exporter.USDExporter, saves outputs/07_box_pile.usda, re-opens the
stage with pxr.Usd.Stage.Open, prints prim counts and time codes, and verifies
that USD Xform transforms match recorded mjData.xpos / mjData.xquat.

Run from the repository root:
    conda run --no-capture-output -n ai python 07_ecosystem/05_usd_export.py
"""

from __future__ import annotations

import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from mujoco.usd import MjcPhysics
from mujoco.usd import exporter as usd_exporter
from pxr import Usd, UsdGeom

from common.paths import OUTPUTS_DIR, model_path, output_path

N_FRAMES = 60
STEPS_PER_FRAME = 4  # box_pile.xml dt=0.005 s -> 20 ms/frame (50 Hz), 1.2 s total


def quat_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    """Minimum Euclidean distance between unit quaternions accounting for q == -q."""
    return float(min(np.linalg.norm(q1 - q2), np.linalg.norm(q1 + q2)))


def export_box_pile() -> tuple[Path, mujoco.MjModel, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Simulate box_pile.xml, export USD frames, and record ground-truth body poses."""
    model = mujoco.MjModel.from_xml_path(model_path("box_pile.xml"))
    data = mujoco.MjData(model)

    export_dir_name = "07_usd_box_pile"
    OUTPUTS_DIR.mkdir(exist_ok=True)
    exp = usd_exporter.USDExporter(
        model=model,
        output_directory=export_dir_name,
        output_directory_root=str(OUTPUTS_DIR),
        verbose=False,
    )

    recorded_poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for frame_idx in range(N_FRAMES):
        for _ in range(STEPS_PER_FRAME):
            mujoco.mj_step(model, data)
        exp.update_scene(data=data)
        # USDExporter assigns frame indices 0..N_FRAMES-1 internally via self.updates.
        recorded_poses[frame_idx] = (data.xpos.copy(), data.xquat.copy())

    exp.add_light(pos=[0.0, 0.0, 0.0], intensity=1500, light_type="dome")
    exp.save_scene(filetype="usda")

    exported_frame = OUTPUTS_DIR / export_dir_name / "frames" / f"frame_{exp.frame_count}.usda"
    usda_out = output_path("07_box_pile.usda")
    shutil.copyfile(exported_frame, usda_out)
    print(f"Exported USD stage : {usda_out} ({usda_out.stat().st_size / 1024:.1f} KB)")
    return usda_out, model, recorded_poses


def inspect_and_verify_usd(
    usda_path: Path,
    model: mujoco.MjModel,
    recorded_poses: dict[int, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Re-open the USDA stage with pxr and verify prim structure and body transforms."""
    stage = Usd.Stage.Open(str(usda_path))
    prims = list(stage.Traverse())
    type_counts = Counter(p.GetTypeName() or "<Typeless>" for p in prims)

    print("\n=== OpenUSD Stage Inspection (pxr.Usd) ===")
    print(f"  Usd version        : {Usd.GetVersion()}")
    print(f"  upAxis             : {UsdGeom.GetStageUpAxis(stage)}")
    print(f"  timeCodes          : start={stage.GetStartTimeCode()}, end={stage.GetEndTimeCode()}, "
          f"fps={stage.GetTimeCodesPerSecond()}")
    print(f"  total prims        : {len(prims)}")
    print(f"  prim types         : {dict(sorted(type_counts.items()))}")

    # In box_pile.xml each box body i (1..32) has exactly one box geom (geom_id == i, since floor is geom 0).
    # USDExporter names geom Xforms as /World/Mesh_Xform_None_id<geom_id>_geom.
    check_bodies = [1, 16, 32]
    check_frames = [0, 20, 40, N_FRAMES - 1]

    print("\n=== Transform Verification: USD Xform vs mjData.xpos / mjData.xquat ===")
    max_pos_err = 0.0
    max_quat_err = 0.0
    for body_id in check_bodies:
        geom_id = int(model.body_geomadr[body_id])
        prim_path = f"/World/Mesh_Xform_None_id{geom_id}_geom"
        prim = stage.GetPrimAtPath(prim_path)
        assert prim.IsValid(), f"Missing prim {prim_path}"
        xformable = UsdGeom.Xformable(prim)

        for frame_idx in check_frames:
            mat4 = xformable.ComputeLocalToWorldTransform(Usd.TimeCode(frame_idx))
            t_usd = np.array(mat4.ExtractTranslation(), dtype=np.float64)
            rot_q = mat4.ExtractRotationQuat()
            q_usd = np.array([rot_q.GetReal(), *rot_q.GetImaginary()], dtype=np.float64)

            xpos_mj, xquat_mj = recorded_poses[frame_idx]
            pos_err = float(np.linalg.norm(t_usd - xpos_mj[body_id]))
            q_err = quat_distance(q_usd, xquat_mj[body_id])
            max_pos_err = max(max_pos_err, pos_err)
            max_quat_err = max(max_quat_err, q_err)

            if body_id == 1:
                print(
                    f"  body={body_id:2d} frame={frame_idx:2d}: "
                    f"usd_pos={np.round(t_usd, 4)}, pos_err={pos_err:.2e} m, quat_err={q_err:.2e}"
                )

    print(f"Max error across {len(check_bodies)} bodies x {len(check_frames)} frames: "
          f"pos={max_pos_err:.2e} m, quat={max_quat_err:.2e}")
    print(f"Available MjcPhysics schema classes (mujoco-usd): {len([a for a in dir(MjcPhysics) if not a.startswith('_')])} symbols")


def main() -> None:
    usda_path, model, recorded_poses = export_box_pile()
    inspect_and_verify_usd(usda_path, model, recorded_poses)


if __name__ == "__main__":
    main()
