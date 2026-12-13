"""Programmatic model building and editing with mujoco.MjSpec.

Demonstrates:
    (a) Building a small model from scratch (bodies, joints, geoms, actuators,
        sensors, and an equality constraint sized with mujoco.mjNEQDATA).
    (b) Composing two Menagerie models: attaching Robotiq 2F-85 onto Franka Panda
        ('panda_nohand') at 'attachment_site', then adding a floor, table, and objects.
    (c) Editing parameters in MjSpec (body mass, joint damping) and calling
        spec.recompile(model, data) so simulation state carries over.
    (d) Exporting XML with spec.to_xml() to outputs/ and rendering a PNG still.

Run from the repository root:
    MUJOCO_GL=egl conda run --no-capture-output -n ai python 07_ecosystem/02_mjspec.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import mujoco_menagerie as mm
import numpy as np
from PIL import Image

from common.gif import make_camera
from common.paths import output_path


def build_from_scratch() -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    """(a) Build a closed-loop 2-body linkage with actuators, sensors, and equality."""
    spec = mujoco.MjSpec()
    spec.modelname = "scratch_linkage"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    spec.worldbody.add_light(pos=[0.0, -1.5, 2.0], dir=[0.0, 0.75, -1.0])
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[1.5, 1.5, 0.1],
        pos=[0.0, 0.0, -0.8],
        rgba=[0.85, 0.85, 0.85, 1.0],
    )

    link1 = spec.worldbody.add_body(name="link1", pos=[0.0, 0.0, 0.0])
    link1.add_joint(name="j1", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0], damping=[0.05, 0.0, 0.0])
    link1.add_geom(
        name="g1",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.3, 0.0, 0.0],
        size=[0.025, 0.0, 0.0],
        mass=0.8,
        rgba=[0.2, 0.45, 0.8, 1.0],
    )

    link2 = link1.add_body(name="link2", pos=[0.3, 0.0, 0.0])
    link2.add_joint(name="j2", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0], damping=[0.05, 0.0, 0.0])
    link2.add_geom(
        name="g2",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.25, 0.0, 0.0],
        size=[0.02, 0.0, 0.0],
        mass=0.5,
        rgba=[0.85, 0.45, 0.2, 1.0],
    )
    tip = link2.add_site(name="tip", pos=[0.25, 0.0, 0.0], size=[0.015, 0.0, 0.0])

    # Actuators (general affine position servo on j1, torque motor on j2).
    act1 = spec.add_actuator(name="servo1", target="j1", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act1.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act1.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act1.gainprm[0] = 30.0
    act1.biasprm[:3] = [0.0, -30.0, -3.0]

    act2 = spec.add_actuator(name="motor2", target="j2", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act2.gainprm[0] = 1.0

    # Sensors.
    spec.add_sensor(name="j1_pos", type=mujoco.mjtSensor.mjSENS_JOINTPOS, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname="j1")
    spec.add_sensor(name="tip_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tip")

    # Equality constraint: in MuJoCo 4.x mjNEQDATA increased from 11 to 12.
    # Always size eq_data using mujoco.mjNEQDATA rather than hardcoding 11.
    anchor = spec.worldbody.add_site(name="anchor", pos=[0.55, 0.0, 0.0], size=[0.015, 0.0, 0.0])
    eq_data = np.zeros(mujoco.mjNEQDATA, dtype=np.float64)
    eq = spec.add_equality(
        name="tip_pin",
        type=mujoco.mjtEq.mjEQ_CONNECT,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        name1=tip.name,
        name2=anchor.name,
        active=False,
        data=eq_data,
    )
    assert len(eq.data) == mujoco.mjNEQDATA

    model = spec.compile()
    data = mujoco.MjData(model)
    data.ctrl[0] = 0.4
    for _ in range(100):
        mujoco.mj_step(model, data)

    print("=== (a) Built from scratch ===")
    print(f"  mjNEQDATA={mujoco.mjNEQDATA}, neq={model.neq}, nq={model.nq}, nu={model.nu}, nsensordata={model.nsensordata}")
    print(f"  after 0.2 s: j1_pos={data.sensor('j1_pos').data[0]:.4f} rad, tip={np.round(data.sensor('tip_pos').data, 4)}")
    return spec, model


def compose_panda_robotiq() -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    """(b) Attach Robotiq 2F-85 onto Franka Panda ('panda_nohand') and add a table + objects."""
    arm_spec = mm.get("franka_emika_panda").spec("panda_nohand")
    grip_spec = mm.get("robotiq_2f85").spec("2f85")

    # Match solver options so spec.attach avoids an elliptic/pyramidal cone warning.
    arm_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm_spec.attach(grip_spec, site="attachment_site", prefix="gripper_")

    arm_spec.worldbody.add_light(pos=[0.4, -1.2, 2.2], dir=[-0.2, 0.6, -1.0])
    arm_spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.5, 2.5, 0.1],
        rgba=[0.86, 0.88, 0.90, 1.0],
    )

    table = arm_spec.worldbody.add_body(name="table", pos=[0.55, 0.0, 0.18])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.26, 0.36, 0.18],
        rgba=[0.58, 0.42, 0.26, 1.0],
    )

    cube = arm_spec.worldbody.add_body(name="red_cube", pos=[0.48, -0.08, 0.395])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.032, 0.032, 0.032],
        mass=0.08,
        rgba=[0.85, 0.22, 0.20, 1.0],
    )

    cyl = arm_spec.worldbody.add_body(name="blue_cylinder", pos=[0.52, 0.10, 0.40])
    cyl.add_freejoint(name="cyl_free")
    cyl.add_geom(
        name="cyl_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.025, 0.04, 0.0],
        mass=0.08,
        rgba=[0.20, 0.45, 0.85, 1.0],
    )

    model = arm_spec.compile()
    print("\n=== (b) Composed Panda + Robotiq 2F-85 + table/objects ===")
    print(f"  nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, neq={model.neq}")
    print(f"  eq_data shape={model.eq_data.shape} (length mjNEQDATA={mujoco.mjNEQDATA})")
    return arm_spec, model


def edit_and_recompile(spec: mujoco.MjSpec, model: mujoco.MjModel) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """(c) Step, edit link mass and joint damping in MjSpec, then recompile with state carry-over."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    for _ in range(150):
        mujoco.mj_step(model, data)

    link7 = spec.body("link7")
    j1 = spec.joint("joint1")
    old_mass = float(link7.mass)
    old_damp = float(j1.damping[0])

    link7.mass = old_mass * 2.0
    j1.damping[0] = old_damp + 1.5

    model_new, data_new = spec.recompile(model, data)

    j1_dof = int(model_new.joint("joint1").dofadr[0])
    new_mass = float(model_new.body("link7").mass[0])
    new_damp = float(model_new.dof_damping[j1_dof])
    q_diff = float(np.max(np.abs(data_new.qpos - data.qpos)))

    print("\n=== (c) Parameter edit & spec.recompile(model, data) ===")
    print(f"  time carried over    : before={data.time:.4f} s, after={data_new.time:.4f} s")
    print(f"  max |qpos_new - qpos|: {q_diff:.3e}")
    print(f"  link7 mass           : {old_mass:.4f} -> {new_mass:.4f} kg")
    print(f"  joint1 damping       : {old_damp:.4f} -> {new_damp:.4f} Nms/rad")

    # Step briefly after recompile to ensure the edited model simulates cleanly.
    for _ in range(100):
        mujoco.mj_step(model_new, data_new)
    print(f"  stepped after recompile to t={data_new.time:.4f} s")
    return model_new, data_new


def export_and_render(
    scratch_spec: mujoco.MjSpec,
    composed_spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """(d) Write XML files to outputs/ and render a PNG of the composed scene."""
    scratch_xml = output_path("07_mjspec_scratch.xml")
    composed_xml = output_path("07_mjspec_composed.xml")
    scratch_xml.write_text(scratch_spec.to_xml(), encoding="utf-8")
    composed_xml.write_text(composed_spec.to_xml(), encoding="utf-8")

    # Verify the scratch XML compiles back from string (it has no external mesh assets).
    roundtrip = mujoco.MjModel.from_xml_string(scratch_xml.read_text(encoding="utf-8"))

    cam = make_camera(lookat=(0.35, 0.0, 0.35), distance=1.55, azimuth=130.0, elevation=-22.0)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()

    png_path = output_path("07_mjspec_scene.png")
    Image.fromarray(rgb).save(png_path)

    print("\n=== (d) XML export & render ===")
    print(f"  scratch XML  : {scratch_xml} ({scratch_xml.stat().st_size} B, roundtrip nq={roundtrip.nq})")
    print(f"  composed XML : {composed_xml} ({composed_xml.stat().st_size} B)")
    print(f"  scene PNG    : {png_path}")


def main() -> None:
    scratch_spec, _ = build_from_scratch()
    composed_spec, model = compose_panda_robotiq()
    model_new, data_new = edit_and_recompile(composed_spec, model)
    export_and_render(scratch_spec, composed_spec, model_new, data_new)


if __name__ == "__main__":
    main()
