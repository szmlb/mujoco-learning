"""Collision filtering, mjContact layout, force balance, and margin/gap.

Demonstrates four core mechanics of MuJoCo collision detection:

    1. Collision filtering: contype/conaffinity bitmask rule, parent-child
       exclusion, <exclude>, and explicit <pair> overrides.
    2. mjContact fields: geom1/geom2, dist, pos, frame (row 0 = normal from
       geom1 to geom2), dim, efc_address, and mj_contactForce vs efc_force.
    3. Force balance at rest: a sphere (1 contact) and a box (4 corner contacts)
       resting on a plane, comparing sum of normal forces with m * g.
    4. margin and gap (MuJoCo 4.1.0 semantics): detection occurs for
       dist < margin + gap, while constraint forces activate only for
       dist < margin (includemargin = margin).

Run from the repository root:
    conda run -n ai python 08_contact/01_collision_detection.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np


def _contact_pairs(model: mujoco.MjModel, data: mujoco.MjData) -> list[str]:
    return [
        f"{model.geom(c.geom1).name}-{model.geom(c.geom2).name}"
        for c in data.contact[: data.ncon]
    ]


def section_filtering() -> None:
    print("== 1. Collision filtering (contype/conaffinity, parent-child, exclude, pair) ==")
    # floor: (1, 1)
    # parent: (1, 1) touches floor; child: (1, 1) overlaps parent and touches floor
    # g_disjoint: (2, 2) shares no bits with floor (1, 1)
    # g_oneway: (2, 1) matches floor via (floor.contype & g_oneway.conaffinity) != 0
    base_body = """
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1" contype="1" conaffinity="1"/>
        <body name="parent" pos="0 0 0.10">
          <freejoint/>
          <geom name="g_parent" type="sphere" size="0.12" mass="1" contype="1" conaffinity="1"/>
          <body name="child" pos="0.15 0 0">
            <joint type="hinge" axis="0 1 0"/>
            <geom name="g_child" type="sphere" size="0.10" mass="1" contype="1" conaffinity="1"/>
          </body>
        </body>
        <body name="disjoint" pos="1.0 0 0.08">
          <freejoint/>
          <geom name="g_disjoint" type="sphere" size="0.10" mass="1" contype="2" conaffinity="2"/>
        </body>
        <body name="oneway" pos="-1.0 0 0.08">
          <freejoint/>
          <geom name="g_oneway" type="sphere" size="0.10" mass="1" contype="2" conaffinity="1"/>
        </body>
      </worldbody>
    """
    cases = [
        ("baseline (bitmask + parent-child)", ""),
        ("explicit <pair> overrides parent-child", '<contact><pair geom1="g_parent" geom2="g_child"/></contact>'),
        ("explicit <pair> overrides bitmask", '<contact><pair geom1="floor" geom2="g_disjoint"/></contact>'),
        ("<exclude> world-parent", '<contact><exclude body1="world" body2="parent"/></contact>'),
        ("<exclude> + <pair> (pair wins)", '<contact><exclude body1="world" body2="parent"/><pair geom1="floor" geom2="g_parent"/></contact>'),
    ]
    for label, contact_xml in cases:
        xml = f"<mujoco>{base_body}{contact_xml}</mujoco>"
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        print(f"  {label:38s}: ncon={data.ncon}, pairs={_contact_pairs(model, data)}")


def section_contact_fields_and_balance() -> None:
    print("\n== 2. mjContact fields, mj_contactForce vs efc_force, and resting force balance ==")
    for cone in ["pyramidal", "elliptic"]:
        xml = f"""
        <mujoco>
          <option timestep="0.002" cone="{cone}"/>
          <worldbody>
            <geom name="floor" type="plane" size="2 2 0.1"/>
            <body name="ball" pos="-0.5 0 0.15">
              <freejoint/>
              <geom name="g_ball" type="sphere" size="0.1" mass="1.5"/>
            </body>
            <body name="box" pos="0.5 0 0.15">
              <freejoint/>
              <geom name="g_box" type="box" size="0.1 0.1 0.05" mass="2.0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        for _ in range(1000):  # 2.0 s to settle cleanly
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        print(f"  [cone={cone}] ncon={data.ncon}, nefc={data.nefc}, is_pyramidal={mujoco.mj_isPyramidal(model)}")
        ball_fn = 0.0
        box_fn = 0.0
        box_ncon = 0
        cf = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            g1 = model.geom(c.geom1).name
            g2 = model.geom(c.geom2).name
            mujoco.mj_contactForce(model, data, i, cf)
            # Determine raw efc_force slice length for this contact:
            # elliptic has dim rows; pyramidal has 2*(dim-1) rows when dim > 1.
            nrow = 1 if c.dim == 1 else (2 * (c.dim - 1) if mujoco.mj_isPyramidal(model) else c.dim)
            raw = data.efc_force[c.efc_address : c.efc_address + nrow]
            if g2 == "g_ball" or g1 == "g_ball":
                ball_fn += cf[0]
            if g2 == "g_box" or g1 == "g_box":
                box_fn += cf[0]
                box_ncon += 1
            if i in (0, 1):  # print first sphere contact and first box corner contact
                frame = c.frame.reshape(3, 3)
                print(
                    f"    contact[{i}] {g1}->{g2}: dim={c.dim}, dist={c.dist:+.6e}, "
                    f"pos=({c.pos[0]:+.3f},{c.pos[1]:+.3f},{c.pos[2]:.4f}), "
                    f"normal={np.round(frame[0], 3)}, efc_adr={c.efc_address}"
                )
                print(
                    f"      mj_contactForce[:3]={np.round(cf[:3], 4)}, "
                    f"efc_force(len={nrow})={np.round(raw, 4)}, sum(efc_force)={raw.sum():.4f}"
                )

        g = -model.opt.gravity[2]
        print(f"    sphere: contacts={data.ncon - box_ncon}, sum(fn)={ball_fn:.6f} N, m*g={1.5 * g:.6f} N")
        print(f"    box   : contacts={box_ncon}, sum(fn)={box_fn:.6f} N, m*g={2.0 * g:.6f} N")


def section_margin_and_gap() -> None:
    print("\n== 3. margin and gap thresholds (MuJoCo 4.1.0) ==")
    # Sphere radius = 0.1 m; floor at z = 0. So surface separation dist = z - 0.1.
    # Floor has margin = 0.01 m, gap = 0.005 m -> detection at dist < 0.015, force at dist < 0.010.
    xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1" margin="0.01" gap="0.005" condim="1"/>
        <body name="ball" pos="0 0 0.12">
          <freejoint/>
          <geom name="ball" type="sphere" size="0.1" mass="1.0" condim="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    cf = np.zeros(6)
    print(f"  floor margin={model.geom_margin[0]:.4f} m, gap={model.geom_gap[0]:.4f} m")
    print("  height_z | geom_dist | ncon | nefc | efc_adr | includemargin | normal_force [N]")
    for dist in [0.016, 0.014, 0.011, 0.009, 0.005, 0.000, -0.001]:
        z = 0.1 + dist
        data.qpos[2] = z
        mujoco.mj_forward(model, data)
        if data.ncon > 0:
            c = data.contact[0]
            efc_adr = int(c.efc_address)
            incl = float(c.includemargin)
            mujoco.mj_contactForce(model, data, 0, cf)
            fn = float(cf[0]) if efc_adr >= 0 else 0.0
            cdist = float(c.dist)
        else:
            efc_adr = -99
            incl = float("nan")
            fn = 0.0
            cdist = dist
        adr_str = f"{efc_adr:7d}" if efc_adr != -99 else "      -"
        incl_str = f"{incl:13.4f}" if not np.isnan(incl) else "            -"
        print(f"  {z:8.4f} | {cdist:+9.4f} | {data.ncon:4d} | {data.nefc:4d} | {adr_str} | {incl_str} | {fn:16.4f}")


def main() -> None:
    section_filtering()
    section_contact_fields_and_balance()
    section_margin_and_gap()


if __name__ == "__main__":
    main()
