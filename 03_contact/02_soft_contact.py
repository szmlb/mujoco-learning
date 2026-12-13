"""Soft constraint model: impedance, solref/solimp, refsafe, and bounce.

Demonstrates and verifies MuJoCo's soft contact model on a frictionless
(condim=1) sphere on a plane:

    1. Soft constraint equations verified against mjData fields (efc_KBIP,
       efc_R, efc_aref, qacc):
           a_ref = -b v - k(r) r,   a_1 + d(r) (b v + k(r) r) = (1 - d(r)) a_0
       with d(r) from solimp = (dmin, dmax, width, midpoint, power) and
       positive solref = (timeconst, dampratio):
           b = 2 / (dmax * timeconst),   k(r) = d(r) / (dmax^2 * timeconst^2 * dampratio^2).
    2. Check 1 (static penetration): solve d(r) k(r) r = -(1 - d(r)) g numerically
       and compare with the simulated contact dist across timeconst, dmax, width.
    3. Check 2 (timeconst clamp): timeconst < 2 * timestep is clamped when
       the refsafe flag is enabled (default).
    4. Check 3 (bounce): measure restitution e = v_out / v_in vs dampratio,
       compare with the bilateral linear estimate exp(-zeta*pi/sqrt(1-zeta^2))
       and the unilateral detachment estimate, and demonstrate negative solref
       (-stiffness, -damping) for near-elastic collisions.

Run from the repository root:
    conda run -n ai python 03_contact/02_soft_contact.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

SOLIMP_DEFAULT = (0.9, 0.95, 0.001, 0.5, 2.0)


def impedance(violation: float, solimp: tuple[float, ...]) -> float:
    """Evaluate MuJoCo's piecewise-power sigmoid impedance d(r) for violation >= 0."""
    d0, dw, w, mid, p = solimp
    if w <= 0.0:
        return 0.5 * (d0 + dw)
    x = float(np.clip(violation / w, 0.0, 1.0))
    if x <= 0.0:
        y = 0.0
    elif x >= 1.0:
        y = 1.0
    elif p == 1.0:
        y = x
    elif x <= mid:
        y = (x**p) / (mid ** (p - 1.0))
    else:
        y = 1.0 - ((1.0 - x) ** p) / ((1.0 - mid) ** (p - 1.0))
    return d0 + y * (dw - d0)


def bisection(fn, lo: float, hi: float, tol: float = 1e-13, max_iter: int = 120) -> float:
    """Simple bisection root finder on [lo, hi] without external dependencies."""
    f_lo = fn(lo)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = fn(mid)
        if abs(f_mid) < tol or 0.5 * (hi - lo) < tol:
            return mid
        if (f_lo <= 0.0 and f_mid <= 0.0) or (f_lo >= 0.0 and f_mid >= 0.0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def predict_static_penetration(
    timeconst: float,
    dampratio: float,
    solimp: tuple[float, ...],
    g: float = 9.81,
) -> float:
    """Solve d(pen) * k(pen) * pen = (1 - d(pen)) * g for penetration > 0."""
    dmax = solimp[1]

    def residual(pen: float) -> float:
        d = impedance(pen, solimp)
        k = d / (dmax**2 * timeconst**2 * dampratio**2)
        return d * k * pen - (1.0 - d) * g

    return bisection(residual, 1e-12, 1.0)


def build_sphere_plane(
    *,
    timestep: float = 0.001,
    pos_z: float = 0.1,
    solref: str = "0.02 1",
    solimp: str = "0.9 0.95 0.001 0.5 2",
    refsafe: str = "enable",
) -> mujoco.MjModel:
    xml = f"""
    <mujoco>
      <option timestep="{timestep}">
        <flag refsafe="{refsafe}"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1" condim="1"
              solref="{solref}" solimp="{solimp}"/>
        <body name="ball" pos="0 0 {pos_z}">
          <freejoint/>
          <geom name="ball" type="sphere" size="0.1" mass="1.0" condim="1"
                solref="{solref}" solimp="{solimp}"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def section_verify_equations() -> None:
    print("== 1. Verify soft-constraint equations against mjData ==")
    solref = (0.02, 1.0)
    solimp = SOLIMP_DEFAULT
    model = build_sphere_plane(
        timestep=0.002,
        pos_z=0.0995,  # penetration = 0.0005 m = 0.5 * width
        solref=f"{solref[0]} {solref[1]}",
        solimp=" ".join(str(x) for x in solimp),
    )
    data = mujoco.MjData(model)
    data.qvel[2] = -1.0  # impact velocity along normal (z)
    mujoco.mj_forward(model, data)

    r = float(data.efc_pos[0])  # signed distance (-0.0005)
    v = float(data.qvel[2])     # normal velocity (-1.0)
    d_pred = impedance(-r, solimp)
    b_pred = 2.0 / (solimp[1] * solref[0])
    k0_pred = 1.0 / (solimp[1] ** 2 * solref[0] ** 2 * solref[1] ** 2)
    k_pred = d_pred * k0_pred
    a_ref_pred = -b_pred * v - k_pred * r

    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    J = data.efc_J.reshape(data.nefc, model.nv)
    A00 = float((J @ np.linalg.inv(M) @ J.T)[0, 0])
    R_pred = ((1.0 - d_pred) / d_pred) * A00

    a0 = float(model.opt.gravity[2])  # -9.81 m/s^2
    a1 = float(data.qacc[2])
    lhs = a1 + d_pred * (b_pred * v + k_pred * r)
    rhs = (1.0 - d_pred) * a0

    print(f"  r = {r:+.6f} m, v = {v:+.3f} m/s")
    print(f"  d(r)   : pred={d_pred:.8f}, efc_KBIP[2]={data.efc_KBIP[0, 2]:.8f}")
    print(f"  b      : pred={b_pred:.8f}, efc_KBIP[1]={data.efc_KBIP[0, 1]:.8f}")
    print(f"  k0     : pred={k0_pred:.8f}, efc_KBIP[0]={data.efc_KBIP[0, 0]:.8f}  (note: k(r) = d(r)*k0 = {k_pred:.4f})")
    print(f"  a_ref  : pred={a_ref_pred:.8f}, efc_aref={data.efc_aref[0]:.8f}")
    print(f"  R      : pred={R_pred:.8f}, efc_R={data.efc_R[0]:.8f}")
    print(f"  a1 + d(bv + kr) = {lhs:.10f}, (1 - d)a0 = {rhs:.10f}, |diff| = {abs(lhs - rhs):.2e}")


def section_static_penetration() -> None:
    print("\n== 2. Check 1: Static equilibrium penetration (predicted vs simulated) ==")
    print("  [Sweep timeconst with default solimp = (0.9, 0.95, 0.001, 0.5, 2)]")
    print("  timeconst |   pred [m]   |   sim [m]    | rel_err")
    for tc in [0.005, 0.01, 0.02, 0.05, 0.10]:
        model = build_sphere_plane(timestep=0.001, pos_z=0.1, solref=f"{tc} 1")
        data = mujoco.MjData(model)
        for _ in range(4000):
            mujoco.mj_step(model, data)
        sim_pen = -float(data.contact[0].dist)
        pred_pen = predict_static_penetration(tc, 1.0, SOLIMP_DEFAULT)
        rel_err = abs(pred_pen - sim_pen) / pred_pen
        print(f"  {tc:9.3f} | {pred_pen:12.6e} | {sim_pen:12.6e} | {rel_err:.2e}")

    print("\n  [Sweep solimp (dmax, width) with timeconst = 0.02, dmin = 0.85]")
    print("   dmax |  width  |   pred [m]   |   sim [m]    | rel_err")
    for dmax, width in [(0.90, 0.001), (0.95, 0.001), (0.99, 0.001), (0.95, 0.010)]:
        si = (0.85, dmax, width, 0.5, 2.0)
        model = build_sphere_plane(
            timestep=0.001,
            pos_z=0.1,
            solref="0.02 1",
            solimp=" ".join(str(x) for x in si),
        )
        data = mujoco.MjData(model)
        for _ in range(4000):
            mujoco.mj_step(model, data)
        sim_pen = -float(data.contact[0].dist)
        pred_pen = predict_static_penetration(0.02, 1.0, si)
        rel_err = abs(pred_pen - sim_pen) / pred_pen
        print(f"  {dmax:5.2f} | {width:7.4f} | {pred_pen:12.6e} | {sim_pen:12.6e} | {rel_err:.2e}")


def section_refsafe_clamp() -> None:
    print("\n== 3. Check 2: timeconst < 2 * timestep clamp (refsafe flag) ==")
    dt = 0.002
    print(f"  timestep = {dt:.4f} s -> 2 * timestep = {2 * dt:.4f} s, requested solref = (0.001, 1.0)")
    for refsafe in ["enable", "disable"]:
        # Read effective KBIP directly at a fixed penetration of 0.0005 m.
        probe_model = build_sphere_plane(timestep=dt, pos_z=0.0995, solref="0.001 1.0", refsafe=refsafe)
        probe_data = mujoco.MjData(probe_model)
        mujoco.mj_forward(probe_model, probe_data)
        k0, b, _, _ = probe_data.efc_KBIP[0]
        tc_eff = 2.0 / (SOLIMP_DEFAULT[1] * b)

        # Simulate starting at rest on the plane (z = 0.1) for 200 steps (0.4 s).
        model = build_sphere_plane(timestep=dt, pos_z=0.1, solref="0.001 1.0", refsafe=refsafe)
        data = mujoco.MjData(model)
        max_z = float(data.qpos[2])
        for _ in range(200):
            mujoco.mj_step(model, data)
            max_z = max(max_z, float(data.qpos[2]))
        if data.ncon > 0 and data.contact[0].efc_address >= 0:
            sim_str = f"settled pen = {-data.contact[0].dist:.3e} m"
        else:
            sim_str = f"UNSTABLE (bounced off plane, max z = {max_z:.4f} m)"
        print(
            f"  refsafe={refsafe:7s}: effective tc={tc_eff:.4f} s, "
            f"k0={k0:9.1f}, b={b:7.2f}, {sim_str}"
        )


def measure_bounce(model: mujoco.MjModel, max_time: float = 2.0) -> tuple[float, float, float]:
    """Drop sphere and return (v_in, v_out, e = v_out / v_in)."""
    data = mujoco.MjData(model)
    nstep = int(max_time / model.opt.timestep)
    v_in = 0.0
    v_out = 0.0
    in_contact = False
    for _ in range(nstep):
        vz_prev = float(data.qvel[2])
        mujoco.mj_step(model, data)
        if data.ncon > 0 and not in_contact:
            in_contact = True
            v_in = -vz_prev
        elif in_contact and data.ncon == 0:
            v_out = float(data.qvel[2])
            break
    e = v_out / v_in if v_in > 0.0 else 0.0
    return v_in, v_out, e


def unilateral_restitution(zeta: float) -> float:
    """Analytical restitution of an unforced unilateral linear spring-damper (f_n >= 0)."""
    if zeta >= 1.0:
        return float(np.exp(-2.0)) if abs(zeta - 1.0) < 1e-12 else 0.0
    wd = float(np.sqrt(1.0 - zeta**2))
    if zeta < 1.0 / np.sqrt(2.0):
        phi = np.pi - float(np.arctan2(2.0 * zeta * wd, 1.0 - 2.0 * zeta**2))
    else:
        phi = float(np.arctan2(2.0 * zeta * wd, 2.0 * zeta**2 - 1.0))
    t_star = phi / wd
    return float(abs(-np.exp(-zeta * t_star) * (np.cos(phi) - (zeta / wd) * np.sin(phi))))


def section_bounce() -> None:
    print("\n== 4. Check 3: Bounce restitution vs dampratio and negative solref ==")
    # Drop from z = 0.6 m (ball radius = 0.1 m -> 0.5 m drop height, v_in ~ 3.132 m/s).
    print("  [Positive solref: timeconst = 0.02 s, timestep = 0.0005 s vs 0.002 s]")
    print("  zeta | e_bilateral | e_unilateral | e_sim(dt=0.5ms) | e_sim(dt=2ms)")
    for zeta in [0.05, 0.10, 0.20, 0.40, 0.70, 1.00]:
        e_bi = float(np.exp(-zeta * np.pi / np.sqrt(1.0 - zeta**2))) if zeta < 1.0 else 0.0
        e_uni = unilateral_restitution(zeta)
        _, _, e_fine = measure_bounce(
            build_sphere_plane(timestep=0.0005, pos_z=0.6, solref=f"0.02 {zeta}")
        )
        _, _, e_coarse = measure_bounce(
            build_sphere_plane(timestep=0.002, pos_z=0.6, solref=f"0.02 {zeta}")
        )
        print(f"  {zeta:4.2f} | {e_bi:11.4f} | {e_uni:12.4f} | {e_fine:15.4f} | {e_coarse:13.4f}")

    print("\n  [Near-elastic comparison: positive solref (small zeta) vs negative (-stiffness, -damping)]")
    for label, sr in [
        ("pos (0.02, 0.01)  [dt*wn=2.5 -> unstable]", "0.02 0.01"),
        ("neg (-5000, -1.0) [decoupled k, b]", "-5000 -1.0"),
        ("neg (-5000, -0.01)[near-zero damping]", "-5000 -0.01"),
    ]:
        m = build_sphere_plane(timestep=0.0005, pos_z=0.6, solref=sr)
        v_in, v_out, e = measure_bounce(m)
        print(f"  {label:44s}: v_in={v_in:.3f}, v_out={v_out:.3f}, e={e:.4f}")


def main() -> None:
    section_verify_equations()
    section_static_penetration()
    section_refsafe_clamp()
    section_bounce()


if __name__ == "__main__":
    main()
