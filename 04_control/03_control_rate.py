"""Control period versus simulation time step: where the PD loop runs matters.

A learned policy or a planner usually runs much slower than the physics
(ctrl_dt = 20 ms against timestep = 1 ms in chapter 07). The command is held
constant between control instants (zero-order hold, "frame skip"). This
sample tracks the same joint trajectory on models/arm3.xml with gravity
compensated in MJCF (body gravcomp) and compares two places for the PD loop:

    (a) python    motor actuators; tau = Kp (q_d - q) - Kv qvel is computed
                  in Python only at control instants and held for N steps
    (b) position  position actuators (kp, kv); only the setpoint q_d is
                  updated at control instants, the PD force is recomputed by
                  MuJoCo at every physics step

for decimations N = ctrl_dt / timestep from 1 to 60.

Run from the repository root:
    python 04_control/03_control_rate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from common.paths import model_path, output_path

OFFSET = np.array([0.1, -0.1, 0.1])
AMP = np.array([0.5, 0.4, 0.6])
OMEGA = np.array([1.0, 1.5, 2.0])
WN = 20.0  # target closed-loop natural frequency [rad/s] of each joint
DURATION = 4.0
DECIMATIONS = [1, 2, 5, 10, 20, 30, 40, 60]
DIVERGED = 10.0  # |q| above this [rad] counts as diverged


def build(kind: str) -> mujoco.MjModel:
    """arm3.xml with gravcomp on every link and either motors or position servos."""
    spec = mujoco.MjSpec.from_file(model_path("arm3.xml"))
    for body in spec.bodies:
        if body.name.startswith("link"):
            body.gravcomp = 1.0
    if kind == "position":
        kp, kv = gains()
        for j, act in enumerate(spec.actuators):
            act.set_to_position(kp=kp[j], kv=kv[j])
    return spec.compile()


def gains() -> tuple[np.ndarray, np.ndarray]:
    """Per-joint kp = wn^2 m_jj and kv = 2 wn m_jj with m_jj = diag(M(q_home))."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    m = np.diag(mass)
    return WN**2 * m, 2.0 * WN * m


def zoh_spectral_radius(ctrl_dt: float) -> float:
    """Spectral radius of the discrete closed loop of (a), linearized at q_home.

    With gravity compensated, the arm near q_home is the double integrator
    qacc = M^-1 tau. Holding tau for ctrl_dt gives exactly
    x+ = Ad x + Bd tau with Ad = [[I, T I], [0, I]], Bd = [[T^2/2 M^-1], [T M^-1]],
    and tau = -[Kp, Kv] x. The loop is stable if the radius is below 1.
    """
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    minv = np.linalg.inv(mass)
    n, t, eye = model.nv, ctrl_dt, np.eye(model.nv)
    ad = np.block([[eye, t * eye], [np.zeros((n, n)), eye]])
    bd = np.vstack([0.5 * t**2 * minv, t * minv])
    kp, kv = gains()
    k = np.hstack([np.diag(kp), np.diag(kv)])
    return float(np.max(np.abs(np.linalg.eigvals(ad - bd @ k))))


def effective_inertia() -> tuple[np.ndarray, np.ndarray]:
    """Return (diag(M), 1 / diag(M^-1)) at q_home."""
    model = mujoco.MjModel.from_xml_path(model_path("arm3.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    return np.diag(mass), 1.0 / np.diag(np.linalg.inv(mass))


def reference(q_home: np.ndarray, t: float) -> np.ndarray:
    return q_home + OFFSET + AMP * np.sin(OMEGA * t)


def simulate(kind: str, decimation: int) -> dict:
    """Track the reference with the PD loop in Python or in the actuator."""
    model = build(kind)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    q_home = data.qpos.copy()
    kp, kv = gains()

    nstep = int(DURATION / model.opt.timestep)
    log = {"t": np.zeros(nstep), "e": np.full((nstep, 3), np.nan), "q": np.full((nstep, 3), np.nan)}
    for k in range(nstep):
        mujoco.mj_step1(model, data)
        if k % decimation == 0:
            # Control instant: read the state, compute and hold the command.
            q_d = reference(q_home, data.time)
            if kind == "python":
                data.ctrl[:] = kp * (q_d - data.qpos) - kv * data.qvel
            else:
                data.ctrl[:] = q_d
        log["t"][k] = data.time
        log["e"][k] = reference(q_home, data.time) - data.qpos
        log["q"][k] = data.qpos
        mujoco.mj_step2(model, data)
        if not np.all(np.abs(data.qpos) < DIVERGED):
            log["diverged_at"] = data.time
            break
    return log


def rms_after(log: dict, t0: float = 1.0) -> np.ndarray:
    if "diverged_at" in log:
        return np.full(3, np.nan)
    mask = log["t"] >= t0
    return np.sqrt(np.mean(log["e"][mask] ** 2, axis=0))


def main() -> None:
    kp, kv = gains()
    np.set_printoptions(precision=3, suppress=False)
    print(f"kp = {kp}, kv = {kv}  (wn = {WN:.0f} rad/s, scaled by diag(M(q_home)))")
    m_jj, m_eff = effective_inertia()
    print(f"diag(M) = {m_jj}, 1 / diag(M^-1) = {m_eff}")
    print("linearized python PD, spectral radius of the ZOH loop:")
    for n in DECIMATIONS:
        print(f"  ctrl_dt = {n:2d} ms: {zoh_spectral_radius(n * 1e-3):.3f}")
    print(f"{'ctrl_dt [ms]':>12s}  {'python PD: RMS error after 1 s [rad]':>40s}  "
          f"{'position actuator: RMS error after 1 s [rad]':>46s}")
    results = {}
    for n in DECIMATIONS:
        row = []
        for kind in ["python", "position"]:
            log = simulate(kind, n)
            results[(kind, n)] = log
            if "diverged_at" in log:
                row.append(f"diverged at t = {log['diverged_at']:.2f} s")
            else:
                row.append(np.array2string(rms_after(log), precision=3))
        print(f"{n:12d}  {row[0]:>40s}  {row[1]:>46s}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, kind in zip(axes, ["python", "position"]):
        for n in [1, 10, 30]:
            log = results[(kind, n)]
            ax.plot(log["t"], log["e"][:, 2], label=f"ctrl_dt = {n} ms")
        ax.set_title(f"{kind}: joint 3")
        ax.set_xlabel("time [s]")
        ax.set_ylim(-0.3, 0.3)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("error q_d - q [rad]")
    axes[0].legend()
    fig.tight_layout()
    out = output_path("04_control_rate.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
