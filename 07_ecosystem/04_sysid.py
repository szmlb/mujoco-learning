"""System identification on the 3-link arm (models/arm3.xml) with mujoco.sysid.

Generates synthetic "measured" trajectories from a ground-truth model with
known physical parameters (link masses, joint damping, armature, friction loss),
adds Gaussian sensor noise (and tests a separate held-out validation signal),
then identifies the parameters starting from intentionally wrong nominal values.

Also compares rich multi-sine excitation against a poor (low-frequency single-sine)
excitation to illustrate parameter identifiability and Jacobian conditioning.

Outputs (saved to files only, no interactive windows):
    - outputs/07_sysid_trajectories.png : measured vs nominal vs identified
      trajectories (fitting + validation) and parameter errors.
    - outputs/07_sysid_report.html      : mujoco.sysid HTML report.

Run from the repository root:
    conda run --no-capture-output -n ai python 07_ecosystem/04_sysid.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.rollout as mj_rollout
import numpy as np
from mujoco import sysid

from common.paths import model_path, output_path

SEED = 7
DURATION = 3.0
NOISE_POS_STD = 2e-3  # [rad]
NOISE_VEL_STD = 2e-2  # [rad/s]

# Ground-truth vs wrong initial (nominal) parameter values and box bounds.
PARAM_SPECS = [
    ("link2_mass", 0.70, 1.15, 0.20, 2.50, lambda s, p: setattr(s.geom("link2"), "mass", float(p.value[0]))),
    ("link3_mass", 0.40, 0.18, 0.10, 1.50, lambda s, p: setattr(s.geom("link3"), "mass", float(p.value[0]))),
    ("j1_damping", 0.25, 0.05, 0.005, 1.50, lambda s, p: s.joint("j1").damping.__setitem__(0, float(p.value[0]))),
    ("j2_armature", 0.08, 0.01, 0.001, 0.50, lambda s, p: setattr(s.joint("j2"), "armature", float(p.value[0]))),
    ("j3_frictionloss", 0.12, 0.02, 0.000, 0.80, lambda s, p: setattr(s.joint("j3"), "frictionloss", float(p.value[0]))),
]


def make_arm3_sensor_spec() -> mujoco.MjSpec:
    """Load models/arm3.xml into an MjSpec and attach joint position/velocity sensors."""
    spec = mujoco.MjSpec.from_file(model_path("arm3.xml"))
    for jn in ("j1", "j2", "j3"):
        spec.add_sensor(
            name=f"{jn}_pos",
            type=mujoco.mjtSensor.mjSENS_JOINTPOS,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            objname=jn,
        )
        spec.add_sensor(
            name=f"{jn}_vel",
            type=mujoco.mjtSensor.mjSENS_JOINTVEL,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            objname=jn,
        )
    return spec


def build_param_dict(use_true: bool) -> sysid.ParameterDict:
    """Construct a ParameterDict initialized at either true or wrong nominal values."""
    params = sysid.ParameterDict()
    for name, true_val, init_val, lo, hi, modifier in PARAM_SPECS:
        params.add(
            sysid.Parameter(
                name,
                nominal=true_val,
                min_value=lo,
                max_value=hi,
                modifier=modifier,
            )
        )
        params[name].value[:] = true_val if use_true else init_val
    return params


def multisine_excitation(t: np.ndarray) -> np.ndarray:
    """Rich multi-sine torque signal exciting all 3 joints across frequencies."""
    return np.column_stack(
        [
            4.0 * np.sin(2.0 * np.pi * 0.6 * t) + 2.2 * np.sin(2.0 * np.pi * 2.3 * t + 0.4),
            2.5 * np.sin(2.0 * np.pi * 0.9 * t + 0.7) + 1.5 * np.sin(2.0 * np.pi * 3.1 * t + 1.1),
            1.2 * np.sin(2.0 * np.pi * 1.1 * t + 1.5) + 0.8 * np.sin(2.0 * np.pi * 3.7 * t + 0.2),
        ]
    )


def validation_excitation(t: np.ndarray) -> np.ndarray:
    """Held-out torque signal with different amplitudes, frequencies, and phases."""
    return np.column_stack(
        [
            3.2 * np.cos(2.0 * np.pi * 0.8 * t) + 1.8 * np.sin(2.0 * np.pi * 1.9 * t),
            2.0 * np.sin(2.0 * np.pi * 1.3 * t + 0.3) - 1.2 * np.cos(2.0 * np.pi * 2.7 * t),
            1.0 * np.cos(2.0 * np.pi * 1.5 * t + 0.9) + 0.6 * np.sin(2.0 * np.pi * 2.9 * t),
        ]
    )


def poor_excitation(t: np.ndarray) -> np.ndarray:
    """Low-amplitude, single-frequency excitation on joint 1 only (weak identifiability)."""
    return np.column_stack(
        [
            0.6 * np.sin(2.0 * np.pi * 0.3 * t),
            np.zeros_like(t),
            np.zeros_like(t),
        ]
    )


def generate_measured(
    base_spec: mujoco.MjSpec,
    true_params: sysid.ParameterDict,
    ctrl_fn,
    duration: float = DURATION,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, sysid.TimeSeries, sysid.TimeSeries, np.ndarray]:
    """Simulate the ground-truth model and optionally corrupt sensors with Gaussian noise."""
    model = sysid.apply_param_modifiers(true_params, base_spec.copy())
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

    n_steps = int(round(duration / model.opt.timestep))
    t = np.arange(n_steps) * model.opt.timestep
    ctrl = ctrl_fn(t)

    initial_state = sysid.create_initial_state(model, data.qpos, data.qvel, data.act)
    state, sensor = mj_rollout.rollout(model, data, initial_state, ctrl[:-1])
    state = np.squeeze(state, axis=0)
    sensor = np.squeeze(sensor, axis=0)
    times = state[:, 0]

    sensor_noisy = sensor.copy()
    if rng is not None:
        # Sensors are ordered [j1_pos, j1_vel, j2_pos, j2_vel, j3_pos, j3_vel].
        sensor_noisy[:, 0::2] += rng.normal(0.0, NOISE_POS_STD, size=(len(times), 3))
        sensor_noisy[:, 1::2] += rng.normal(0.0, NOISE_VEL_STD, size=(len(times), 3))

    control_ts = sysid.TimeSeries(t, ctrl)
    sensor_ts = sysid.TimeSeries.from_names(times, sensor_noisy, model)
    return initial_state, control_ts, sensor_ts, sensor


def rollout_model_sensors(
    base_spec: mujoco.MjSpec,
    params: sysid.ParameterDict,
    initial_state: np.ndarray,
    control_ts: sysid.TimeSeries,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a candidate parameter set on the given control sequence."""
    model = sysid.apply_param_modifiers(params, base_spec.copy())
    data = mujoco.MjData(model)
    state, sensor = mj_rollout.rollout(model, data, initial_state, control_ts.data[:-1])
    state = np.squeeze(state, axis=0)
    sensor = np.squeeze(sensor, axis=0)
    return state[:, 0], sensor


def run_identification(
    label: str,
    base_spec: mujoco.MjSpec,
    init_params: sysid.ParameterDict,
    initial_state: np.ndarray,
    control_ts: sysid.TimeSeries,
    sensor_ts: sysid.TimeSeries,
):
    """Run mujoco.sysid optimization and return (opt_params, opt_result, residual_fn, ms, elapsed_s)."""
    ms = sysid.ModelSequences(
        "arm3",
        base_spec.copy(),
        label,
        initial_state,
        control_ts,
        sensor_ts,
    )
    residual_fn = sysid.build_residual_fn(models_sequences=[ms])
    t0 = time.perf_counter()
    opt_params, opt_result = sysid.optimize(
        initial_params=init_params,
        residual_fn=residual_fn,
        optimizer="mujoco",
        verbose=False,
        x_scale="jac",
    )
    elapsed_s = time.perf_counter() - t0
    return opt_params, opt_result, residual_fn, ms, elapsed_s


def main() -> None:
    rng = np.random.default_rng(SEED)
    base_spec = make_arm3_sensor_spec()
    true_params = build_param_dict(use_true=True)
    init_params = build_param_dict(use_true=False)

    # 1. Synthetic noisy data for fitting (rich multi-sine excitation) and validation.
    init_fit, ctrl_fit, sens_fit_noisy, sens_fit_clean = generate_measured(
        base_spec, true_params, multisine_excitation, rng=rng
    )
    init_val, ctrl_val, sens_val_noisy, sens_val_clean = generate_measured(
        base_spec, true_params, validation_excitation, rng=rng
    )

    opt_params, opt_result, residual_fn, ms_fit, wall_s = run_identification(
        "multisine_fit", base_spec, init_params, init_fit, ctrl_fit, sens_fit_noisy
    )

    # Compute residual norms before and after, plus condition number of J^T J.
    r_before, _, _ = residual_fn(init_params.as_vector(), init_params.copy())
    r_after, _, _ = residual_fn(opt_params.as_vector(), opt_params.copy())
    rms_before = float(np.sqrt(np.mean(r_before[0] ** 2)))
    rms_after = float(np.sqrt(np.mean(r_after[0] ** 2)))
    cond_j = float(np.linalg.cond(opt_result.jac))

    print("=== mujoco.sysid on models/arm3.xml (multi-sine excitation + sensor noise) ===")
    print(f"Wall time        : {wall_s:.2f} s")
    print(f"Residual RMS     : before={rms_before:.4f} -> after={rms_after:.4f}")
    print(f"cond(J) at opt   : {cond_j:.2f}")
    print()
    print(f"{'Parameter':16s} | {'True':>8s} | {'Initial':>8s} | {'Identified':>10s} | {'Rel Err':>9s}")
    print("-" * 64)
    for name, true_val, init_guess, *_ in PARAM_SPECS:
        ident = float(opt_params[name].value[0])
        rel_err = abs(ident - true_val) / true_val * 100.0
        print(f"{name:16s} | {true_val:8.4f} | {init_guess:8.4f} | {ident:10.4f} | {rel_err:8.3f}%")

    # 2. Evaluate on held-out validation trajectory.
    t_fit, pred_fit_init = rollout_model_sensors(base_spec, init_params, init_fit, ctrl_fit)
    _, pred_fit_opt = rollout_model_sensors(base_spec, opt_params, init_fit, ctrl_fit)

    t_val, pred_val_init = rollout_model_sensors(base_spec, init_params, init_val, ctrl_val)
    _, pred_val_opt = rollout_model_sensors(base_spec, opt_params, init_val, ctrl_val)

    val_pos_rmse_init = float(np.sqrt(np.mean((pred_val_init[:, 0::2] - sens_val_clean[:, 0::2]) ** 2)))
    val_pos_rmse_opt = float(np.sqrt(np.mean((pred_val_opt[:, 0::2] - sens_val_clean[:, 0::2]) ** 2)))
    val_vel_rmse_init = float(np.sqrt(np.mean((pred_val_init[:, 1::2] - sens_val_clean[:, 1::2]) ** 2)))
    val_vel_rmse_opt = float(np.sqrt(np.mean((pred_val_opt[:, 1::2] - sens_val_clean[:, 1::2]) ** 2)))
    print("\n=== Held-out Validation Trajectory ===")
    print(f"  Joint pos RMSE vs clean true : {val_pos_rmse_init:.4e} -> {val_pos_rmse_opt:.4e} rad")
    print(f"  Joint vel RMSE vs clean true : {val_vel_rmse_init:.4e} -> {val_vel_rmse_opt:.4e} rad/s")

    # 3. Contrast with poor excitation (joint 1 slow sine only).
    init_poor, ctrl_poor, sens_poor_noisy, _ = generate_measured(
        base_spec, true_params, poor_excitation, rng=rng
    )
    opt_poor, res_poor, _, _, poor_s = run_identification(
        "poor_fit", base_spec, init_params, init_poor, ctrl_poor, sens_poor_noisy
    )
    cond_poor = float(np.linalg.cond(res_poor.jac))
    max_rel_poor = max(
        abs(float(opt_poor[n].value[0]) - tv) / tv * 100.0 for n, tv, *_ in PARAM_SPECS
    )
    print("\n=== Poor Excitation Comparison (joint 1 low-freq only) ===")
    print(f"  wall={poor_s:.2f} s, cond(J)={cond_poor:.2e}, max rel error={max_rel_poor:.1f}%")
    for name, true_val, *_ in PARAM_SPECS:
        ident = float(opt_poor[name].value[0])
        print(f"    {name:16s}: {ident:.4f} (true {true_val:.4f})")

    # 4. Save HTML report (file only, no interactive browser).
    report_dir = output_path("07_sysid_report")
    report_dir.mkdir(parents=True, exist_ok=True)
    sysid.default_report(
        models_sequences=[ms_fit],
        initial_params=init_params,
        opt_params=opt_params,
        residual_fn=residual_fn,
        opt_result=opt_result,
        title="arm3 System Identification (mujoco.sysid)",
        save_path=report_dir,
        generate_videos=False,
    )
    print(f"\nsaved HTML report : {report_dir / 'report.html'}")

    # 5. Plot fitting & validation trajectories + parameter recovery bar chart.
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    pos_cols = [0, 2, 4]
    for j, col in enumerate(pos_cols):
        ax = axes[0, j]
        ax.plot(t_fit, sens_fit_noisy.data[:, col], color="#888888", alpha=0.55, lw=1.0, label="measured (noisy)")
        ax.plot(t_fit, pred_fit_init[:, col], "--", color="#d62728", lw=1.4, label="nominal (init)")
        ax.plot(t_fit, pred_fit_opt[:, col], "-", color="#1f77b4", lw=1.6, label="identified")
        ax.set_title(f"Fit trajectory: joint {j + 1} pos")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("angle [rad]")
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(fontsize=8)

        ax_v = axes[1, j]
        ax_v.plot(t_val, sens_val_clean[:, col], color="#2ca02c", lw=2.0, alpha=0.65, label="true (clean)")
        ax_v.plot(t_val, pred_val_init[:, col], "--", color="#d62728", lw=1.3, label="nominal (init)")
        ax_v.plot(t_val, pred_val_opt[:, col], "-", color="#1f77b4", lw=1.5, label="identified")
        ax_v.set_title(f"Validation trajectory: joint {j + 1} pos")
        ax_v.set_xlabel("time [s]")
        ax_v.set_ylabel("angle [rad]")
        ax_v.grid(alpha=0.3)
        if j == 0:
            ax_v.legend(fontsize=8)

    fig.tight_layout()
    fig_path = output_path("07_sysid_trajectories.png")
    fig.savefig(fig_path, dpi=120)
    print(f"saved figure      : {fig_path}")


if __name__ == "__main__":
    main()
