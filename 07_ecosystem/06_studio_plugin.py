"""Minimal MuJoCo Studio SimPlugin applying PD + gravity compensation to arm3.xml.

Usage (web viewer over SSH / Tailscale):
    conda run --no-capture-output -n ai mujoco-studio \\
        --gfx web --port 8080 --hot_reload plugins,model \\
        --plugins 07_ecosystem/06_studio_plugin.py models/arm3.xml

Open http://<host>:8080 in a browser on your client machine (or use --private
with `ssh -L 8080:localhost:8080 <host>`). Edit Q_TARGET below while running to
observe plugin hot reloading.
"""

from __future__ import annotations

import mujoco
import numpy as np
from mujoco.studio import messages, plugin

Q_TARGET = np.array([0.3, -0.5, 0.4], dtype=np.float64)
KP = np.array([60.0, 40.0, 20.0], dtype=np.float64)
KD = np.array([6.0, 4.0, 2.0], dtype=np.float64)


class Arm3GravityPDPlugin(plugin.SimPlugin):
    """Applies PD + bias compensation to models/arm3.xml before each Studio step."""

    _next_print_time: float = 0.0

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        """Reset to the 'home' keyframe when a model is loaded."""
        key_id = mujoco.mj_name2id(event.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(event.model, self.handle.data, key_id)
        self._next_print_time = 0.0

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        """Re-arm logging when this plugin is hot-reloaded."""
        if self in event.plugins:
            self._next_print_time = 0.0
            print(f"[Arm3GravityPDPlugin] hot-reloaded; target={Q_TARGET}")

    @messages.handler
    def on_step(self, event: messages.StepEvent) -> None:
        """Compute PD + qfrc_bias torque before StepControl.advance() runs."""
        model, data = event.model, event.data
        if model.nu != 3 or model.nq != 3:
            return
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        e = Q_TARGET - data.qpos
        data.ctrl[:] = KP * e - KD * data.qvel + data.qfrc_bias
        if data.time >= self._next_print_time:
            print(f"[t={data.time:5.2f}s] q={np.round(data.qpos, 3)} err={np.linalg.norm(e):.2e}")
            self._next_print_time = data.time + 1.0
