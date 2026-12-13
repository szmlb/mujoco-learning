"""Render frames offscreen and save a short GIF.

On a headless Linux machine set MUJOCO_GL=egl (GPU) or MUJOCO_GL=osmesa (CPU):
    MUJOCO_GL=osmesa python 01_basics/03_render_offscreen.py
For an interactive window use `python -m mujoco.viewer --mjcf=models/cartpole.xml`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from PIL import Image

from common.paths import model_path, output_path


def cartpole_camera() -> mujoco.MjvCamera:
    """Return the side camera used for the cartpole free-swing view."""
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, 0.2]
    camera.distance = 3.0
    camera.azimuth = 90.0
    camera.elevation = -10.0
    return camera


def simulate_cartpole(
    duration: float = 3.0, fps: int = 30
) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray]:
    """Simulate the cartpole free swing and return (model, qpos_seq, times)."""
    model = mujoco.MjModel.from_xml_path(model_path("cartpole.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("down").id)
    # Small initial push so that the motion is visible.
    data.qvel[1] = 2.0

    steps_per_frame = int(round(1.0 / (fps * model.opt.timestep)))
    n_frames = int(round(fps * duration))
    qpos_seq = np.empty((n_frames, model.nq))
    times = np.empty(n_frames)
    for k in range(n_frames):
        mujoco.mj_step(model, data, nstep=steps_per_frame)
        qpos_seq[k] = data.qpos
        times[k] = data.time
    return model, qpos_seq, times


def main() -> None:
    fps = 30
    model, qpos_seq, _ = simulate_cartpole(duration=3.0, fps=fps)
    camera = cartpole_camera()
    data = mujoco.MjData(model)
    frames = []

    with mujoco.Renderer(model, height=240, width=400) as renderer:
        for qpos in qpos_seq:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())

    out = output_path("01_cartpole.gif")
    images = [Image.fromarray(np.asarray(f)) for f in frames]
    images[0].save(out, save_all=True, append_images=images[1:], duration=1000 // fps, loop=0)
    print(f"saved {len(frames)} frames: {out}")


if __name__ == "__main__":
    main()
