"""Shared helpers for rendering MuJoCo trajectories and saving compact GIFs."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_MAX_BYTES = 2 * 1024 * 1024


def make_camera(
    lookat: Sequence[float] = (0.0, 0.0, 0.0),
    distance: float = 3.0,
    azimuth: float = 90.0,
    elevation: float = -10.0,
) -> mujoco.MjvCamera:
    """Create a configured free MjvCamera."""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def _get_font(size: int = 13) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def add_label(
    frame: np.ndarray,
    text: str,
    pos: tuple[int, int] = (6, 6),
    font_size: int = 13,
) -> np.ndarray:
    """Overlay crisp white text on a dark translucent pill at the given position."""
    if not text:
        return frame
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _get_font(font_size)
    x, y = pos
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    draw.rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        fill=(15, 15, 20, 175),
    )
    draw.text((x, y), text, fill=(255, 255, 255, 255), font=font)
    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"))


def add_marker(
    scene: mujoco.MjvScene,
    pos: Sequence[float],
    size: float = 0.025,
    rgba: Sequence[float] = (0.9, 0.2, 0.2, 0.9),
    geom_type: int = int(mujoco.mjtGeom.mjGEOM_SPHERE),
) -> None:
    """Append a visual-only marker geom to a Renderer scene."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        geom_type,
        np.array([size, size, size], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def add_arrow(
    scene: mujoco.MjvScene,
    start: Sequence[float],
    end: Sequence[float],
    width: float = 0.01,
    rgba: Sequence[float] = (0.2, 0.75, 0.2, 0.9),
) -> None:
    """Append a visual-only arrow geom from start to end to a Renderer scene."""
    if scene.ngeom >= scene.maxgeom:
        return
    p0 = np.asarray(start, dtype=np.float64)
    p1 = np.asarray(end, dtype=np.float64)
    if np.linalg.norm(p1 - p0) < 1e-6:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        int(mujoco.mjtGeom.mjGEOM_ARROW),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(geom, int(mujoco.mjtGeom.mjGEOM_ARROW), float(width), p0, p1)
    scene.ngeom += 1


def render_qpos(
    model: mujoco.MjModel,
    qpos_seq: np.ndarray | Sequence[np.ndarray],
    *,
    camera: mujoco.MjvCamera | str | None = None,
    width: int = 320,
    height: int = 240,
    labels: Sequence[str] | None = None,
    on_frame: Callable[[mujoco.MjvScene, mujoco.MjData, int], None] | None = None,
    qvel_seq: np.ndarray | Sequence[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Render a sequence of qpos states into RGB uint8 frames."""
    data = mujoco.MjData(model)
    frames: list[np.ndarray] = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i, qpos in enumerate(qpos_seq):
            data.qpos[:] = qpos
            if qvel_seq is not None:
                data.qvel[:] = qvel_seq[i]
            mujoco.mj_forward(model, data)
            if camera is None:
                renderer.update_scene(data)
            else:
                renderer.update_scene(data, camera=camera)
            if on_frame is not None:
                on_frame(renderer.scene, data, i)
            frame = renderer.render().copy()
            if labels is not None and i < len(labels) and labels[i]:
                frame = add_label(frame, labels[i])
            frames.append(frame)
    return frames


def render_datas(
    model: mujoco.MjModel,
    data_seq: Sequence[mujoco.MjData],
    *,
    camera: mujoco.MjvCamera | str | None = None,
    width: int = 320,
    height: int = 240,
    labels: Sequence[str] | None = None,
    on_frame: Callable[[mujoco.MjvScene, mujoco.MjData, int], None] | None = None,
) -> list[np.ndarray]:
    """Render a sequence of MjData objects into RGB uint8 frames."""
    frames: list[np.ndarray] = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i, data in enumerate(data_seq):
            if camera is None:
                renderer.update_scene(data)
            else:
                renderer.update_scene(data, camera=camera)
            if on_frame is not None:
                on_frame(renderer.scene, data, i)
            frame = renderer.render().copy()
            if labels is not None and i < len(labels) and labels[i]:
                frame = add_label(frame, labels[i])
            frames.append(frame)
    return frames


def tile_images(
    images: Sequence[np.ndarray],
    ncols: int,
    pad: int = 2,
    bg_color: tuple[int, int, int] = (24, 24, 28),
) -> np.ndarray:
    """Tile equal-sized RGB frames into a grid image."""
    n = len(images)
    h, w, c = images[0].shape
    nrows = (n + ncols - 1) // ncols
    grid_h = nrows * h + (nrows - 1) * pad
    grid_w = ncols * w + (ncols - 1) * pad
    canvas = np.empty((grid_h, grid_w, c), dtype=np.uint8)
    canvas[:] = bg_color
    for idx, img in enumerate(images):
        r, col = divmod(idx, ncols)
        y0 = r * (h + pad)
        x0 = col * (w + pad)
        canvas[y0 : y0 + h, x0 : x0 + w] = img
    return canvas


def tile_sequences(
    sequences: Sequence[Sequence[np.ndarray]],
    ncols: int,
    pad: int = 2,
    bg_color: tuple[int, int, int] = (24, 24, 28),
) -> list[np.ndarray]:
    """Tile multiple equal-length frame sequences frame-by-frame into a grid."""
    n_frames = min(len(seq) for seq in sequences)
    return [
        tile_images([seq[t] for seq in sequences], ncols=ncols, pad=pad, bg_color=bg_color)
        for t in range(n_frames)
    ]


def _encode_gif(
    frames: Sequence[np.ndarray],
    path: Path,
    fps: int,
    colors: int,
    scale: float = 1.0,
) -> None:
    duration_ms = max(20, int(round(1000.0 / fps)))
    pil_frames: list[Image.Image] = []
    for f in frames:
        img = Image.fromarray(np.asarray(f, dtype=np.uint8))
        if scale < 0.999:
            new_w = max(64, int(round(img.width * scale)))
            new_h = max(64, int(round(img.height * scale)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        pil_frames.append(
            img.quantize(
                colors=colors,
                method=Image.Quantize.MEDIANCUT,
                dither=Image.Dither.NONE,
            )
        )
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def save_gif(
    frames: Sequence[np.ndarray],
    path: Path | str,
    *,
    fps: int = 20,
    max_bytes: int = DEFAULT_MAX_BYTES,
    colors: int = 128,
) -> Path:
    """Save RGB frames as an optimized palette GIF, shrinking automatically if over max_bytes."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cur_frames = list(frames)
    cur_fps = fps
    cur_colors = colors
    cur_scale = 1.0

    # Try encoding with decreasing color counts, then frame rate, then resolution.
    attempts = [
        (cur_colors, 1, 1.0),
        (min(cur_colors, 64), 1, 1.0),
        (min(cur_colors, 48), 2, 1.0),
        (min(cur_colors, 32), 2, 0.8),
        (24, 2, 0.65),
    ]
    for c, stride, scale in attempts:
        sub = cur_frames[::stride]
        eff_fps = max(8, cur_fps // stride)
        _encode_gif(sub, out, eff_fps, c, scale)
        size = os.path.getsize(out)
        if size <= max_bytes:
            h, w = sub[0].shape[:2]
            if scale < 0.999:
                w = max(64, int(round(w * scale)))
                h = max(64, int(round(h * scale)))
            print(
                f"saved: {out} ({size / 1024:.1f} KB, {w}x{h}, "
                f"{len(sub)} frames @ {eff_fps} fps, {c} colors)"
            )
            return out

    size = os.path.getsize(out)
    print(f"warning: {out} is {size / 1024:.1f} KB (> {max_bytes / 1024:.0f} KB limit)")
    return out


def resize_gif(
    src: Path | str,
    dst: Path | str,
    *,
    max_width: int = 360,
    stride: int = 1,
    max_bytes: int = DEFAULT_MAX_BYTES,
    colors: int = 128,
) -> Path:
    """Load an existing GIF, resize/subsample it, and save within the byte budget."""
    with Image.open(src) as im:
        duration_ms = im.info.get("duration", 50)
        fps = max(8, int(round(1000.0 / max(20, duration_ms))))
        raw_frames: list[np.ndarray] = []
        for idx in range(im.n_frames):
            im.seek(idx)
            rgb = im.convert("RGB")
            if rgb.width > max_width:
                new_h = max(64, int(round(rgb.height * (max_width / rgb.width))))
                rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
            raw_frames.append(np.asarray(rgb))
    sub = raw_frames[::stride]
    eff_fps = max(8, fps // stride)
    return save_gif(sub, dst, fps=eff_fps, max_bytes=max_bytes, colors=colors)
