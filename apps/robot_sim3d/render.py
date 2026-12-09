"""Cameras and showcase video for the 3D sim.

* ``EgoRenderer``: the rover's own 224x224 camera, used as ``Observation.image`` (optional input
  for VLA backends; text-only agents ignore it).
* ``ShowcaseRecorder``: frames for a peer demo: a chase camera on the left, and on the right
  the rover's ego view plus the exact action log the policy is reading, with its choice marked.

Off-screen rendering needs a GL backend: ``MUJOCO_GL=egl`` on Linux servers, nothing on macOS.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from apps.robot_sim3d.sim import ROBOT_RGBA, RobotSim

_FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
)


def font(size: int) -> ImageFont.ImageFont:
    for p in _FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


class EgoRenderer:
    """``__call__(env) -> uint8 (size, size, 3)`` from robot ``index``'s mast camera."""

    def __init__(self, size: int = 224, index: int = 0) -> None:
        self.size, self.index = size, index
        self._renderer: mujoco.Renderer | None = None
        self._model = None

    def render_sim(self, sim: RobotSim, index: int | None = None) -> np.ndarray:
        if self._renderer is None or self._model is not sim.model:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(sim.model, self.size, self.size)
            self._model = sim.model
        i = self.index if index is None else index
        self._renderer.update_scene(sim.data, camera=f"r{i}_ego")
        return self._renderer.render().copy()

    def __call__(self, env) -> np.ndarray:
        sim = env.sim or env.build_sim()
        return self.render_sim(sim)


def _add_marker(scene: mujoco.MjvScene, kind: int, size, pos, rgba) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        kind,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


@dataclass
class PanelState:
    """What the right-hand panel shows for the current step."""

    title: str = ""
    log: str = ""
    chosen: int | None = None  # 1-based line number in the log's action list
    footer: str = ""
    robots: Sequence[int] = (0,)


@dataclass
class ShowcaseRecorder:
    """Collects demo frames. Pass ``recorder.frame`` as the env's ``on_frame`` hook."""

    width: int = 1280
    height: int = 720
    panel_width: int = 400
    distance: float = 6.5
    elevation: float = -32.0
    azimuth: float = 120.0
    frames: list[np.ndarray] = field(default_factory=list)
    panel: PanelState = field(default_factory=PanelState)

    def __post_init__(self) -> None:
        self.view_w = self.width - self.panel_width
        self._renderer: mujoco.Renderer | None = None
        self._model = None
        self.ego = EgoRenderer(224)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._look: np.ndarray | None = None
        self._t = 0
        self.f_title, self.f_body, self.f_small = font(20), font(14), font(13)

    def _chase(self, sim: RobotSim) -> np.ndarray:
        if self._renderer is None or self._model is not sim.model:
            self._renderer = mujoco.Renderer(sim.model, self.height, self.view_w)
            self._model = sim.model
            self._look = None
        idx = list(self.panel.robots)
        target = np.mean([sim.pose(i)[:3] for i in idx], axis=0)
        self._look = target if self._look is None else 0.9 * self._look + 0.1 * target
        self.cam.lookat[:] = self._look
        spread = max(
            (np.ptp([sim.pose(i)[:2] for i in idx], axis=0).max() if len(idx) > 1 else 0), 0
        )
        self.cam.distance = self.distance + 0.6 * spread
        self.cam.elevation = self.elevation
        self.cam.azimuth = self.azimuth + 12 * np.sin(self._t / 150)
        self._t += 1
        r = self._renderer
        r.update_scene(sim.data, camera=self.cam)
        for i in range(sim.n):  # breadcrumb trails
            rgba = (*ROBOT_RGBA[i % len(ROBOT_RGBA)][:3], 0.85)
            for p in sim.trails[i][-60:]:
                _add_marker(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, (0.045, 0, 0), p, rgba)
        return r.render()

    def _panel(self, sim: RobotSim) -> Image.Image:
        p = Image.new("RGB", (self.panel_width, self.height), (22, 24, 30))
        d = ImageDraw.Draw(p)
        y = 14
        d.text((16, y), self.panel.title, font=self.f_title, fill=(235, 235, 240))
        y += 34
        if len(self.panel.robots) == 1:
            ego = Image.fromarray(self.ego.render_sim(sim, self.panel.robots[0]))
            ego = ego.resize((200, 200))
            p.paste(ego, (16, y))
            d.rectangle((16, y, 216, y + 200), outline=(90, 90, 100))
            d.text((226, y + 4), "rover camera", font=self.f_small, fill=(150, 150, 160))
            d.text((226, y + 22), "(optional VLA", font=self.f_small, fill=(150, 150, 160))
            d.text((226, y + 38), " image input)", font=self.f_small, fill=(150, 150, 160))
            y += 214
        d.text((16, y), "Action log the policy reads:", font=self.f_small, fill=(130, 200, 255))
        y += 22
        in_actions = False
        for line in self.panel.log.splitlines():
            if line.startswith("Legal actions"):
                in_actions = True
            text = line if len(line) <= 50 else line[:49] + "…"
            chosen = False
            if in_actions and self.panel.chosen is not None:
                chosen = line.strip().startswith(f"{self.panel.chosen}.")
            if chosen:
                d.rectangle((10, y - 2, self.panel_width - 10, y + 16), fill=(40, 90, 50))
            color = (240, 240, 240) if chosen else (200, 200, 205)
            d.text((16, y), text, font=self.f_body, fill=color)
            y += 18
            if y > self.height - 40:
                break
        if self.panel.footer:
            d.text(
                (16, self.height - 28), self.panel.footer, font=self.f_small, fill=(160, 160, 170)
            )
        return p

    def frame(self, sim: RobotSim) -> None:
        view = Image.fromarray(self._chase(sim))
        canvas = Image.new("RGB", (self.width, self.height))
        canvas.paste(view, (0, 0))
        canvas.paste(self._panel(sim), (self.view_w, 0))
        self.frames.append(np.asarray(canvas))

    def hold(self, sim: RobotSim, seconds: float) -> None:
        for _ in range(int(seconds * 30)):
            self.frame(sim)

    def save(self, path: str | Path, fps: int = 30) -> Path:
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8) as w:
            for f in self.frames:
                w.append_data(f)
        return path
